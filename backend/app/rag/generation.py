"""DeepSeek LLM 生成 — RAG 管道的"大脑"。

为什么用 DeepSeek 而不是 OpenAI？
  - 价格便宜 20 倍（deepseek-v4-flash 约 ¥1/百万token）
  - OpenAI 兼容 API（base_url 换一下就行，SDK 完全复用）
  - 中文能力优秀

为什么用 openai SDK 而不是 LlamaIndex 的 DeepSeek 集成？
  - MVP 追求透明：openai SDK 的 chat.completions.create() 是最底层的调用
  - 用户能清楚看到 messages 的结构、stream 的机制
  - Phase 3 加 Self-RAG 时，prompt 的控制要非常精细

Prompt 设计要点（为什么这么写 system prompt）：
  1. 角色定义：明确"电商客服助手"，约束回答范围
  2. 规则约束：只根据上下文回答，不知道就说不知道（防止幻觉）
  3. 输出格式：要求结构化输出，便于前端展示来源引用
  4. 语气：专业友好，不过度承诺
  5. 只引用 top-3 中最相关来源（避免被 rerank 偶发误排的低质块污染回答）
"""
import asyncio
import contextvars
import json
import math
import threading
from typing import List, Dict, Any, AsyncGenerator

from openai import OpenAI

from app.config import (
    DEEPSEEK_API_KEY,
    DEEPSEEK_BASE_URL,
    DEEPSEEK_MODEL,
    GENERATION_TEMPERATURE,
    MAX_TOKENS,
)

# ── System Prompt ──────────────────────────────────────────
SYSTEM_PROMPT = """你是一个专业的电商客服助手。你的职责是根据知识库内容，准确、友好地回答用户问题。

回答规则：
1. 只根据下方【知识库内容】回答问题，不要编造信息
2. 如果知识库中没有相关内容，请如实告知"抱歉，知识库中暂无相关信息，建议联系人工客服"
3. 回答要简洁清晰，分点说明时使用数字列表
4. 语气要专业友好，不要使用过于生硬的机器人语言
5. 涉及金额、时限等具体数字时，务必准确引用知识库中的原文
6. 如果用户的问题涉及多个方面，请逐一回答
7. 【重要】只引用 top-3 最相关的来源作答，不要使用低相关或无关的来源
8. 如果下方包含【择优参考】段，涉及多政策叠加时（如会员权益×品牌条款×通用政策），请取对消费者更优的权益，并说明择优依据

【知识库内容】
{context}

请根据以上知识库内容回答用户问题。"""

# ── LLM 客户端单例 ─────────────────────────────────────────
_client: OpenAI = None


def get_client() -> OpenAI:
    """获取 OpenAI 兼容客户端（指向 DeepSeek API）。

    可观测性由 Phoenix OpenAIInstrumentor 自动埋点（应用启动时安装，见
    app.observability.phoenix_client）：所有 chat.completions 调用自动录成 span，
    业务代码无需任何手动 wrapper。
    """
    global _client
    if _client is None:
        from app.config import DEEPSEEK_API_KEY, DEEPSEEK_BASE_URL

        _client = OpenAI(api_key=DEEPSEEK_API_KEY, base_url=DEEPSEEK_BASE_URL)
    return _client


def _build_context(retrieved_chunks: List[Dict[str, Any]]) -> str:
    """将检索到的文本块拼成 context 字符串。

    格式：
        [来源1] 内容...
        [来源2] 内容...

    截断策略：只取 rerank_score 归一化分 ≥ 0.3 的块，最多 top-3。
    为什么这样做？
      - rerank 偶发会把完全不相关块排进 top-5（sigmoid 后 0.0-0.05），
        这种块送进 LLM 只会污染回答。
      - 阈值 0.3 是经验值：rerank 真实数据分布中，"中等相关" 0.55+、"低相关" 0.3-0.5、
        "几乎不相关" < 0.2 三档分得很开。
      - 仍展示全 5 条给用户看（透明度），只是不把低分块喂给 LLM。
    """
    eligible = []
    for c in retrieved_chunks:
        r = c.get("rerank_score")
        if r is None:
            # 未走 rerank（baseline），向量分兜底
            v = float(c.get("score", 0))
            r = 1.0 / (1.0 + math.exp(-(v * 8 - 4)))
        if r >= 0.3:
            eligible.append(c)
    # 取前 3
    eligible = eligible[:3]
    if not eligible:
        # 全被过滤（极端情况），退回用 top-1 避免空 context
        eligible = retrieved_chunks[:1]

    parts = []
    for i, chunk in enumerate(eligible, 1):
        source = chunk.get("metadata", {}).get("source", "unknown")
        parts.append(f"[来源{i}] 来源文件: {source}\n{chunk['content']}")

    # 择优参考段：仅当检索到的 chunk 带有 graph_constraints 时追加（多跳场景）
    all_constraints = []
    for chunk in retrieved_chunks:
        gcs = chunk.get("graph_constraints", [])
        for gc in gcs:
            if gc not in all_constraints:
                all_constraints.append(gc)
    if all_constraints:
        lines = ["【择优参考（多政策叠加时取最优权益）】"]
        for con in all_constraints:
            entity = con.get("entity", "")
            attr = con.get("attr", "")
            value = con.get("value", "")
            priority = con.get("priority", "normal")
            lines.append(f"- {entity}.{attr} = {value} (优先级: {priority})")
        lines.append("请基于以上信息回答，涉及多政策叠加时取最优权益，并说明依据。")
        parts.append("\n".join(lines))

    return "\n\n---\n\n".join(parts)


def _build_sources_list(retrieved_chunks: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """构造透出前端的来源列表（向量分 score + rerank 归一化分 rerank_score）。

    与 _build_context 共享同一套 rerank_score 归一化逻辑：
      - 走 rerank → cross-encoder logits（通常 -10~+10）sigmoid 归一化到 0-1
      - 未走 rerank（baseline / 纯 hybrid）→ 向量分 sigmoid 兜底
    顺序由调用方传入的 retrieved_chunks 顺序决定（已是 rerank/融合后的顺序）。
    """
    sources = []
    for chunk in retrieved_chunks:
        raw_rerank = chunk.get("rerank_score")
        if raw_rerank is None:
            vec = float(chunk.get("score", 0))
            rerank_norm = 1.0 / (1.0 + math.exp(-(vec * 8 - 4)))
        else:
            rerank_norm = 1.0 / (1.0 + math.exp(-float(raw_rerank)))
        sources.append(
            {
                "source": chunk.get("metadata", {}).get("source", "unknown"),
                "score": round(chunk.get("score", 0), 4),
                "rerank_score": round(rerank_norm, 4),
                "preview": chunk["content"][:100] + "..."
                if len(chunk["content"]) > 100
                else chunk["content"],
            }
        )
    return sources


def generate(
    query: str,
    retrieved_chunks: List[Dict[str, Any]],
    conversation_history: List[Dict[str, str]] = None,
) -> Dict[str, Any]:
    """同步生成回答。

    Args:
        query: 用户问题
        retrieved_chunks: 检索到的知识库文本块
        conversation_history: 对话历史（用于多轮对话）

    Returns:
        {answer, sources, chunk_count}
    """
    client = get_client()
    context = _build_context(retrieved_chunks)

    # 构建消息序列
    messages = [{"role": "system", "content": SYSTEM_PROMPT.format(context=context)}]
    if conversation_history:
        messages.extend(conversation_history)
    messages.append({"role": "user", "content": query})

    response = client.chat.completions.create(
        model=DEEPSEEK_MODEL,
        messages=messages,
        temperature=GENERATION_TEMPERATURE,
        max_tokens=MAX_TOKENS,
    )
    answer = response.choices[0].message.content

    # 透出向量分 (score) + 重排分 (rerank_score, sigmoid 归一化到 0-1)
    # 注意：排序顺序由 rerank 后的顺序决定，但前端展示时优先用 rerank_score，
    # 因为它代表"问题-答案"语义相关度，比纯向量相似度更准。
    sources = _build_sources_list(retrieved_chunks)

    return {
        "answer": answer,
        "sources": sources,
        "chunk_count": len(retrieved_chunks),
        "usage": {
            "prompt_tokens": response.usage.prompt_tokens,
            "completion_tokens": response.usage.completion_tokens,
            "total_tokens": response.usage.total_tokens,
        },
    }


async def stream_generate(
    query: str,
    retrieved_chunks: List[Dict[str, Any]],
    conversation_history: List[Dict[str, str]] = None,
) -> AsyncGenerator[Dict[str, Any], None]:
    """流式生成回答（SSE 用）。

    yield 的事件类型：
      - {"type": "sources", "data": [...]}  检索来源（先发，让前端展示引用）
      - {"type": "token", "data": "..."}     逐 token 输出
      - {"type": "done", "usage": {...}}     完成事件

    为什么先发 sources 再流式生成？
      - 前端可以立即展示"引用了哪些知识库内容"
      - 用户在等待 LLM 生成时就能看到检索结果
      - 提升感知性能（用户觉得很快）
    """
    client = get_client()
    context = _build_context(retrieved_chunks)

    messages = [{"role": "system", "content": SYSTEM_PROMPT.format(context=context)}]
    if conversation_history:
        messages.extend(conversation_history)
    messages.append({"role": "user", "content": query})

    # 先发送检索来源（透出向量分 + 重排分，前端优先展示 rerank_score）
    sources = _build_sources_list(retrieved_chunks)
    yield {"type": "sources", "data": sources}

    # ── 真正异步流式生成（B1 修复）──
    # 原写法 `await asyncio.to_thread(_stream_in_thread)` 会等**整个 LLM 流跑完**才返回，
    # 之后才消费 queue → 所有 token 同一时刻到达，前端"打字机"是假的
    # （压测实测 67 token 跨度 0.00s 一起炸出，用户空白盯屏 13s）。
    # 修复：启动后台线程后立即并发 drain queue——每个 token 从 LLM 流产出就立刻被
    # async 侧 `await queue.get()` 拿到并 yield，实现真正逐字流式。
    # 用 contextvars.copy_context() 把当前 contextvar（含 OTel trace 上下文）复制进工作线程，
    # 等价于 asyncio.to_thread 的 context 传播，保证后台线程里的 LLM 调用仍挂到同一 trace 下。
    queue: asyncio.Queue = asyncio.Queue()
    loop = asyncio.get_running_loop()
    ctx = contextvars.copy_context()

    def _stream_in_thread():
        """在工作线程里跑同步 stream，往 queue 里塞 (kind, data) 事件。"""
        try:
            stream = client.chat.completions.create(
                model=DEEPSEEK_MODEL,
                messages=messages,
                temperature=GENERATION_TEMPERATURE,
                max_tokens=MAX_TOKENS,
                stream=True,
                stream_options={"include_usage": True},
            )
            total_tokens = 0
            for chunk in stream:
                if chunk.choices and chunk.choices[0].delta.content:
                    loop.call_soon_threadsafe(
                        queue.put_nowait,
                        ("token", chunk.choices[0].delta.content),
                    )
                if chunk.usage:
                    total_tokens = chunk.usage.total_tokens
            loop.call_soon_threadsafe(queue.put_nowait, ("done", {"total_tokens": total_tokens}))
        except Exception as e:
            loop.call_soon_threadsafe(queue.put_nowait, ("error", str(e)))

    # 启动生产者线程（daemon：进程退出即终止；ctx.run 携带 OTel trace 上下文）
    thread = threading.Thread(target=lambda: ctx.run(_stream_in_thread), daemon=True)
    thread.start()

    # 与生产者线程并发消费：每产出一个 token 就立即 yield，真正逐字流式
    while True:
        kind, payload = await queue.get()
        if kind == "token":
            yield {"type": "token", "data": payload}
        elif kind == "done":
            yield {"type": "done", "usage": payload}
            return
        elif kind == "error":
            yield {"type": "error", "message": f"DeepSeek 生成失败: {payload}"}
            return
