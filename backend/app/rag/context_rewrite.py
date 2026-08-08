"""context_rewrite — 多轮对话上下文改写（指代消解 + 上下文补全）。

Source: plan/rag-query-rewrite-adaptive Phase 4 step 10
AC-8: 多轮对话 HitRate@5 >= 0.85（指代消解后检索命中）
AC-14: fail-open（LLM 失败/无历史 返回原查询）

核心场景：
  1. 指代消解：用户说「那个还包邮吗」+ 历史提到 iPhone → 改写为「iPhone 15 还包邮吗」
  2. 上下文补全：用户说「怎么办」+ 历史提到退款 → 改写为「退款怎么办」
  3. 独立查询：用户说「运费怎么计算」+ 任何历史 → 保持原查询（无需改写）

与 query_rewrite.py 的关系：
  - query_rewrite 处理「单轮查询改写」（expand/decompose/hyde）
  - context_rewrite 处理「多轮上下文改写」（依赖 conversation_history）
  - 两者正交，pipeline 先调 context_rewrite 消解指代，再调 routed_search 检索

fail-open 设计：
  - 无历史 / 空历史 → 返回原查询（无需 LLM 调用，零开销）
  - LLM 异常 / 返回空 / 返回非字符串 → 返回原查询
"""
import logging
from typing import List, Dict, Optional

logger = logging.getLogger(__name__)

# 历史截断：只取最近 3 轮（6 条消息），防止 prompt 过长
_MAX_HISTORY_TURNS = 3


def _format_history(history: Optional[List[Dict]]) -> str:
    """格式化对话历史为 prompt 片段（只取最近 3 轮）。

    Args:
        history: [{"role": "user"|"assistant", "content": "..."}, ...]

    Returns:
        格式化后的历史文本，空历史返回空字符串
    """
    if not history:
        return ""
    recent = history[-_MAX_HISTORY_TURNS * 2:]  # 每轮 2 条（user+assistant）
    lines = [f'{h["role"]}: {h["content"]}' for h in recent if h.get("content")]
    if not lines:
        return ""
    return "\n对话历史：\n" + "\n".join(lines) + "\n"


def _build_rewrite_prompt(query: str, history: Optional[List[Dict]]) -> str:
    """构建上下文改写 prompt。"""
    history_text = _format_history(history)
    return f"""你是多轮对话上下文改写专家。请根据对话历史，将用户的当前查询改写为「独立可检索的完整查询」。

当前查询：{query}
{history_text}

改写规则：
1. 指代消解：将「那个」「这个」「它」等代词替换为历史中提到的具体实体
2. 上下文补全：将省略的主语/宾语补全为历史中提到的内容
3. 独立查询保持原意：如果当前查询已经独立完整，不要改写，直接返回原查询
4. 只输出改写后的查询文本，不要任何解释、不要 markdown 代码块、不要前后缀"""


def _call_llm(prompt: str) -> str:
    """调用 DeepSeek LLM 做上下文改写，返回改写后的查询文本。

    被设计为可独立 mock（测试 patch app.rag.context_rewrite._call_llm）。
    """
    from app.rag.generation import get_client
    from app.config import DEEPSEEK_MODEL

    client = get_client()
    response = client.chat.completions.create(
        model=DEEPSEEK_MODEL,
        messages=[
            {"role": "system", "content": "你是多轮对话上下文改写专家，只输出改写后的查询文本。"},
            {"role": "user", "content": prompt},
        ],
        temperature=0.2,  # 低温度保证改写稳定
    )
    return response.choices[0].message.content.strip()


def _clean_response(text: str) -> str:
    """轻量清洗 LLM 输出：去首尾空白，剥离可能的 ``` 围栏。"""
    if not text:
        return ""
    result = text.strip()
    # 去除成对的 ``` 围栏
    if result.startswith("```") and result.endswith("```"):
        inner = result.strip("`")
        if "\n" in inner:
            inner = inner.split("\n", 1)[1]
        result = inner.strip()
    return result


def rewrite_with_context(query: str, history: Optional[List[Dict]] = None) -> str:
    """多轮对话上下文改写主入口。

    Args:
        query: 用户当前查询
        history: 对话历史 [{"role": "user"|"assistant", "content": "..."}, ...]
                 None 或空列表表示无历史

    Returns:
        改写后的查询字符串。无历史或 LLM 失败时返回原查询（fail-open）。

    Fail-open:
        - 无历史 / 空历史 → 返回原查询（零 LLM 调用）
        - LLM 异常 / 返回空 / 返回非字符串 → 返回原查询
    """
    # 无历史直接返回原查询（零开销）
    if not history or not any(h.get("content") for h in history):
        return query

    try:
        prompt = _build_rewrite_prompt(query, history)
        result = _call_llm(prompt)
        cleaned = _clean_response(result)
        if not cleaned or not isinstance(cleaned, str):
            logger.warning("context_rewrite 返回空，fail-open 返回原查询")
            return query
        return cleaned
    except Exception as e:
        logger.warning(f"context_rewrite 失败，fail-open 返回原查询: {e}")
        return query
