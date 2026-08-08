"""RAG 管道编排器 — 串联检索和生成。

这是整个 RAG 系统的"总调度"：
  用户提问 → 意图分类 → (转人工? 直接给话术) → 智能路由检索 → (高风险? 忠实度校验) → 生成 → Self-RAG 软反思 → 返回

为什么不直接用 LlamaIndex 的 query_engine？
  - MVP 追求透明：每个步骤显式调用，用户能看清数据流
  - Phase 2 加 HyDE 路由时，需要在这里插一个判断逻辑
  - Phase 3 加 Self-RAG / 忠实度闭环 / 意图分类时，需要在这里插多道闸门
  - query_engine 是黑盒，不好插入自定义逻辑

Phase 2 检索路由策略：
  - 短查询（≤12 字 / 缺少关键词）→ routed_search (HyDE)
  - 长查询 → reranked_search（hybrid 召回 top-10 → bge-reranker-base 精排 top-5，含 Phase 3-A rank 融合保底）

Phase 3 质量保障（本文件是中枢）：
  - B. 意图分类 + 转人工：classify_intent 在检索前判断，escalated 直接给转接话术，不进 RAG
  - C. 忠实度闭环：仅"高风险"触发（检索置信度低 / query 含金额·时限等数字声明），
       预生成 → faithfulness_check → 不忠实则换无 rerank 的 hybrid 重检索+重生成+再校验（最多 1 次）

Phase 5（本次）：
  - Self-RAG 软反思：生成后对已产出回答做自我反思，模型判定需要补证据时精准补缺一次并追加补充话术
  - Phoenix 可观测性：OpenInference 自动 instrumentor 在应用启动时安装，
    所有 LLM 调用自动记录为 span，业务代码零埋点（见 app.observability.phoenix_client）
"""
import asyncio
import logging
import re
import math
import time
from contextlib import contextmanager
from typing import List, Dict, Any, AsyncGenerator, Optional

from app.config import RETRIEVAL_TOP_K
from app.rag.embedding import embed_query
from app.rag.retrieval import search  # 纯向量检索，保留作为备用 / 对照
from app.rag.hybrid import hybrid_search  # Phase 2-2：BM25+向量+RRF 混合检索
from app.rag.hybrid import reranked_search  # Phase 2-3：混合召回 + Cross-encoder 重排（含 Phase 3-A 保底）
from app.rag.hyde import routed_search  # Phase 2-4：HyDE 路由（短/歧义查询自动走这里）
from app.rag.generation import (
    generate,
    stream_generate,
    _build_context,
    _build_sources_list,
)
from app.rag.intent import classify_intent  # Phase 3-B
from app.rag.guardrails import faithfulness_check  # Phase 3-C
from app.rag.cache import get_cache  # 语义缓存：复用历史答案，跳过 LLM
from app.rag.self_rag import self_rag_refine  # Phase 5：Self-RAG 软反思 + 精准补缺
from app.rag.context_rewrite import rewrite_with_context  # Phase 4：多轮对话上下文改写

logger = logging.getLogger(__name__)


# ── 检索链路埋点（Phoenix 手动 span，补齐 LLM 自动埋点看不到的检索/rerank 阶段）──
# WHY：OpenInference 自动 instrumentor 只覆盖 OpenAI/DeepSeek 调用，
#   hybrid/routed 检索与 cross-encoder rerank 在 trace 里完全不可见，
#   命中率、检索路径、rerank 降级无从排查。这里用 phoenix_client.get_tracer()
#   手动包两个 span（retrieve / rerank），只加观测、绝不改变检索结果。
# 安全原则：Phoenix 未启用（get_tracer 返回 None）或任何埋点异常 → 降级 no-op，
#   业务代码照常执行，绝不因埋点导致检索报错。


@contextmanager
def _obs_span(name: str, kind: str):
    """安全创建 Phoenix span：yield span 对象或 None（no-op）。

    - Phoenix 未初始化 / tracer 不可用 → yield None，业务零开销继续；
    - span 创建/关闭本身异常 → 吞掉，绝不向业务传播。
    业务异常（with 体内抛出）正常向上传播，不被此处吞掉。
    """
    cm = None
    span = None
    try:
        from app.observability.phoenix_client import get_tracer

        tracer = get_tracer("app.rag.pipeline")
        if tracer is not None:
            cm = tracer.start_as_current_span(name)
            span = cm.__enter__()
            _set_span_attr(span, "openinference.span.kind", kind)
    except Exception as e:  # 埋点失败绝不影响检索
        logger.debug(f"创建 span[{name}] 失败（降级无埋点）: {e}")
        cm = None
        span = None
    try:
        yield span
    finally:
        if cm is not None:
            try:
                cm.__exit__(None, None, None)
            except Exception:
                pass


def _set_span_attr(span, key: str, value):
    """安全设置 span attribute：span 为 None 或设置失败时静默跳过。"""
    if span is None:
        return
    try:
        span.set_attribute(key, value)
    except Exception:
        pass


# ── 高风险判定（Phase 3-C：决定要不要跑忠实度校验）─────────────────────
# query 含这些关键词 = 极可能出现"具体数字/政策/承诺"，幻觉代价最高，必须校验。
_HIGH_RISK_KW = re.compile(
    r"元|￥|钱|金额|退款|赔偿|保修|发票|逾期|违约|天|小时|分钟|期限|比例|%|折扣|优惠|差价|保价|赔付"
)


def _top1_confidence(retrieved: List[Dict[str, Any]]) -> Optional[float]:
    """取 top-1 rerank 归一化分（70%）+ top1/top2 差距（30%）作为检索置信度。"""
    scores = []
    for c in retrieved:
        r = c.get("rerank_score")
        if r is None:
            v = float(c.get("score", 0))
            r = 1.0 / (1.0 + math.exp(-(v * 8 - 4)))
        scores.append(float(r))
    if not scores:
        return None
    top1 = scores[0]
    top2 = scores[1] if len(scores) > 1 else 0.0
    gap = max(0.0, top1 - top2)
    return 0.7 * top1 + 0.3 * gap


def _is_high_risk(query: str, retrieved: List[Dict[str, Any]]) -> bool:
    """是否触发忠实度闭环。

    两类信号任一命中即视为高风险：
      1. 检索置信度低（< 0.5）：检索本身不稳，生成更易跑偏
      2. query 含金额/时限等数字声明关键词：幻觉代价最高
    """
    conf = _top1_confidence(retrieved)
    if conf is not None and conf < 0.5:
        return True
    if _HIGH_RISK_KW.search(query):
        return True
    return False


def _escalation_script(intent: str) -> str:
    """转人工标准话术（按意图微调）。"""
    base = "您好，您的问题已为您转接人工客服专员，专员会尽快为您处理。"
    if intent == "refund_dispute":
        return base + "关于退款纠纷，人工专员会核对您的订单与退款记录后给出处理方案，请您稍候。"
    if intent == "complaint":
        return base + "您反馈的投诉我们非常重视，已生成工单，专员会与您跟进核实。"
    if intent == "escalation":
        return base + "已为您优先接入高级客服，请描述具体诉求，我们将全力协助解决。"
    if intent == "abuse":
        return "您好，我们致力于为您提供优质服务。已为您转接人工客服，请文明沟通，我们会尽快协助您。"
    return base


class RAGPipeline:
    """RAG 管道：检索增强生成的主流程（Phase 3 多闸门 + Phase 5 可观测/Self-RAG 版）。"""

    def __init__(self, top_k: int = RETRIEVAL_TOP_K):
        self.top_k = top_k

    def _retrieve(
        self,
        question: str,
        history: Optional[List[Dict[str, str]]] = None,
        top_k: Optional[int] = None,
    ) -> List[Dict[str, Any]]:
        """根据查询特征自动选择最优检索策略。

        Phase 4：多轮对话时先做上下文改写（指代消解），再用改写后查询检索。
          - history 非空 → rewrite_with_context 消解指代
          - history 为空 → 直接用原查询（零 LLM 调用）
          - context_rewrite 失败 → fail-open 用原查询

        短/歧义查询 → HyDE（生成假设答案再 embed → 混合检索 → rerank）
        长查询 → 纯 reranked_search（BM25+向量+CE，含 Phase 3-A rank 融合保底）

        Phoenix 埋点（只加观测、不改结果）：
          - retrieve span：包住整条 routed_search 链路，记录 query / 召回数 / 耗时；
          - rerank span：通过包装 rerank_fallback 注入——routed_search 长查询路径
            与 HyDE fail-open 降级路径都会走这个 fallback，两条路径的 rerank 均可见。
        """
        # Phase 4: 多轮对话上下文改写（指代消解）
        # 无历史跳过（零开销）；有历史调 LLM 改写；失败 fail-open 用原查询
        if history:
            try:
                question = rewrite_with_context(question, history=history)
            except Exception as e:
                logger.warning(f"context_rewrite 失败，fail-open 用原查询: {e}")

        query_embedding = embed_query(question)

        def _traced_rerank(q: str, q_emb, top_k: int = self.top_k):
            """reranked_search 的埋点包装：签名与 rerank_fallback 约定一致。"""
            with _obs_span("rerank", "RERANKER") as sp:
                _t0 = time.monotonic()
                _set_span_attr(sp, "input.value", q)
                # rerank 前候选池大小（reranked_search 召回层默认 candidate_n=10）
                _set_span_attr(sp, "rerank.pre_top_k", 10)
                _set_span_attr(sp, "rerank.post_top_k", top_k)
                results = reranked_search(q, q_emb, top_k=top_k)
                _set_span_attr(sp, "rerank.duration_ms", round((time.monotonic() - _t0) * 1000, 1))
                _set_span_attr(sp, "rerank.output_count", len(results))
                # 降级观测：结果为空 / 存在缺 rerank_score 的条目（走了向量分 sigmoid 保底）
                degraded = (not results) or any(
                    c.get("rerank_score") is None for c in results
                )
                _set_span_attr(sp, "rerank.degraded", bool(degraded))
                return results

        with _obs_span("retrieve", "RETRIEVER") as sp:
            _t0 = time.monotonic()
            _set_span_attr(sp, "input.value", question)
            _effective_top_k = top_k or self.top_k
            _set_span_attr(sp, "retrieval.top_k", _effective_top_k)
            retrieved = routed_search(
                question,
                query_embedding,
                top_k=_effective_top_k,
                rerank_fallback=_traced_rerank,
            )
            _set_span_attr(sp, "retrieval.duration_ms", round((time.monotonic() - _t0) * 1000, 1))
            _set_span_attr(sp, "retrieval.documents.count", len(retrieved))
            # 记录 top 候选摘要（OpenInference retrieval.documents 语义约定的轻量版）
            for i, c in enumerate(retrieved[:5]):
                _set_span_attr(sp, f"retrieval.documents.{i}.document.id", str(c.get("id", "")))
                _set_span_attr(
                    sp, f"retrieval.documents.{i}.document.score", float(c.get("score", 0.0))
                )
            return retrieved

    def query(
        self,
        question: str,
        conversation_history: List[Dict[str, str]] = None,
    ) -> Dict[str, Any]:
        """同步查询：问题 → 检索 → 生成（供评测/脚本用）。"""
        retrieved = self._retrieve(question, history=conversation_history)
        result = generate(question, retrieved, conversation_history)
        return result

    async def _stream_text(self, text: str):
        """把一个完整字符串切成 1~4 字片段，按 token 事件逐片 yield（打字机效果）。

        注意：这里是「把已生成的完整答案切片输出」，不是真正的 LLM 流式
        （真正流式走 generation.stream_generate）。
        为避免所有片段在同一事件循环 tick 内一次性产完、客户端看到「整段瞬间炸出」
        （与 B1 伪流式同一类症状），每片之间 `await asyncio.sleep(0)` 让出 event loop，
        使 SSE 能逐片 flush 到客户端。
        """
        for piece in re.findall(r".{1,4}", text):
            yield {"type": "token", "data": piece}
            await asyncio.sleep(0)

    def _produce_verified(
        self,
        question: str,
        retrieved: List[Dict[str, Any]],
        conversation_history: List[Dict[str, str]] = None,
    ) -> Dict[str, Any]:
        """高风险硬闸门：首轮生成 → 忠实度校验 → 不通过则换 hybrid 重检索+重生成（最多1次）。

        返回 {answer, retrieved, usage}。retrieved 是最终用于展示来源的集合。
        """
        gen = generate(question, retrieved, conversation_history)
        answer = gen["answer"]
        usage = dict(gen.get("usage", {}))
        context = _build_context(retrieved)

        check = faithfulness_check(question, answer, context)
        if not check["faithful"]:
            q_emb = embed_query(question)
            # 忠实度不通过的重检索路径同样埋点（标记 re_retrieval，便于 trace 区分）
            with _obs_span("retrieve", "RETRIEVER") as sp:
                _set_span_attr(sp, "input.value", question)
                _set_span_attr(sp, "retrieval.re_retrieval", True)
                _t0 = time.monotonic()
                retrieved2 = hybrid_search(question, q_emb, top_k=self.top_k)
                _set_span_attr(
                    sp, "retrieval.duration_ms", round((time.monotonic() - _t0) * 1000, 1)
                )
                _set_span_attr(sp, "retrieval.documents.count", len(retrieved2))
            gen2 = generate(question, retrieved2, conversation_history)
            answer = gen2["answer"]
            retrieved = retrieved2
            usage = dict(gen2.get("usage", {}))
        return {"answer": answer, "retrieved": retrieved, "usage": usage}

    async def stream_query(
        self,
        question: str,
        conversation_history: List[Dict[str, str]] = None,
        session_id: str = None,
        tenant_id: str = "default",
    ) -> AsyncGenerator[Dict[str, Any], None]:
        """流式查询（SSE 用）。事件序列：

          intent → (转人工) sources(空)+token×N+done
                → (正常)   sources + token×N [+ Self-RAG 补充 token×N] + done(self_rag 信号)

        Step 0: 语义缓存优先（任何 LLM 调用之前）
        Step 1: 意图分类（线程池）
        Step 2: 转人工分支 / RAG 分支
        Step 3: RAG 分支内做 Self-RAG 软反思（生成后反思 + 按需精准补缺检索，追加补充话术）
        """
        try:
            # ── 缓存作用域（B5 修复）──
            # 首轮（无历史）：session_id 留空 → 租户内全局共享，保留高频 FAQ 复用收益
            # 多轮（有历史）：绑定具体 session_id → 仅本会话命中，防上下文答案跨会话泄漏
            scope_session = session_id if conversation_history else ""

            # ── Step 0: 语义缓存优先 ──
            # WHY: 命中即直接 replay 旧答案——连意图分类的 DeepSeek 调用都省了，
            #       这才是语义缓存真正的收益：首 token <50ms、零 LLM token 成本。
            cache_hit = await get_cache().lookup(
                question, tenant_id=tenant_id, session_id=scope_session
            )
            if cache_hit:
                intent_info = cache_hit.get("intent") or {
                    "intent": "consult",
                    "escalated": False,
                    "reason": "缓存命中",
                }
                yield {"type": "intent", "data": intent_info}
                yield {"type": "sources", "data": cache_hit["sources"]}
                async for ev in self._stream_text(cache_hit["answer"]):
                    yield ev
                yield {
                    "type": "done",
                    # cached=True 让前端显示"⚡ 缓存命中"；total_tokens=0 表示零 LLM 成本
                    "usage": {"cached": True, "total_tokens": 0},
                    "intent": intent_info,
                    "escalated": False,
                    "cached": True,
                }
                try:
                    await get_cache().bump_hit(cache_hit["id"])
                except Exception as e:
                    logger.warning(f"语义缓存命中计数失败（不影响回答）: {e}")
                return

            # ── Step 1 & 2 并行：意图分类 ∥ 检索（TTFT 优化）──
            # WHY：短查询走 HyDE 时，检索内部含一次 DeepSeek 调用（生成假设文档），
            #   与意图分类的 DeepSeek 调用串行叠加 → 首 token 被两条 LLM 链路拖慢。
            #   二者无依赖（检索不依赖意图结果），并行启动后：
            #     - 意图先完成，用于转人工即时决策；检索在后台继续；
            #     - 转人工分支显式取消检索任务（不浪费/不阻塞话术输出）。
            #   墙钟从「意图耗时 + 检索耗时」降为「max(意图, 检索)」，省掉一段串行 LLM 等待。
            _t0 = time.monotonic()
            intent_task = asyncio.create_task(
                asyncio.to_thread(classify_intent, question, conversation_history)
            )
            retrieve_task = asyncio.create_task(
                asyncio.to_thread(self._retrieve, question, conversation_history)
            )

            # 先等意图：转人工分支需要它立刻决策
            intent_info = await intent_task
            intent_dur = time.monotonic() - _t0
            yield {"type": "intent", "data": intent_info}

            # ── 转人工分支：不进 RAG，直接流式输出标准话术 ──
            if intent_info.get("escalated"):
                # 取消后台检索（转人工无需检索结果）；吞掉完成/异常回调避免 asyncio 警告
                retrieve_task.cancel()
                retrieve_task.add_done_callback(
                    lambda t: t.exception() if not t.cancelled() else None
                )
                script = _escalation_script(intent_info["intent"])
                yield {"type": "sources", "data": []}
                async for ev in self._stream_text(script):
                    yield ev
                yield {
                    "type": "done",
                    "usage": {},
                    "intent": intent_info,
                    "escalated": True,
                }
                return

            # 非转人工：取并行检索的结果（若检索异常，await 会抛出，由外层 try 捕获）
            retrieved = await retrieve_task
            retrieve_dur = time.monotonic() - _t0
            logger.info(
                f"[TTFT-parallel] intent={intent_dur:.2f}s retrieve={retrieve_dur:.2f}s "
                f"wall_before_generate={max(intent_dur, retrieve_dur):.2f}s "
                f"(serial 等价={intent_dur + retrieve_dur:.2f}s)"
            )

            full_answer = ""
            usage: Dict[str, Any] = {}
            retrieved_final = retrieved

            if _is_high_risk(question, retrieved):
                # 高风险：先走硬闸门（生成+忠实度校验+必要时重检索），再切片流式
                verified = await asyncio.to_thread(
                    self._produce_verified, question, retrieved, conversation_history
                )
                full_answer = verified["answer"]
                usage = verified["usage"]
                retrieved_final = verified["retrieved"]
                yield {"type": "sources", "data": _build_sources_list(retrieved_final)}
                async for ev in self._stream_text(full_answer):
                    yield ev
            else:
                # 低风险：真正流式（首 token 快），边生成边切片输出
                sources_sent = False
                async for ev in stream_generate(question, retrieved, conversation_history):
                    etype = ev.get("type")
                    if etype == "sources":
                        yield ev
                        sources_sent = True
                    elif etype == "token":
                        full_answer += ev.get("data", "")
                        yield ev
                    elif etype == "done":
                        usage = ev.get("usage", {})
                    elif etype == "error":
                        # ── B3 修复：LLM 生成失败 → 透传 error 事件给用户，
                        #    立即返回：绝不写语义缓存、绝不发假 done
                        #    （否则空答案会被缓存并当成功回放给后续相似问题）。
                        logger.error(f"stream_generate 失败（不缓存、不假 done）: {ev.get('message')}")
                        yield {"type": "error", "message": ev.get("message", "生成失败")}
                        return
                if not sources_sent:
                    yield {"type": "sources", "data": _build_sources_list(retrieved)}

            # ── Step 3: Self-RAG 软反思（生成后）──
            # 对已产出的完整回答做自我反思；模型判定需要补检索时，精准补缺一次并追加补充话术。
            # 加法性质：不影响已流式输出的首轮回答，仅在确有缺失时补充（读起来像"哦对了还有一点…"）。
            refined = await asyncio.to_thread(
                self_rag_refine,
                question,
                retrieved_final,
                conversation_history,
                full_answer,
                _build_context(retrieved_final),
                intent=intent_info["intent"],  # 透传意图，供多跳补缺做元数据预过滤（有默认值，旧调用兼容）
            )
            reflect = refined["reflect"]
            if refined["refined"]:
                async for ev in self._stream_text(refined["answer"]):
                    # 追加到同一条助手消息（前端按 token 累加，无需新消息）
                    full_answer += ev.get("data", "")
                    yield ev
                du = refined.get("usage_delta", {})
                if du:
                    usage["total_tokens"] = usage.get("total_tokens", 0) + du.get("total_tokens", 0)
                    usage["prompt_tokens"] = usage.get("prompt_tokens", 0) + du.get("prompt_tokens", 0)
                    usage["completion_tokens"] = (
                        usage.get("completion_tokens", 0) + du.get("completion_tokens", 0)
                    )

            # ── 写缓存（安全答案）──
            # 转人工路径已在上面 return，不会到这里；高风险答案已通过忠实度校验，可安全缓存。
            # B3 守卫：仅当 full_answer 非空才缓存。LLM 出错时 full_answer 为空，
            #   若写进语义缓存，后续相似问题会被零 LLM、绕校验地永久 replay 空回复。
            if full_answer and full_answer.strip():
                try:
                    sources_data = _build_sources_list(retrieved_final)
                    await get_cache().store(
                        question,
                        full_answer,
                        sources_data,
                        intent_info,
                        tenant_id=tenant_id,
                        session_id=scope_session,
                    )
                except Exception as e:
                    logger.warning(f"语义缓存写入失败（不影响本次回答）: {e}")
            else:
                logger.warning("full_answer 为空，跳过语义缓存写入（B3 守卫：避免空答案污染缓存）")

            yield {
                "type": "done",
                "usage": usage,
                "intent": intent_info,
                "escalated": False,
                "cached": False,
                "self_rag": {
                    "grounded": reflect.get("grounded"),
                    "confidence": reflect.get("confidence"),
                    "refined": refined.get("refined", False),  # 修正：来自 self_rag_refine 的 refined 布尔（原代码误读 reflect，恒为 False）
                    "missing": reflect.get("missing", []),
                },
            }
        except Exception as e:
            logger.error(f"stream_query 异常: {e}")
            raise


# 全局管道实例（懒加载）
_pipeline: Optional[RAGPipeline] = None


def get_pipeline() -> RAGPipeline:
    """获取 RAG 管道单例。"""
    global _pipeline
    if _pipeline is None:
        _pipeline = RAGPipeline()
    return _pipeline
