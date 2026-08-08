"""HyDE 检索（Phase 2-4）— Hypothetical Document Embeddings（假设文档嵌入）。

核心思想
========
对短查询 / 歧义查询，直接用原句做向量检索往往召回不佳：
  例如「包邮吗」三个字，向量空间里很难命中「订单金额满 99 元包邮」这种
  包含具体数字 / 规则的知识库原文。HyDE 的做法是「先扩写、再检索」：

  1) 用 LLM 把用户的「短问句」扩写成一段「假设的知识库原文」
     （模拟客服 FAQ 文档，含具体规则 / 数字，第三人称、客观陈述）
  2) 再对这段「假设文档」做向量化 + 检索

因为「假设文档」与「真实知识库原文」在措辞 / 用词上高度接近，
它的嵌入向量比原短句更容易命中真实块，从而改善短 / 歧义查询的召回。

为什么叠加在 hybrid 之上（而非纯向量）？
  - 向量侧：用「假设文档的嵌入」替代「原查询的嵌入」
  - 词法侧：仍用原查询走 BM25（保留关键词命中能力）
  - 二者 RRF 融合 → HyDE 只增强「语义侧」，不影响「词法侧」，取长补短

路由（routed_search）
===================
启发式：查询字符数 ≤ 阈值（默认 12）视为「短 / 歧义」，走 HyDE；
否则走 hybrid（长查询语义已足够清晰，不必多花一次 LLM 调用）。
这样日常长问题零额外延迟，短问题获得召回增益，作为管道新的服务默认层。

优雅失败
========
DEEPSEEK_API_KEY 缺失或 LLM 调用异常 → 抛清晰错误，绝不返回伪造文本。
routed_search 对 HyDE 整段做了 fail-open 包裹：若 HyDE（假设文档生成）连重试后仍失败，
自动降级到普通 rerank 检索（用原查询向量），不让短查询的整条检索链路因 LLM 抖动而崩溃。
这与项目内 intent / self_rag / guardrails 的 fail-open 风格一致。
"""
import logging
import time

from app.config import DEEPSEEK_API_KEY, DEEPSEEK_MODEL
from app.rag.embedding import embed_query
from app.rag.hybrid import hybrid_search
from app.rag.adaptive_search import adaptive_search_sync

logger = logging.getLogger(__name__)


# ───────────────────── 可调参数 ─────────────────────
# 路由阈值：查询字符数 ≤ 此值视为短 / 歧义，走 HyDE。
# （中文电商查询普遍较短，阈值取 12 能覆盖绝大多数残留短查询，又不误伤长句。）
HYDE_ROUTE_CHAR_THRESHOLD = 12

# HyDE 假设文档生成的超参：低温度保证稳定、贴近知识库原文风格。
_HYDE_TEMPERATURE = 0.3
_HYDE_MAX_TOKENS = 200

# 生成重试：DeepSeek 偶发返回空内容 / 网络抖动 / 限流，最多重试次数（退避 2s）。
# 注意：重试只针对「空响应 / 瞬时异常」，绝不伪造结果；全部失败才抛清晰错误。
_HYDE_MAX_RETRIES = 4
_HYDE_RETRY_BACKOFF = 2.0


# ───────────────────── Prompt 设计 ─────────────────────
# system：把模型定位为「知识库文档撰写者」，要求输出「假设 FAQ 原文」，
#   明确禁止以助手口吻回答，禁止解释，自带具体规则 / 数字。
_SYSTEM_PROMPT = """你是一个电商平台的【知识库 FAQ 文档撰写助手】。

你的任务：根据用户的问题，撰写一段【模拟的知识库原文】——就像客服 FAQ 文档里会写的那样：
  - 用客观、第三人称的语气直接陈述规则与条款，不要称呼用户、不要以助手口吻回复；
  - 必须包含具体的数字 / 条件（如金额、天数、门槛、适用范围）；
  - 长度控制在 2-4 句，聚焦与该问题最相关的那条政策；
  - 只输出这段假设文档的正文，不要任何解释、不要 markdown 代码块、不要前后缀。"""

# user：把用户的真实短问句喂进去，要求产出可检索的「文档体」。
_USER_TEMPLATE = """用户的问题是：{query}

请写一段 2-4 句的客服 FAQ 知识库原文，直接点明相关规则与具体数字（如金额、天数、条件），
仿照知识库文档的客观陈述风格。只输出假设文档正文，不要任何解释。"""


# ───────────────────── OpenAI 客户端单例（指向 DeepSeek API）─────────────────────
# 复用 generation.get_client() 的客户端单例；Phoenix OpenAIInstrumentor 自动埋点，
# HyDE 的假设文档生成调用同样会被自动记录为 span，无需任何手动包装。


def get_client():
    """获取 OpenAI 兼容客户端（指向 DeepSeek API，Phoenix 自动埋点）。

    Raises:
        RuntimeError: DEEPSEEK_API_KEY 未配置时抛出。
    """
    if not DEEPSEEK_API_KEY:
        raise RuntimeError(
            "未配置 DEEPSEEK_API_KEY，无法生成 HyDE 假设文档。\n"
            "请在 backend/.env 中填入有效的 DeepSeek API Key 后再试。"
        )
    from app.rag.generation import get_client as _gen_get_client

    return _gen_get_client()


def _clean_doc(raw: str) -> str:
    """轻量清洗 LLM 输出：去首尾空白，剥离可能的 ``` 代码围栏。

    仅做格式清理，绝不改写语义、绝不伪造内容。
    """
    text = raw.strip()
    # 去除成对的 ``` 围栏（模型偶尔会用 markdown 包裹）
    if text.startswith("```") and text.endswith("```"):
        inner = text.strip("`")
        # 去掉首行可能存在的语言标识（如 ```text）
        if "\n" in inner:
            inner = inner.split("\n", 1)[1]
        text = inner.strip()
    return text


def generate_hypothetical_doc(query: str) -> str:
    """用 DeepSeek 生成一段「假设的知识库原文」，用于改善短 / 歧义查询的召回。

    Args:
        query: 用户原始问句（短 / 歧义型效果最佳）。

    Returns:
        一段模拟客服 FAQ 原文的字符串（2-4 句，含具体规则 / 数字）。
        注意：是「仿知识库原文风格」，不是以助手口吻回答用户。

    Raises:
        RuntimeError: DEEPSEEK_API_KEY 缺失或 LLM 调用异常 / 返回空时抛出，
                      绝不返回任何伪造文本。
    """
    if not query or not query.strip():
        raise ValueError("HyDE 查询为空，无法生成假设文档。")

    client = get_client()
    messages = [
        {"role": "system", "content": _SYSTEM_PROMPT},
        {"role": "user", "content": _USER_TEMPLATE.format(query=query.strip())},
    ]

    last_err = ""
    for attempt in range(1, _HYDE_MAX_RETRIES + 1):
        try:
            resp = client.chat.completions.create(
                model=DEEPSEEK_MODEL,
                messages=messages,
                temperature=_HYDE_TEMPERATURE,
                max_tokens=_HYDE_MAX_TOKENS,
            )
        except Exception as e:
            last_err = f"LLM 调用异常：{e}"
            if attempt < _HYDE_MAX_RETRIES:
                time.sleep(_HYDE_RETRY_BACKOFF)
                continue
            break

        raw = (resp.choices[0].message.content or "").strip()
        doc = _clean_doc(raw)
        if doc:
            return doc
        # 空响应：偶发情况，退避后重试
        last_err = "LLM 返回空内容"
        if attempt < _HYDE_MAX_RETRIES:
            time.sleep(_HYDE_RETRY_BACKOFF)
            continue
        break

    raise RuntimeError(
        f"HyDE 假设文档生成失败（已重试 {_HYDE_MAX_RETRIES} 次，最终：{last_err}），\n"
        "未返回任何伪造结果，请检查 DEEPSEEK_API_KEY / 网络 / DEEPSEEK_MODEL 是否可用。"
    )


def hyde_embedding(query: str) -> list:
    """生成假设文档并向量化，返回其嵌入向量（用假设文档的向量做检索）。"""
    doc = generate_hypothetical_doc(query)
    return embed_query(doc)


def hyde_search(query: str, top_k: int = 5) -> list:
    """HyDE 检索：用「假设文档的嵌入」做 hybrid 检索。

    - 向量侧：假设文档的嵌入（增强语义侧召回）
    - 词法侧：原查询（保留 BM25 关键词命中）
    - 二者 RRF 融合，返回格式同 hybrid_search。

    Args:
        query: 用户原始问句（短 / 歧义型）。
        top_k: 返回块数（默认 5）。
    """
    emb = hyde_embedding(query)
    return hybrid_search(query_text=query, query_embedding=emb, top_k=top_k)


# 业务明确关键词：短查询含这些词时语义已明确，HyDE 假设文档反而编造错误事实（ablation 实测）。
# 这些词覆盖电商客服核心类目，命中任一即视为「有明确名词」，跳过 HyDE 走 baseline。
_BUSINESS_KEYWORDS = (
    "退款", "退货", "换货", "包邮", "发票", "物流", "快递", "配送",
    "会员", "积分", "优惠券", "秒杀", "价保", "预售", "定金", "尾款",
    "账户", "密码", "发票", "抬头", "维权", "投诉", "维修", "保修",
    "虚假发货", "丢件", "破损", "价保", "降价", "回收", "旧手机",
)

# 模糊信号词：含这些词的查询大概率需要上下文消解，HyDE 假设文档可补充语义。
_AMBIGUOUS_SIGNALS = ("那个", "这个", "它", "呢", "怎么办", "怎么弄", "不行", "可以吗", "能")


def _has_business_keyword(query: str) -> bool:
    """查询是否含明确业务名词（命中则语义已明确，无需 HyDE）。"""
    return any(kw in query for kw in _BUSINESS_KEYWORDS)


def is_short_or_ambiguous(query: str) -> bool:
    """启发式判断查询是否短 / 歧义（路由用）。

    两层判断（ablation 驱动优化）：
      1. 字符数 ≤ 阈值 → 候选短查询
      2. 短查询若含明确业务关键词（退款/包邮/发票...）→ 语义已明确，跳过 HyDE 走 baseline
         （ablation 实测：HyDE 对"包邮吗"等查询编造错误事实，假设文档"满88元包邮"与库"满99元"不符）
      3. 短查询无明确名词 + 含模糊信号词（那个/怎么办...）→ 走 HyDE 补充语义

    长查询（>阈值）一律不走 HyDE（语义已足够丰富）。
    """
    q = query.strip()
    if len(q) > HYDE_ROUTE_CHAR_THRESHOLD:
        return False
    # 短查询含明确业务关键词 → 语义明确，跳过 HyDE
    if _has_business_keyword(q):
        return False
    # 短查询无明确名词 → 走 HyDE 补充语义
    return True


def routed_search(
    query: str,
    query_embedding: list = None,
    top_k: int = 5,
    rerank_fallback=None,
) -> list:
    """路由检索：短 / 歧义查询走 HyDE，否则走 rerank fallback。

    作为管道新的服务默认层：
      - 短查询（≤HYDE_ROUTE_CHAR_THRESHOLD 字）→ hyde_search
        原因：用户口语化短查询（"叠加吗"、"怎么退"）字面命中低，
        HyDE 先用 DeepSeek 生成假设答案再 embed，召回更准
        注意：HyDE 链路里没用 cross-encoder rerank（避免 +5s 延迟叠加），
        依赖 hybrid BM25+RRF 融合兜底精度
      - 长查询 → rerank_fallback（默认 reranked_search）
        原因：长查询有明确关键词，BM25+向量+CE 链路 HitRate@5 = .963 最优

    Args:
        query: 用户原始问句。
        query_embedding: 可选预计算向量（避免重复 embed）。
        top_k: 返回块数（默认 5）。
        rerank_fallback: 长查询回退检索函数（默认 reranked_search）。
                        设为 hybrid_search 可观察无 rerank 效果。

    Returns:
        与 hybrid_search 一致的列表：[{id, content, score, metadata, ...}, ...]。
    """
    if rerank_fallback is None:
        from app.rag.hybrid import reranked_search
        rerank_fallback = reranked_search

    # Phase 4-1: adaptive_search 路由层
    # complex/multi_hop 查询走 adaptive_search（查询分解/GraphRAG），short/simple 走原 HyDE 链路。
    # 保留 rerank_fallback 注入：adaptive_search 内部 fail-open 兜底用 reranked_search，
    # 此处对 complex/multi_hop 不传 rerank_fallback（observability 降级，可接受）。
    try:
        from app.rag.query_type import classify_query_type, QueryType
        from app.rag.graph import get_graph_instance
        kg = None
        try:
            kg = get_graph_instance()
        except Exception:
            pass
        qtype = classify_query_type(query, kg=kg)
        if qtype in (QueryType.COMPLEX, QueryType.MULTI_HOP):
            # adaptive_search_sync 内部处理 asyncio 嵌套（fail-open 降级 reranked_search）
            result = adaptive_search_sync(query, top_k=top_k)
            if result:
                return result
            logger.warning("adaptive_search 返回空，降级原 routed_search 链路")
    except Exception as e:
        logger.warning(f"adaptive_search 路由失败（fail-open 降级原链路）: {e}")

    if is_short_or_ambiguous(query):
        try:
            return hyde_search(query, top_k=top_k)
        except Exception as e:
            # fail-open：HyDE 只是增强手段，LLM 偶发空响应/抖动不应让整条检索失败。
            # 降级到纯向量 baseline（ablation 实测：rerank 在短/模糊查询上劣于 baseline，
            # BM25 中文分词噪声 + 小语料 rerank 无增益；短查询也不需要 GraphRAG 多跳）。
            logger.warning(f"HyDE 生成失败，降级到纯向量 baseline 检索：{e}")
            if query_embedding is None:
                query_embedding = embed_query(query)
            from app.rag.retrieval import search as _vector_search
            return _vector_search(query_embedding, top_k=top_k)
    # 长查询：用 rerank 链路（pipeline 阶段再按 is_short 判断）
    if query_embedding is None:
        query_embedding = embed_query(query)
    return rerank_fallback(query, query_embedding, top_k=top_k)
