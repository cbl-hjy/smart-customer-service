"""混合检索（Phase 2-2）— BM25 词法检索 + 向量稠密检索 + RRF 倒数排名融合。

Phase 1 基线只用「纯向量检索」（语义召回），对短查询 / 关键词型问题容易失分：
  例如「怎么开发票」「包邮吗」这类字面关键词未充分出现在 embedding 空间时，
  向量相似度不稳定。本模块在向量召回之外，叠加一层 BM25 词法召回，
  再用 RRF（Reciprocal Rank Fusion）把两套排名融合，取长补短。

核心思路：
  - BM25：基于词频 / 逆文档频率的词法匹配，对「关键词命中」非常敏感。
  - 向量：基于语义，对「同义转述」很稳，但关键词短查询易漂移。
  - RRF：对每个结果集按 1-based 排名累加 1/(k+rank)，不依赖分数量纲，
         因此能天然融合「BM25 分数（可能为负/无界）」与「向量相似度（0~1）」。

为何不直接用 LlamaIndex 的 BM25Retriever？
  - MVP 追求透明：16 块小语料，自己维护 BM25Okapi 单例一目了然。
  - RRF 融合逻辑几行就能写清楚，便于与评测脚本一一对应、核对增益。
"""
import re
import math
from typing import List, Dict, Any, Optional, Tuple

import jieba
from rank_bm25 import BM25Okapi

from app.config import CHROMA_DB_PATH
from app.rag.retrieval import search, COLLECTION_NAME, get_client


# ───────────────────── 中文分词 ─────────────────────
# 纯标点 / 空白 token 对 BM25 没有区分度，过滤掉（如「？」「，」「 」）。
# 中文汉字属于正则 \w（Python3 re 默认 unicode），因此「发票」不会被误判为标点。
_PUNCT_RE = re.compile(r"^[\s\W_]+$")


def tokenize(text: str) -> List[str]:
    """用 jieba 做中文分词，过滤纯标点 / 空白 token，返回 token 列表。

    - 英文、数字（如「99」「APP」）保留，它们是有意义的词法信号。
    - 字母数字混合的 token（如「faq」）同样保留。
    """
    if not text:
        return []
    tokens = jieba.lcut(text)
    out: List[str] = []
    for t in tokens:
        t = t.strip()
        if not t:
            continue
        if _PUNCT_RE.match(t):  # 纯标点 / 空白，丢弃
            continue
        out.append(t)
    return out


# ───────────────────── BM25 索引（模块级懒加载单例）─────────────────────
# 与 retrieval.get_client 同样的「首次访问才构建」写法，避免 import 时触发重活。
_bm25: Optional[BM25Okapi] = None
_bm25_ids: Optional[List[str]] = None      # 与 BM25 语料顺序一致的块 id 列表
_bm25_docs: Optional[Dict[str, str]] = None   # id -> 块正文（content 兜底）
_bm25_metas: Optional[Dict[str, Dict]] = None  # id -> 元数据（metadata 兜底）


def _build_bm25_index():
    """从 chroma 读回全部文本块，构造 BM25Okapi 单例。

    仅构建一次；之后所有 bm25_search 复用同一索引。
    """
    global _bm25, _bm25_ids, _bm25_docs, _bm25_metas

    # 复用 retrieval 的 ChromaDB 单例，避免在本模块再开一个 PersistentClient
    # （双 client 指向同一路径在并发/重入场景下会触发 chroma 的"已存在实例"冲突，
    #   且配置可能与单例不一致；统一用单例即可消除这类隐患）。
    client = get_client()
    col = client.get_collection(COLLECTION_NAME)
    # 注：chromadb 的 get() 中 ids 永远随返回，include 不能含 "ids"，
    # 只需声明 documents / metadatas 即可（distances 不属于 get 的合法项）。
    data = col.get(include=["documents", "metadatas"])

    ids = data["ids"]
    docs = data["documents"]
    metas = data.get("metadatas") or [{} for _ in ids]

    # 每个 doc 切词后作为 BM25 语料；语料顺序与 ids 一一对应。
    tokenized = [tokenize(d) for d in docs]
    _bm25 = BM25Okapi(tokenized)
    _bm25_ids = ids
    _bm25_docs = {i: d for i, d in zip(ids, docs)}
    _bm25_metas = {i: m for i, m in zip(ids, metas)}


def bm25_search(query: str, top_n: int = 20) -> List[Tuple[str, float]]:
    """BM25 词法检索：返回前 top_n 个 (id, bm25_score)，按分数降序。

    Args:
        query: 用户原始问句（文本，未向量化）。
        top_n: 返回候选数（默认 20，远大于 16 块语料，保证覆盖全集）。
    """
    global _bm25
    if _bm25 is None:
        _build_bm25_index()

    tokens = tokenize(query)
    scores = _bm25.get_scores(tokens)  # numpy 数组，顺序与 _bm25_ids 对齐
    paired = list(zip(_bm25_ids, scores.tolist()))
    paired.sort(key=lambda x: x[1], reverse=True)

    return [(bid, float(s)) for bid, s in paired[:top_n]]


def hybrid_search(
    query_text: str,
    query_embedding: List[float],
    top_k: int = 5,
    rrf_k: int = 60,
    bm25_top_n: int = 20,
    where: Optional[Dict] = None,
) -> List[Dict[str, Any]]:
    """混合检索：向量召回 + BM25 召回 + RRF 倒数排名融合。

    RRF 公式：对每个结果集，按 1-based 排名累加 score += 1/(rrf_k + rank)。
    最终按融合分降序取前 top_k。

    Args:
        query_text: 用户原始问句（BM25 用词）。
        query_embedding: 查询向量（向量召回用）。
        top_k: 最终返回数（默认 5）。
        rrf_k: RRF 平滑常数（默认 60，标准取值）。
        bm25_top_n: 两套召回各自取多少候选参与融合（默认 20）。
        where: 可选元数据过滤（chroma where 语法，如 {"category": {"$in": [...]}}）。
               仅透传给「向量侧」search 做预过滤；BM25 词法侧忽略 where
               （理由：BM25 索引是模块内自建的纯文本倒排，没有元数据维度，
                且词法匹配本身是「召回放大」角色，过早按类目裁掉会误杀相关块；
                类目预过滤交给向量侧 + RRF 融合即可，取舍见上方模块注释）。

    Returns:
        与 retrieval.search() 一致的列表：[{id, content, score, metadata}, ...]。
        - 列表按 RRF 融合分重排（最终排名）。
        - 每条的 score 字段填「该块在向量召回里的相似度」，
          这样前端 SourceCard 展示的相似度才有语义意义。
        - 额外附带 rrf_score 字段（融合分），供评测脚本打印，前端可忽略。
    """
    # 1) 向量召回：若提供 where 则透传元数据过滤（BM25 侧忽略，见函数注释）
    if where:
        vector_res = search(query_embedding, top_k=bm25_top_n, where=where)
        # 降级：过滤后向量结果太少（<2）说明 where 过窄 / 该类目语料不足，
        # 放弃 where 再检索一次，保住召回（宁滥勿漏，避免多跳补缺检索空手而归）。
        if len(vector_res) < 2:
            vector_res = search(query_embedding, top_k=bm25_top_n)
    else:
        vector_res = search(query_embedding, top_k=bm25_top_n)
    bm25_res = bm25_search(query_text, top_n=bm25_top_n)

    # 2) RRF 融合：id 取并集，按排名累加
    rrf: Dict[str, float] = {}
    for rank, item in enumerate(vector_res, start=1):
        rid = item["id"]
        rrf[rid] = rrf.get(rid, 0.0) + 1.0 / (rrf_k + rank)
    for rank, (bid, _s) in enumerate(bm25_res, start=1):
        rrf[bid] = rrf.get(bid, 0.0) + 1.0 / (rrf_k + rank)

    # 3) 按融合分降序，取前 top_k
    ranked_ids = sorted(rrf.keys(), key=lambda x: rrf[x], reverse=True)[:top_k]

    # 4) 组装返回：content/metadata 优先取自向量召回（已含），
    #    score 填向量相似度；兜底从 BM25 索引存的 doc/metadata 取。
    vector_lookup = {r["id"]: r for r in vector_res}
    results: List[Dict[str, Any]] = []
    for rid in ranked_ids:
        v = vector_lookup.get(rid)
        if v is not None:
            content = v["content"]
            score = v["score"]
            metadata = v["metadata"]
        else:
            content = (_bm25_docs or {}).get(rid, "")
            metadata = (_bm25_metas or {}).get(rid, {})
            score = 0.0  # 未进入向量候选，相似度记为 0
        results.append(
            {
                "id": rid,
                "content": content,
                "score": score,
                "metadata": metadata,
                "rrf_score": rrf[rid],  # 融合分，仅评测用，前端忽略
            }
        )
    return results


def reranked_search(
    query_text: str,
    query_embedding: List[float],
    top_k: int = 5,
    candidate_n: int = 10,
) -> List[Dict[str, Any]]:
    """混合召回 + Cross-encoder 重排序（Phase 2-3）。

    两阶段检索的标准范式：
      1) 召回层：hybrid_search 取融合后的 candidate_n 个候选（给精排留足候选池）
      2) 精排层：rerank(query_text, candidates) 用 cross-encoder 逐对打分、按相关度重排
      3) 取前 top_k 返回，格式同 hybrid_search

    返回的每条保留 id/content/score/metadata/rrf_score，并附加 rerank_score：
      - score 仍是向量相似度（前端 SourceCard 展示用，不改）
      - rrf_score 仍是 RRF 融合分（召回层排名依据）
      - rerank_score 是 cross-encoder 的相关度分数（精排层排名依据）

    Args:
        query_text: 用户原始问句（BM25 + rerank 用）。
        query_embedding: 查询向量（向量召回用）。
        top_k: 最终返回数（默认 5）。
        candidate_n: 召回层取出的候选池大小（默认 10，大于 top_k 以覆盖更多潜在相关块）。
    """
    # 1) 召回层：融合候选池
    candidates = hybrid_search(query_text, query_embedding, top_k=candidate_n)

    # 1.5) GraphRAG 图召回扩候选池（fail-open：不命中/异常 → 候选池不变）
    #      entity-linking 识别 query 里的实体 → 图遍历召回关联 chunk
    #      单跳问题 entity-linking 不命中 → 候选池 = hybrid top10，零退化
    graph_constraints = []
    try:
        from app.rag.graph import get_graph_instance, entity_linking, graph_traverse
        kg = get_graph_instance()
        if kg is not None and kg.node_count > 0:
            linked = entity_linking(query_text, kg)
            if linked:
                traverse_result = graph_traverse(linked, kg, max_hops=2, top_k=5)
                graph_chunk_ids = set(traverse_result["chunk_ids"])
                graph_constraints = traverse_result["constraints"]
                # 从 BM25 索引取 chunk 内容，合并进候选池（去重）
                existing_ids = {c["id"] for c in candidates}
                for cid in graph_chunk_ids:
                    if cid not in existing_ids:
                        doc = (_bm25_docs or {}).get(cid, "")
                        meta = (_bm25_metas or {}).get(cid, {})
                        if doc:
                            candidates.append({
                                "id": cid,
                                "content": doc,
                                "score": 0.0,
                                "metadata": meta,
                                "rrf_score": 0.0,
                            })
    except Exception:
        pass  # fail-open：图召回异常不阻塞主检索

    # 2) 精排层：cross-encoder 二次重排
    from app.rag.rerank import rerank

    reranked = rerank(query_text, candidates, batch_size=8)

    # 3) Phase 3-A: 分数加权融合保底（治理 rerank 偶发误排 top-1）
    #    现象：cross-encoder 只看 query↔chunk 成对语义，会把"字面沾边但答非所问"的块
    #          （如「鞋子退换」把"支付密码"排到 top1）给高分。
    #    做法：分数加权融合 blend = 0.7 * sigmoid(rerank_score) + 0.3 * vector_score
    #          - rerank 是更好的精排信号，给主权重（70%）
    #          - 向量相似度作保底（30%）：相关块通常向量相似度更高，能把 rerank 误排块拉下来
    #          - 归一化：rerank raw logit 过 sigmoid → 0-1；向量分本身已是 0-1
    #    不改 rerank 本身，只加一道保险；低风险、可量化。
    #
    # 3.5) Phase 3-A+: 安全元信息块条件式惩罚（精准拆除"语义磁石"）
    #    实测发现：反诈骗/密码/验证码类"安全提示块"是 embedding 与 cross-encoder 共同的
    #    语义磁石——对很多无关 query（如「鞋子退换」）都虚高（向量分 0.657 > 鞋类 0.626），
    #    单纯调 blend 权重救不了（两个信号都偏向它）。
    #    这类块本质是"通用安全建议"，只在用户真正问安全时才该进 top。
    #    因此：当且仅当【query 非安全相关】且【chunk 是安全元信息块】时，对 blend 施加 0.5 惩罚，
    #    把它压到真正相关块之下；query 本身问安全时（改密码/是不是诈骗）不惩罚，保证命中。
    _SEC_KW = re.compile(r"诈骗|密码|验证码|报警|冻结账户|索要|双重保护|可疑扣款")
    query_is_security = bool(_SEC_KW.search(query_text or ""))

    for c in reranked:
        rs = c.get("rerank_score")
        r_norm = 1.0 / (1.0 + math.exp(-float(rs))) if rs is not None else 0.0
        v_norm = float(c.get("score", 0.0))
        base = 0.7 * r_norm + 0.3 * v_norm
        content = (c.get("content") or "")
        is_security_meta = bool(_SEC_KW.search(content))
        # 仅对非安全 query 压低安全元信息块；安全 query 不惩罚，保证命中
        penalty = 0.5 if (is_security_meta and not query_is_security) else 1.0
        c["blend_score"] = round(penalty * base, 6)
        c["blend_penalized"] = penalty < 1.0  # 调试透明：标记被惩罚的块
    reranked.sort(key=lambda c: c["blend_score"], reverse=True)

    # 4) 取前 top_k 返回（保留原字段 + rerank_score + blend_score）
    #    附加 graph_constraints（仅图召回命中时有值，供 generation 择优脚手架用）
    result = reranked[:top_k]
    for c in result:
        c["graph_constraints"] = graph_constraints if graph_constraints else []

    # 5) Phase 2 A2+: 上下文压缩（fail-open：压缩失败返回原 result）
    #    分层截断 + GraphRAG 豁免 + 语义去重，减少 context token 40%+
    try:
        from app.rag.compress import compress_context
        result = compress_context(result, query_text)
    except Exception:
        pass  # fail-open：压缩异常不阻塞检索

    return result
