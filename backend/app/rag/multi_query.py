"""multi-query expansion — LLM 生成多个改写查询，并行召回 + RRF 融合。

Source: plan/rag-query-rewrite-adaptive Phase 2 step 3
AC-1: multi-query expansion 对 short/歧义查询 context_recall >= 0.90
AC-4: TTFT 不退化（并行召回，不串行）
AC-5: fail-open（LLM 失败降级原查询）

rrf_fuse 作为模块级函数供 query_decompose.py import 复用（Architect synthesis）。
"""
import asyncio
import json
import logging
from typing import List, Dict, Any

logger = logging.getLogger(__name__)

# RRF 平滑常数（复用 hybrid.py 的 k=60）
RRF_K = 60

# 改写查询数量
DEFAULT_N_REWRITES = 5

_REWRITE_PROMPT = """你是一个查询改写专家。将以下用户查询改写为 {n} 个语义等价但表述不同的查询，用于多路召回提升检索覆盖。

原始查询：{query}

请以 JSON 格式返回：{{"rewrites": ["改写1", "改写2", ...]}}

要求：
1. 改写保持原意，不引入新实体
2. 改写表述多样化（同义词替换、句式变换、口语/书面切换）
3. 返回纯 JSON，不要其他文字"""


def _call_llm(prompt: str) -> Dict[str, Any]:
    """调用 DeepSeek 生成改写查询，返回 JSON dict。

    被设计为可独立 mock（测试 patch app.rag.multi_query._call_llm）。
    """
    from app.rag.generation import get_client
    from app.config import DEEPSEEK_MODEL

    client = get_client()
    response = client.chat.completions.create(
        model=DEEPSEEK_MODEL,
        messages=[
            {"role": "system", "content": "你是一个查询改写专家，只返回JSON。"},
            {"role": "user", "content": prompt},
        ],
        temperature=0.5,
        response_format={"type": "json_object"},
    )
    return json.loads(response.choices[0].message.content)


def _generate_rewrites(query: str, n: int = DEFAULT_N_REWRITES) -> List[str]:
    """生成 n 个改写查询。

    fail-open: LLM 异常/返回非 JSON 时返回空列表，由调用方降级。
    """
    try:
        prompt = _REWRITE_PROMPT.format(query=query, n=n)
        result = _call_llm(prompt)
        rewrites = result.get("rewrites", [])
        # 过滤空字符串和与原查询完全相同的
        rewrites = [r.strip() for r in rewrites if r.strip() and r.strip() != query]
        return rewrites[:n]
    except Exception as e:
        logger.warning(f"改写生成失败（fail-open 返回空列表）: {e}")
        return []


def rrf_fuse(multi_results: List[List[Dict[str, Any]]], top_k: int = 5,
             rrf_k: int = RRF_K) -> List[Dict[str, Any]]:
    """RRF 融合多路召回结果。

    Args:
        multi_results: 多路召回结果列表，每路是 List[Dict]
        top_k: 返回前 K 条
        rrf_k: RRF 平滑常数

    Returns:
        融合后的结果列表，按 RRF 分降序，取前 top_k
    """
    if not multi_results:
        return []

    # 按 id 累加 RRF 分
    rrf_scores: Dict[str, float] = {}
    # 保留每个 id 的第一条结果（用于返回 content/metadata）
    first_seen: Dict[str, Dict[str, Any]] = {}

    for result_list in multi_results:
        for rank, item in enumerate(result_list, start=1):
            cid = item.get("id", "")
            if not cid:
                continue
            rrf_scores[cid] = rrf_scores.get(cid, 0.0) + 1.0 / (rrf_k + rank)
            if cid not in first_seen:
                first_seen[cid] = item

    # 按 RRF 分降序取 top_k
    ranked_ids = sorted(rrf_scores.keys(), key=lambda x: rrf_scores[x], reverse=True)[:top_k]
    result = []
    for cid in ranked_ids:
        item = dict(first_seen[cid])
        item["rrf_score"] = rrf_scores[cid]
        result.append(item)
    return result


def _sync_hybrid_search(query: str, top_k: int = 10) -> List[Dict[str, Any]]:
    """同步包装 hybrid_search（供测试 mock）。

    实际生产调用 hybrid.py 的 hybrid_search，内部 embed_query。
    """
    from app.rag.hybrid import hybrid_search
    from app.rag.embedding import embed_query
    emb = embed_query(query)
    return hybrid_search(query_text=query, query_embedding=emb, top_k=top_k)


def _sync_reranked_search(query: str, top_k: int = 5) -> List[Dict[str, Any]]:
    """同步包装 reranked_search（供测试 mock，fail-open 降级用）。"""
    from app.rag.hybrid import reranked_search
    from app.rag.embedding import embed_query
    emb = embed_query(query)
    return reranked_search(query_text=query, query_embedding=emb, top_k=top_k)


async def _parallel_recall(queries: List[str], top_k: int = 10) -> List[List[Dict[str, Any]]]:
    """并行召回多路结果，部分失败不阻塞（return_exceptions）。"""
    if not queries:
        return []
    # 用 asyncio.gather + return_exceptions 实现并行 + fail-open
    loop = asyncio.get_event_loop()
    tasks = [loop.run_in_executor(None, _sync_hybrid_search, q, top_k) for q in queries]
    raw_results = await asyncio.gather(*tasks, return_exceptions=True)
    # 过滤异常，只保留有效结果列表
    results = []
    for r in raw_results:
        if isinstance(r, Exception):
            logger.warning(f"并行召回某路失败（跳过）: {r}")
            continue
        if isinstance(r, list):
            results.append(r)
    return results


async def multi_query_search(query: str, top_k: int = 5) -> List[Dict[str, Any]]:
    """multi-query expansion 主入口。

    1. LLM 生成 n 个改写查询
    2. 并行召回（asyncio.gather，部分失败不阻塞）
    3. RRF 融合
    4. fail-open: LLM 失败/改写为空 → 降级 reranked_search

    Args:
        query: 用户原始查询
        top_k: 返回前 K 条

    Returns:
        融合后的检索结果列表
    """
    rewrites = _generate_rewrites(query, n=DEFAULT_N_REWRITES)

    # fail-open: 改写为空降级 reranked_search
    if not rewrites:
        logger.info("改写为空，降级 reranked_search")
        loop = asyncio.get_event_loop()
        return await loop.run_in_executor(None, _sync_reranked_search, query, top_k)

    # 并行召回
    multi_results = await _parallel_recall(rewrites, top_k=top_k * 2)  # 召回放大 2 倍给 RRF 融合

    # fail-open: 所有路都失败降级 reranked_search
    if not multi_results:
        logger.warning("所有改写召回失败，降级 reranked_search")
        loop = asyncio.get_event_loop()
        return await loop.run_in_executor(None, _sync_reranked_search, query, top_k)

    # RRF 融合
    fused = rrf_fuse(multi_results, top_k=top_k)

    # fail-open: 融合结果为空降级 reranked_search
    if not fused:
        logger.warning("RRF 融合结果为空，降级 reranked_search")
        loop = asyncio.get_event_loop()
        return await loop.run_in_executor(None, _sync_reranked_search, query, top_k)

    return fused

