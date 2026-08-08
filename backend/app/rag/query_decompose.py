"""查询分解 — LLM 拆子问题 + 并行召回 + RRF 融合。

Source: plan/rag-query-rewrite-adaptive Phase 3 step 5
AC-2: 查询分解对 complex 复合问题 context_recall >= 0.95
AC-5: fail-open（LLM 失败降级原查询，返回非空）

复用 multi_query.rrf_fuse 做 RRF 融合（Architect synthesis，避免代码重复）。
"""
import asyncio
import json
import logging
from typing import List, Dict, Any

from app.rag.multi_query import rrf_fuse  # 复用 RRF 融合

logger = logging.getLogger(__name__)

# 子问题数量上限（plan: <=3）
MAX_SUB_QUERIES = 3

_DECOMPOSE_PROMPT = """你是一个查询分解专家。将以下复合查询拆分为 {max_n} 个以内的独立子问题，每个子问题可独立检索。

复合查询：{query}

请以 JSON 格式返回：{{"sub_queries": ["子问题1", "子问题2", ...]}}

要求：
1. 每个子问题保持独立可检索（不依赖其他子问题的上下文）
2. 子问题数量 <= {max_n}
3. 子问题合起来应覆盖原查询的全部信息需求
4. 返回纯 JSON，不要其他文字"""


def _call_llm(prompt: str) -> Dict[str, Any]:
    """调用 DeepSeek 拆子问题，返回 JSON dict。"""
    from app.rag.generation import get_client
    from app.config import DEEPSEEK_MODEL

    client = get_client()
    response = client.chat.completions.create(
        model=DEEPSEEK_MODEL,
        messages=[
            {"role": "system", "content": "你是一个查询分解专家，只返回JSON。"},
            {"role": "user", "content": prompt},
        ],
        temperature=0.3,
        response_format={"type": "json_object"},
    )
    return json.loads(response.choices[0].message.content)


def _decompose(query: str, max_n: int = MAX_SUB_QUERIES) -> List[str]:
    """将复合查询拆分为子问题列表。

    fail-open: LLM 异常/返回非 JSON 时返回空列表，由调用方降级。
    """
    try:
        prompt = _DECOMPOSE_PROMPT.format(query=query, max_n=max_n)
        result = _call_llm(prompt)
        sub_queries = result.get("sub_queries", [])
        # 过滤空字符串
        sub_queries = [s.strip() for s in sub_queries if s.strip()]
        return sub_queries[:max_n]
    except Exception as e:
        logger.warning(f"查询分解失败（fail-open 返回空列表）: {e}")
        return []


def _sync_hybrid_search(query: str, top_k: int = 10) -> List[Dict[str, Any]]:
    """同步包装 hybrid_search（供测试 mock）。"""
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
    loop = asyncio.get_event_loop()
    tasks = [loop.run_in_executor(None, _sync_hybrid_search, q, top_k) for q in queries]
    raw_results = await asyncio.gather(*tasks, return_exceptions=True)
    results = []
    for r in raw_results:
        if isinstance(r, Exception):
            logger.warning(f"并行召回某路失败（跳过）: {r}")
            continue
        if isinstance(r, list):
            results.append(r)
    return results


async def decompose_and_search(query: str, top_k: int = 5) -> List[Dict[str, Any]]:
    """查询分解主入口。

    1. LLM 拆子问题（<=3 个）
    2. 并行召回
    3. RRF 融合（复用 multi_query.rrf_fuse）
    4. fail-open: LLM 失败/子问题为空 → 降级 reranked_search

    Args:
        query: 用户原始复合查询
        top_k: 返回前 K 条

    Returns:
        融合后的检索结果列表
    """
    sub_queries = _decompose(query, max_n=MAX_SUB_QUERIES)

    # fail-open: 子问题为空降级 reranked_search
    if not sub_queries:
        logger.info("分解为空，降级 reranked_search")
        loop = asyncio.get_event_loop()
        return await loop.run_in_executor(None, _sync_reranked_search, query, top_k)

    # 并行召回
    multi_results = await _parallel_recall(sub_queries, top_k=top_k * 2)

    # fail-open: 所有路都失败降级 reranked_search
    if not multi_results:
        logger.warning("所有子问题召回失败，降级 reranked_search")
        loop = asyncio.get_event_loop()
        return await loop.run_in_executor(None, _sync_reranked_search, query, top_k)

    # RRF 融合（复用 multi_query.rrf_fuse）
    fused = rrf_fuse(multi_results, top_k=top_k)

    # fail-open: 融合结果为空降级 reranked_search
    if not fused:
        logger.warning("RRF 融合结果为空，降级 reranked_search")
        loop = asyncio.get_event_loop()
        return await loop.run_in_executor(None, _sync_reranked_search, query, top_k)

    return fused

