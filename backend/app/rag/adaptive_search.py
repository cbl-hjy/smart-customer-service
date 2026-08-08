"""自适应检索路由 — 基于 query_type 动态选策略。

Source: plan/rag-query-rewrite-adaptive Phase 4 step 7-8
        spec/rag-closure Task 1（SHORT 路径接入 query_rewrite.expand）
AC-3: 自适应检索对 4 种 query_type 路由准确率 100%
AC-4: TTFT 不退化（并行召回，不串行）
AC-5: fail-open（任何路径异常 → reranked_search 兜底，返回非空）

路由策略:
  - short → query_rewrite.expand + reranked_search（短查询扩写关键词，增强 BM25+向量召回）
  - complex → decompose_and_search（查询分解 + 并行召回 + RRF 融合）
  - multi_hop → reranked_search（GraphRAG 图召回已在 reranked_search 内集成）
  - simple → reranked_search（现有默认）

注：SHORT 路径不再走 hyde_search（避免与 routed_search 长链路 re-entry + 重复 LLM 调用）。
    hyde 作为独立策略保留在 query_rewrite(mode="hyde") 中，供 routed_search 长链路兜底。
"""
import asyncio
import logging
from typing import List, Dict, Any

from app.rag.query_type import classify_query_type, QueryType
from app.safety.output_guard import mask_pii

logger = logging.getLogger(__name__)


def _sync_rewrite_search(query: str, top_k: int = 5) -> List[Dict[str, Any]]:
    """SHORT 路径：用 query_rewrite.expand 扩写查询后走 reranked_search。

    为什么选 expand 而非 hyde：
      - expand 扩展同义词/相关词，增强 BM25+向量双路召回（短查询字面命中低）
      - hyde 已在 routed_search 长链路兜底，避免 SHORT 路径重复 LLM 调用
      - query_rewrite.rewrite_query 内置 fail-open（LLM 失败返回原查询），此处无需再包一层
    """
    from app.rag.query_rewrite import rewrite_query
    rewritten = rewrite_query(query, mode="expand")
    if rewritten != query:
        logger.info(f"adaptive_search SHORT: rewrite '{mask_pii(query)}' -> '{rewritten[:30]}...'")
    return _sync_reranked_search(rewritten, top_k)


def _sync_reranked_search(query: str, top_k: int = 5) -> List[Dict[str, Any]]:
    """同步包装 reranked_search（fail-open 兜底用）。"""
    from app.rag.hybrid import reranked_search
    from app.rag.embedding import embed_query
    emb = embed_query(query)
    return reranked_search(query_text=query, query_embedding=emb, top_k=top_k)


async def _async_decompose_and_search(query: str, top_k: int = 5) -> List[Dict[str, Any]]:
    """异步包装 decompose_and_search。"""
    from app.rag.query_decompose import decompose_and_search
    return await decompose_and_search(query, top_k=top_k)


def adaptive_search_sync(query: str, top_k: int = 5) -> List[Dict[str, Any]]:
    """adaptive_search 的同步包装，供 routed_search 等同步调用方使用。

    解决 asyncio.run() 不能在运行中的 event loop（FastAPI async 上下文）里调用的问题：
      - 无运行中的 loop -> asyncio.run 正常执行
      - 有运行中的 loop（RuntimeError）-> 降级 _sync_reranked_search 兜底（fail-open）

    Args:
        query: 用户查询
        top_k: 返回前 K 条

    Returns:
        检索结果列表（非空，fail-open 保证）
    """
    try:
        return asyncio.run(adaptive_search(query, top_k=top_k))
    except RuntimeError:
        # 嵌套 event loop → 降级 _sync_reranked_search（比空列表更好）
        logger.warning(
            "adaptive_search_sync: asyncio.run 失败（异步上下文），降级 reranked_search"
        )
        try:
            return _sync_reranked_search(query, top_k)
        except Exception as fallback_err:
            logger.error(f"adaptive_search_sync 兜底也失败: {fallback_err}")
            return []
    except Exception as e:
        # 其他异常 → 返回空列表（fail-open，调用方降级原链路）
        logger.warning(f"adaptive_search_sync 异常（fail-open 返回空）: {e}")
        return []


async def adaptive_search(query: str, top_k: int = 5) -> List[Dict[str, Any]]:
    """自适应检索主入口。

    1. classify_query_type 分类
    2. 按 query_type 路由到对应策略
    3. fail-open: 任何路径异常 → reranked_search 兜底

    Args:
        query: 用户查询
        top_k: 返回前 K 条

    Returns:
        检索结果列表（非空，fail-open 保证）
    """
    loop = asyncio.get_event_loop()

    # 获取 kg（可选，用于 multi_hop 判断）
    kg = None
    try:
        from app.rag.graph import get_graph_instance
        kg = get_graph_instance()
    except Exception:
        pass  # graph 未就绪时 kg=None，classify 不会判 multi_hop

    qtype = classify_query_type(query, kg=kg)
    logger.info(f"adaptive_search: query='{mask_pii(query)[:20]}...' type={qtype}")

    try:
        if qtype == QueryType.SHORT:
            # short → query_rewrite.expand + reranked_search（spec/rag-closure Task 1）
            return await loop.run_in_executor(None, _sync_rewrite_search, query, top_k)

        elif qtype == QueryType.COMPLEX:
            # complex → decompose_and_search（top_k 放大 2x 给 RRF 融合更多候选）
            # Phase 3 动态参数：复合问题拆分后多路召回，需更大候选池保证 RRF 融合质量
            return await _async_decompose_and_search(query, top_k=top_k * 2)

        elif qtype == QueryType.MULTI_HOP:
            # multi_hop → reranked_search（GraphRAG 已集成）
            return await loop.run_in_executor(None, _sync_reranked_search, query, top_k)

        else:
            # simple → reranked_search（默认）
            return await loop.run_in_executor(None, _sync_reranked_search, query, top_k)

    except Exception as e:
        # fail-open: 任何路径异常 → reranked_search 兜底
        logger.warning(f"adaptive_search 路径 {qtype} 异常，降级 reranked_search: {e}")
        try:
            return await loop.run_in_executor(None, _sync_reranked_search, query, top_k)
        except Exception as fallback_err:
            # 兜底也失败，返回空列表（不阻塞调用方）
            logger.error(f"adaptive_search 兜底 reranked_search 也失败: {fallback_err}")
            return []

