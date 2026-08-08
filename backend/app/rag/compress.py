"""上下文压缩（Phase 2 A2+）— 规则截断 + GraphRAG 豁免 + 分层压缩。

为什么用规则截断而非 LLM 摘要：
  - TTFT 红线 <=12s，LLM 摘要会 +2-3s 延迟
  - rerank 的 blend_score 已是可靠的相关性信号，按分数截断信息损失可控
  - GraphRAG 豁免保证多跳场景的长尾信息不丢

核心策略：
  1. 分层压缩：总 token <= max_tokens 直接返回（零损失）
  2. 超限截断：按 blend_score 降序保留 top 60% + 最低 3 条
  3. GraphRAG 豁免：graph_constraints 非空的 chunk 不被截断
  4. 语义去重：embedding 相似度 > 0.95 的保留 score 更高者（fail-open）
  5. fail-open：任何异常返回原 chunks

Source: plan/rag-eval-compression-rerank-attribution Phase 2 step 3
"""
import logging
from typing import List, Dict, Any

logger = logging.getLogger(__name__)


def _estimate_tokens(text: str) -> int:
    """粗估 token 数：中文 1 字 ~ 1.5 token，用字符数 * 1.5 向上取整。"""
    if not text:
        return 0
    return int(len(text) * 1.5) + 1


def _total_tokens(chunks: List[Dict[str, Any]]) -> int:
    """计算 chunks 的总 token 估算值。"""
    return sum(_estimate_tokens(c.get("content", "")) for c in chunks)


def _is_graph_chunk(chunk: Dict[str, Any]) -> bool:
    """判断是否 GraphRAG 召回的 chunk（豁免截断）。"""
    gcs = chunk.get("graph_constraints", [])
    return bool(gcs)


def _dedup_by_similarity(chunks: List[Dict[str, Any]], threshold: float = 0.95) -> List[Dict[str, Any]]:
    """语义去重：embedding 相似度 > threshold 的保留 score 更高者。

    fail-open：embed_texts 异常时返回原列表不去重。
    """
    if len(chunks) <= 1:
        return chunks
    try:
        from app.rag.embedding import embed_texts
        texts = [c.get("content", "") for c in chunks]
        embs = embed_texts(texts)
        if not embs or len(embs) != len(chunks):
            return chunks

        # 计算余弦相似度，标记待移除的索引
        import math
        to_remove = set()
        for i in range(len(chunks)):
            if i in to_remove:
                continue
            for j in range(i + 1, len(chunks)):
                if j in to_remove:
                    continue
                # 余弦相似度
                a, b = embs[i], embs[j]
                dot = sum(x * y for x, y in zip(a, b))
                na = math.sqrt(sum(x * x for x in a))
                nb = math.sqrt(sum(y * y for y in b))
                if na == 0 or nb == 0:
                    continue
                sim = dot / (na * nb)
                if sim > threshold:
                    # 保留 score 更高者
                    if chunks[i].get("blend_score", 0) >= chunks[j].get("blend_score", 0):
                        to_remove.add(j)
                    else:
                        to_remove.add(i)
                        break
        return [c for idx, c in enumerate(chunks) if idx not in to_remove]
    except Exception as e:
        logger.warning(f"语义去重失败（fail-open 返回原列表）: {e}")
        return chunks


def compress_context(
    chunks: List[Dict[str, Any]],
    query_text: str,
    max_tokens: int = 2048,
) -> List[Dict[str, Any]]:
    """上下文压缩：分层截断 + GraphRAG 豁免 + 语义去重。

    Args:
        chunks: reranked_search 返回的 chunk 列表，每条含
                {id, content, score, blend_score, metadata, graph_constraints, ...}
        query_text: 用户查询（当前未用于压缩逻辑，预留）
                   TODO(rag-team, #phase4): 查询相关性加权压缩时启用
        max_tokens: 最大 token 预算（默认 2048）

    Returns:
        压缩后的 chunk 列表，保留原字段。
        fail-open：异常返回原 chunks。
    """
    if not chunks:
        return []

    try:
        # 1. 语义去重（不依赖 max_tokens，总是执行）
        deduped = _dedup_by_similarity(chunks)

        # 2. 分层压缩：总 token <= max_tokens 直接返回（零损失）
        total = _total_tokens(deduped)
        if total <= max_tokens:
            return deduped

        # 3. 超限截断：分离 GraphRAG 豁免 chunk 和普通 chunk
        graph_chunks = [c for c in deduped if _is_graph_chunk(c)]
        normal_chunks = [c for c in deduped if not _is_graph_chunk(c)]

        # 按 blend_score 降序排普通 chunk
        normal_chunks.sort(key=lambda c: c.get("blend_score", 0), reverse=True)

        # 保留 top 60% + 最低 3 条
        keep_count = max(int(len(normal_chunks) * 0.6), 3)
        if keep_count > len(normal_chunks):
            keep_count = len(normal_chunks)
        kept_normal = normal_chunks[:keep_count]

        # 合并豁免 + 保留的普通 chunk
        result = graph_chunks + kept_normal

        # 如果合并后仍超限，逐步移除最低分的普通 chunk
        while _total_tokens(result) > max_tokens and len(kept_normal) > 3:
            kept_normal = kept_normal[:-1]  # 移除最低分
            result = graph_chunks + kept_normal

        return result
    except Exception as e:
        logger.warning(f"上下文压缩失败（fail-open 返回原 chunks）: {e}")
        return chunks
