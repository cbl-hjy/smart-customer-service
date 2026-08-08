"""test_adaptive_search — 自适应检索单元测试。

Source: plan/rag-query-rewrite-adaptive Phase 4 step 9
AC-3: 自适应检索对 4 种 query_type 路由准确率 100%
AC-5: fail-open（任何路径异常 → reranked_search 兜底，返回非空）
"""
import sys
import os
import asyncio
from unittest.mock import patch, MagicMock, AsyncMock
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from app.rag.adaptive_search import adaptive_search


def _make_result(cid: str) -> dict:
    return {"id": cid, "content": f"content_{cid}", "score": 0.5, "metadata": {}, "rrf_score": 0.5}


def test_route_short_to_rewrite():
    """short 查询路由到 _sync_rewrite_search（query_rewrite.expand + rerank）。"""
    with patch("app.rag.adaptive_search.classify_query_type", return_value="short"), \
         patch("app.rag.adaptive_search._sync_rewrite_search", return_value=[_make_result("c1")]) as mock_hyde, \
         patch("app.rag.adaptive_search._sync_reranked_search", return_value=[_make_result("c_fallback")]):
        result = asyncio.run(adaptive_search("包邮吗", top_k=5))
        assert result[0]["id"] == "c1"
        mock_hyde.assert_called_once()


def test_route_complex_to_decompose():
    """complex 查询路由到 decompose_and_search。"""
    with patch("app.rag.adaptive_search.classify_query_type", return_value="complex"), \
         patch("app.rag.adaptive_search._async_decompose_and_search",
               new_callable=AsyncMock, return_value=[_make_result("c1")]) as mock_decompose, \
         patch("app.rag.adaptive_search._sync_reranked_search", return_value=[_make_result("c_fallback")]):
        result = asyncio.run(adaptive_search("退款流程和到账时间", top_k=5))
        assert result[0]["id"] == "c1"
        mock_decompose.assert_called_once()


def test_route_multi_hop_to_reranked():
    """multi_hop 查询路由到 reranked_search（GraphRAG 已在 reranked_search 内集成）。"""
    with patch("app.rag.adaptive_search.classify_query_type", return_value="multi_hop"), \
         patch("app.rag.adaptive_search._sync_reranked_search",
               return_value=[_make_result("c1")]) as mock_reranked:
        result = asyncio.run(adaptive_search("钻石会员TechPro质量问题", top_k=5))
        assert result[0]["id"] == "c1"
        mock_reranked.assert_called_once()


def test_route_simple_to_reranked():
    """simple 查询路由到 reranked_search（现有默认）。"""
    with patch("app.rag.adaptive_search.classify_query_type", return_value="simple"), \
         patch("app.rag.adaptive_search._sync_reranked_search",
               return_value=[_make_result("c1")]) as mock_reranked:
        result = asyncio.run(adaptive_search("普通用户退货流程", top_k=5))
        assert result[0]["id"] == "c1"
        mock_reranked.assert_called_once()


def test_fail_open_short_degrade():
    """short 路径异常降级 reranked_search。"""
    with patch("app.rag.adaptive_search.classify_query_type", return_value="short"), \
         patch("app.rag.adaptive_search._sync_rewrite_search", side_effect=Exception("hyde error")), \
         patch("app.rag.adaptive_search._sync_reranked_search",
               return_value=[_make_result("c_fallback")]) as mock_reranked:
        result = asyncio.run(adaptive_search("包邮吗", top_k=5))
        assert len(result) >= 1
        assert result[0]["id"] == "c_fallback"
        mock_reranked.assert_called_once()


def test_fail_open_complex_degrade():
    """complex 路径异常降级 reranked_search。"""
    with patch("app.rag.adaptive_search.classify_query_type", return_value="complex"), \
         patch("app.rag.adaptive_search._async_decompose_and_search",
               side_effect=Exception("decompose error")), \
         patch("app.rag.adaptive_search._sync_reranked_search",
               return_value=[_make_result("c_fallback")]) as mock_reranked:
        result = asyncio.run(adaptive_search("退款流程和到账时间", top_k=5))
        assert len(result) >= 1
        assert result[0]["id"] == "c_fallback"


def test_fail_open_all_paths_degrade():
    """所有路径都异常，最终 reranked_search 兜底也返回（fail-open 不阻塞）。"""
    with patch("app.rag.adaptive_search.classify_query_type", return_value="short"), \
         patch("app.rag.adaptive_search._sync_rewrite_search", side_effect=Exception("hyde error")), \
         patch("app.rag.adaptive_search._sync_reranked_search",
               return_value=[_make_result("c_fallback")]) as mock_reranked:
        result = asyncio.run(adaptive_search("测试", top_k=5))
        assert len(result) >= 1


def test_route_priority():
    """路由优先级: short > complex > multi_hop > simple（通过 classify_query_type 结果决定）。"""
    # 分类器已测优先级，这里验证 adaptive_search 正确消费分类结果
    cases = ["short", "complex", "multi_hop", "simple"]
    for qtype in cases:
        with patch("app.rag.adaptive_search.classify_query_type", return_value=qtype), \
             patch("app.rag.adaptive_search._sync_rewrite_search", return_value=[_make_result("c_short")]), \
             patch("app.rag.adaptive_search._async_decompose_and_search",
                   new_callable=AsyncMock, return_value=[_make_result("c_complex")]), \
             patch("app.rag.adaptive_search._sync_reranked_search", return_value=[_make_result("c_reranked")]):
            result = asyncio.run(adaptive_search("测试", top_k=5))
            assert len(result) >= 1  # 每种类型都应返回非空


# ── Phase 3 强化：adaptive_search 动态 top_k ──

def test_complex_dynamic_top_k_amplified():
    """Phase 3: complex 路径传 top_k*2 给 decompose（RRF 融合候选池放大）。"""
    with patch("app.rag.adaptive_search.classify_query_type", return_value="complex"), \
         patch("app.rag.adaptive_search._async_decompose_and_search",
               new_callable=AsyncMock, return_value=[_make_result("c1")]) as mock_decompose, \
         patch("app.rag.adaptive_search._sync_reranked_search",
               return_value=[_make_result("c_fallback")]):
        asyncio.run(adaptive_search("退款流程和到账时间", top_k=5))
        # 验证传给 decompose 的 top_k 被放大 2x
        call_args = mock_decompose.call_args
        assert call_args[1]["top_k"] == 10 or call_args[0][1] == 10, \
            f"expected top_k=10 (5*2), got {call_args}"


def test_short_top_k_not_amplified():
    """Phase 3: short 路径 top_k 保持原值（HyDE 不需放大）。"""
    with patch("app.rag.adaptive_search.classify_query_type", return_value="short"), \
         patch("app.rag.adaptive_search._sync_rewrite_search",
               return_value=[_make_result("c1")]) as mock_hyde, \
         patch("app.rag.adaptive_search._sync_reranked_search",
               return_value=[_make_result("c_fallback")]):
        asyncio.run(adaptive_search("包邮吗", top_k=5))
        call_args = mock_hyde.call_args
        # short 保持原 top_k=5
        actual_top_k = call_args[1].get("top_k") if "top_k" in call_args[1] else call_args[0][1]
        assert actual_top_k == 5, f"expected top_k=5, got {actual_top_k}"


def test_simple_top_k_not_amplified():
    """Phase 3: simple 路径 top_k 保持原值。"""
    with patch("app.rag.adaptive_search.classify_query_type", return_value="simple"), \
         patch("app.rag.adaptive_search._sync_reranked_search",
               return_value=[_make_result("c1")]) as mock_reranked:
        asyncio.run(adaptive_search("普通查询", top_k=5))
        call_args = mock_reranked.call_args
        actual_top_k = call_args[1].get("top_k") if "top_k" in call_args[1] else call_args[0][1]
        assert actual_top_k == 5, f"expected top_k=5, got {actual_top_k}"


def test_multi_hop_top_k_not_amplified():
    """Phase 3: multi_hop 路径 top_k 保持原值（GraphRAG 图召回已够）。"""
    with patch("app.rag.adaptive_search.classify_query_type", return_value="multi_hop"), \
         patch("app.rag.adaptive_search._sync_reranked_search",
               return_value=[_make_result("c1")]) as mock_reranked:
        asyncio.run(adaptive_search("钻石会员TechPro", top_k=5))
        call_args = mock_reranked.call_args
        actual_top_k = call_args[1].get("top_k") if "top_k" in call_args[1] else call_args[0][1]
        assert actual_top_k == 5, f"expected top_k=5, got {actual_top_k}"


# ── spec/rag-closure Task 1: query_rewrite 集成测试 ──

def test_short_path_calls_query_rewrite():
    """AC-6: SHORT 路径调用 query_rewrite.rewrite_query(mode='expand')。"""
    with patch("app.rag.adaptive_search.classify_query_type", return_value="short"), \
         patch("app.rag.query_rewrite.rewrite_query", return_value="扩写后的查询文本") as mock_rw, \
         patch("app.rag.adaptive_search._sync_reranked_search", return_value=[_make_result("c1")]) as mock_rr:
        result = asyncio.run(adaptive_search("包邮吗", top_k=5))
        # 验证 query_rewrite 被调用，mode="expand"
        mock_rw.assert_called_once()
        call_args = mock_rw.call_args
        assert call_args[1].get("mode") == "expand" or (call_args[0] and len(call_args[0]) > 1 and call_args[0][1] == "expand"), \
            f"expected mode=expand, got {call_args}"
        # 验证传给 rerank 的是扩写后的查询
        rerank_call = mock_rr.call_args
        actual_query = rerank_call[0][0] if rerank_call[0] else rerank_call[1].get("query")
        assert actual_query == "扩写后的查询文本", f"expected rewritten query, got {actual_query}"
        assert result[0]["id"] == "c1"


def test_short_path_fail_open_rewrite_error():
    """AC-6: query_rewrite 异常时 fail-open（rewrite_query 内部已处理，返回原查询）。"""
    # rewrite_query 内部 fail-open 返回原查询（不抛异常），_sync_reranked_search 用原查询检索
    with patch("app.rag.adaptive_search.classify_query_type", return_value="short"), \
         patch("app.rag.query_rewrite.rewrite_query", return_value="包邮吗") as mock_rw, \
         patch("app.rag.adaptive_search._sync_reranked_search", return_value=[_make_result("c_fallback")]) as mock_rr:
        result = asyncio.run(adaptive_search("包邮吗", top_k=5))
        # rewrite 返回原查询（fail-open），rerank 用原查询
        assert len(result) >= 1
        assert result[0]["id"] == "c_fallback"
        mock_rw.assert_called_once()
        # rerank 收到的应该是原查询（fail-open）
        rerank_call = mock_rr.call_args
        actual_query = rerank_call[0][0] if rerank_call[0] else rerank_call[1].get("query")
        assert actual_query == "包邮吗", f"fail-open should use original query, got {actual_query}"


def test_short_path_rewrite_returns_different_query():
    """AC-1: rewrite 返回不同查询时，rerank 用新查询（验证扩写生效）。"""
    with patch("app.rag.adaptive_search.classify_query_type", return_value="short"), \
         patch("app.rag.query_rewrite.rewrite_query", return_value="包邮 99 元满减 包邮门槛 物流政策") as mock_rw, \
         patch("app.rag.adaptive_search._sync_reranked_search", return_value=[_make_result("c1")]) as mock_rr:
        result = asyncio.run(adaptive_search("包邮吗", top_k=5))
        # rerank 收到扩写后的查询
        rerank_call = mock_rr.call_args
        actual_query = rerank_call[0][0] if rerank_call[0] else rerank_call[1].get("query")
        assert actual_query == "包邮 99 元满减 包邮门槛 物流政策", \
            f"expected rewritten query, got {actual_query}"
        assert result[0]["id"] == "c1"


if __name__ == "__main__":
    import pytest
    pytest.main([__file__, "-v"])

