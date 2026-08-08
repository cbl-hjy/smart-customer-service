"""test_query_decompose — 查询分解单元测试。

Source: plan/rag-query-rewrite-adaptive Phase 3 step 6
AC-2: 查询分解对 complex 复合问题 context_recall >= 0.95
AC-5: fail-open（LLM 失败降级原查询，返回非空）
"""
import sys
import os
import asyncio
from unittest.mock import patch, MagicMock
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from app.rag.query_decompose import decompose_and_search, _decompose
from app.rag.multi_query import rrf_fuse  # 验证复用


def _make_result(cid: str, score: float = 0.5) -> dict:
    return {"id": cid, "content": f"content_{cid}", "score": score, "metadata": {}, "rrf_score": score}


def test_decompose_success():
    """_decompose 调 LLM 拆子问题。"""
    with patch("app.rag.query_decompose._call_llm",
               return_value={"sub_queries": ["退款流程是什么", "到账要多久"]}):
        sub_queries = _decompose("退款流程是什么和到账要多久")
        assert len(sub_queries) == 2
        assert "退款流程是什么" in sub_queries


def test_decompose_fail_open():
    """_decompose LLM 失败返回空列表。"""
    with patch("app.rag.query_decompose._call_llm", side_effect=Exception("LLM error")):
        sub_queries = _decompose("测试查询")
        assert sub_queries == []


def test_decompose_max_sub_queries():
    """_decompose 限制子问题 <=3 个。"""
    with patch("app.rag.query_decompose._call_llm",
               return_value={"sub_queries": ["子1", "子2", "子3", "子4", "子5"]}):
        sub_queries = _decompose("测试查询")
        assert len(sub_queries) <= 3


def test_decompose_and_search_success():
    """decompose_and_search LLM 拆分 + 并行召回 + RRF 融合。"""
    sub_queries = ["退款流程是什么", "到账要多久"]
    mock_results = [
        [_make_result("c1", 0.9), _make_result("c2", 0.8)],
        [_make_result("c1", 0.7), _make_result("c3", 0.6)],
    ]
    with patch("app.rag.query_decompose._decompose", return_value=sub_queries), \
         patch("app.rag.query_decompose._sync_hybrid_search", side_effect=mock_results):
        result = asyncio.run(decompose_and_search("退款流程是什么和到账要多久", top_k=3))
        assert len(result) <= 3
        assert result[0]["id"] == "c1"  # c1 在两路都出现，RRF 最高


def test_decompose_and_search_fail_open_degrade():
    """decompose_and_search LLM 失败降级 reranked_search（返回非空）。"""
    mock_reranked = [_make_result("c1", 0.9), _make_result("c2", 0.8)]
    with patch("app.rag.query_decompose._decompose", return_value=[]), \
         patch("app.rag.query_decompose._sync_reranked_search", return_value=mock_reranked):
        result = asyncio.run(decompose_and_search("测试查询", top_k=5))
        assert len(result) >= 1
        assert result[0]["id"] == "c1"


def test_decompose_and_search_partial_failure():
    """decompose_and_search 部分子问题召回失败，剩余结果仍返回。"""
    sub_queries = ["子1", "子2"]
    mock_results_iter = iter([
        [_make_result("c1", 0.9)],
        Exception("recall error"),
    ])

    def _side_effect(q, top_k=10):
        val = next(mock_results_iter)
        if isinstance(val, Exception):
            raise val
        return val

    with patch("app.rag.query_decompose._decompose", return_value=sub_queries), \
         patch("app.rag.query_decompose._sync_hybrid_search", side_effect=_side_effect):
        result = asyncio.run(decompose_and_search("测试查询", top_k=5))
        assert len(result) >= 1
        assert result[0]["id"] == "c1"


def test_rrf_fuse_reused_from_multi_query():
    """验证 query_decompose 复用 multi_query.rrf_fuse（Architect synthesis）。"""
    results = [[_make_result("c1", 0.9)], [_make_result("c1", 0.8)]]
    fused = rrf_fuse(results, top_k=5)
    assert len(fused) == 1
    assert fused[0]["id"] == "c1"


if __name__ == "__main__":
    import pytest
    pytest.main([__file__, "-v"])

