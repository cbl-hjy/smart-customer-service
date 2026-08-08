"""test_multi_query — multi-query expansion 单元测试。

Source: plan/rag-query-rewrite-adaptive Phase 2 step 4
AC-1: multi-query expansion 对 short/歧义查询 context_recall >= 0.90
AC-5: fail-open（LLM 失败降级原查询，返回非空）
"""
import sys
import os
import asyncio
from unittest.mock import patch, MagicMock, AsyncMock
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from app.rag.multi_query import multi_query_search, rrf_fuse, _generate_rewrites


def _make_result(cid: str, score: float = 0.5) -> dict:
    """构造单条检索结果。"""
    return {
        "id": cid,
        "content": f"content_{cid}",
        "score": score,
        "metadata": {},
        "rrf_score": score,
    }


def test_rrf_fuse_basic():
    """rrf_fuse 融合多路结果，按 RRF 分排序。"""
    results = [
        [_make_result("c1", 0.9), _make_result("c2", 0.8)],  # 第 1 路
        [_make_result("c1", 0.7), _make_result("c3", 0.6)],  # 第 2 路
    ]
    fused = rrf_fuse(results, top_k=3)
    # c1 在两路都出现，RRF 分应最高
    assert fused[0]["id"] == "c1"
    assert len(fused) <= 3
    ids = [f["id"] for f in fused]
    assert "c1" in ids and "c2" in ids and "c3" in ids


def test_rrf_fuse_empty():
    """rrf_fuse 空输入返回空列表。"""
    assert rrf_fuse([], top_k=5) == []
    assert rrf_fuse([[]], top_k=5) == []


def test_rrf_fuse_dedup():
    """rrf_fuse 去重：同 id 出现在多路只保留一条（RRF 分累加）。"""
    results = [
        [_make_result("c1", 0.9)],
        [_make_result("c1", 0.8)],
    ]
    fused = rrf_fuse(results, top_k=5)
    assert len(fused) == 1
    assert fused[0]["id"] == "c1"


def test_generate_rewrites_success():
    """_generate_rewrites 调 LLM 返回改写列表。"""
    mock_response = MagicMock()
    mock_response.choices = [MagicMock(message=MagicMock(content='{"rewrites": ["改写1", "改写2", "改写3"]}'))]
    with patch("app.rag.multi_query._call_llm", return_value={"rewrites": ["改写1", "改写2", "改写3"]}):
        rewrites = _generate_rewrites("测试查询", n=3)
        assert len(rewrites) == 3
        assert "改写1" in rewrites


def test_generate_rewrites_fail_open():
    """_generate_rewrites LLM 失败返回空列表（fail-open）。"""
    with patch("app.rag.multi_query._call_llm", side_effect=Exception("LLM error")):
        rewrites = _generate_rewrites("测试查询", n=3)
        assert rewrites == []


def test_multi_query_search_success():
    """multi_query_search LLM 改写 + 并行召回 + RRF 融合。"""
    rewrites = ["改写1", "改写2"]
    mock_results = [
        [_make_result("c1", 0.9), _make_result("c2", 0.8)],
        [_make_result("c1", 0.7), _make_result("c3", 0.6)],
    ]
    with patch("app.rag.multi_query._generate_rewrites", return_value=rewrites), \
         patch("app.rag.multi_query._sync_hybrid_search", side_effect=mock_results):
        result = asyncio.run(multi_query_search("测试查询", top_k=3))
        assert len(result) <= 3
        assert result[0]["id"] == "c1"  # c1 在两路都出现，RRF 最高


def test_multi_query_search_fail_open_degrade():
    """multi_query_search LLM 失败降级 reranked_search（返回非空）。"""
    mock_reranked = [_make_result("c1", 0.9), _make_result("c2", 0.8)]
    with patch("app.rag.multi_query._generate_rewrites", return_value=[]), \
         patch("app.rag.multi_query._sync_reranked_search", return_value=mock_reranked):
        result = asyncio.run(multi_query_search("测试查询", top_k=5))
        assert len(result) >= 1  # AC-5: 返回非空
        assert result[0]["id"] == "c1"


def test_multi_query_search_empty_rewrites_degrade():
    """multi_query_search 改写为空降级 reranked_search。"""
    mock_reranked = [_make_result("c1", 0.9)]
    with patch("app.rag.multi_query._generate_rewrites", return_value=[]), \
         patch("app.rag.multi_query._sync_reranked_search", return_value=mock_reranked):
        result = asyncio.run(multi_query_search("测试查询", top_k=5))
        assert len(result) >= 1


def test_multi_query_search_partial_failure():
    """multi_query_search 部分改写召回失败，剩余结果仍返回（return_exceptions）。"""
    rewrites = ["改写1", "改写2"]
    # 第 1 路正常，第 2 路抛异常
    mock_results_iter = iter([
        [_make_result("c1", 0.9)],
        Exception("recall error"),
    ])

    def _side_effect(q, top_k=10):
        val = next(mock_results_iter)
        if isinstance(val, Exception):
            raise val
        return val

    with patch("app.rag.multi_query._generate_rewrites", return_value=rewrites), \
         patch("app.rag.multi_query._sync_hybrid_search", side_effect=_side_effect):
        result = asyncio.run(multi_query_search("测试查询", top_k=5))
        # 部分失败不阻塞，至少返回第 1 路的结果
        assert len(result) >= 1
        assert result[0]["id"] == "c1"


if __name__ == "__main__":
    import pytest
    pytest.main([__file__, "-v"])

