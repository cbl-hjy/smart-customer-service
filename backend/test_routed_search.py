"""test_routed_search — routed_search 异步修复测试。

Source: plan/rag-deepening-kb-expansion Phase 2 step 8
AC-7: 延迟 <= 2s（asyncio 嵌套不导致路由失败）
AC-14: fail-open（asyncio 异常降级 rerank）

问题：routed_search 在异步上下文（FastAPI async def）中用 asyncio.run() 调用
adaptive_search 会报 "asyncio.run() cannot be called from a running event loop"。
修复：添加 adaptive_search_sync 同步包装，routed_search 直接调用同步版本。
"""
import sys
import os
import asyncio
from unittest.mock import patch, MagicMock, AsyncMock

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))


class TestRoutedSearchAsyncFix:
    """routed_search 在异步上下文中不报 asyncio 嵌套错误。"""

    def test_complex_query_uses_adaptive_search_sync(self):
        """complex 查询调用 adaptive_search_sync（非 asyncio.run）。"""
        from app.rag.hyde import routed_search
        mock_result = [{"id": "test", "content": "test", "score": 0.9, "metadata": {}}]
        with patch("app.rag.hyde.adaptive_search_sync", return_value=mock_result) as mock_fn:
            result = routed_search("退款流程是什么和到账时间要多久", top_k=5)
        assert mock_fn.called
        assert len(result) > 0

    def test_async_context_no_asyncio_error(self):
        """在运行中的 event loop 里调用 routed_search 不抛 asyncio 错误。"""
        from app.rag.hyde import routed_search
        mock_result = [{"id": "test", "content": "test", "score": 0.9, "metadata": {}}]

        async def _run_in_loop():
            # 模拟 FastAPI 异步上下文：event loop 正在运行
            return routed_search("退款流程是什么和到账时间要多久", top_k=5)

        with patch("app.rag.hyde.adaptive_search_sync", return_value=mock_result):
            result = asyncio.run(_run_in_loop())
        assert len(result) > 0

    def test_adaptive_search_sync_fail_open_to_rerank(self):
        """adaptive_search_sync 失败时 fail-open 降级 rerank。"""
        from app.rag.hyde import routed_search
        mock_rerank = [{"id": "fallback", "content": "fallback", "score": 0.5, "metadata": {}}]
        with patch("app.rag.hyde.adaptive_search_sync", side_effect=Exception("sync failed")):
            with patch("app.rag.hybrid.reranked_search", return_value=mock_rerank):
                with patch("app.rag.hyde.embed_query", return_value=[0.1] * 512):
                    result = routed_search("退款流程是什么和到账时间要多久", top_k=5)
        assert len(result) > 0


class TestAdaptiveSearchSync:
    """adaptive_search_sync 同步包装函数。"""

    def test_sync_returns_list(self):
        """adaptive_search_sync 返回列表。"""
        from app.rag.adaptive_search import adaptive_search_sync
        mock_result = [{"id": "test", "content": "test", "score": 0.9, "metadata": {}}]
        with patch("app.rag.adaptive_search.adaptive_search", new_callable=AsyncMock) as mock_async:
            mock_async.return_value = mock_result
            result = adaptive_search_sync("测试查询", top_k=5)
        assert isinstance(result, list)

    def test_sync_fail_open_returns_list(self):
        """adaptive_search_sync 异常时 fail-open 返回列表（可能空）。"""
        from app.rag.adaptive_search import adaptive_search_sync
        with patch("app.rag.adaptive_search.adaptive_search", new_callable=AsyncMock) as mock_async:
            mock_async.side_effect = Exception("async failed")
            result = adaptive_search_sync("测试查询", top_k=5)
        assert isinstance(result, list)
