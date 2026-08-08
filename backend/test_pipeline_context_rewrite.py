"""test_pipeline_context_rewrite — pipeline 集成 context_rewrite 测试。

Source: plan/rag-query-rewrite-adaptive Phase 4 step 11
AC-8: 多轮对话 HitRate@5 >= 0.85（pipeline 检索前先做上下文改写）
AC-14: fail-open（context_rewrite 失败/无历史 用原查询检索）

集成点：
  RAGPipeline._retrieve(question, history=None)
  - history 非空 → 先调 rewrite_with_context 消解指代，再用改写后查询检索
  - history 为空 → 直接用原查询检索（零开销）
  - context_rewrite 失败 → fail-open 用原查询检索
"""
import sys
import os
from unittest.mock import patch, MagicMock

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))


def _history(role: str, content: str) -> dict:
    return {"role": role, "content": content}


class TestPipelineContextRewriteIntegration:
    """pipeline._retrieve 集成 context_rewrite。"""

    def test_retrieve_with_history_calls_context_rewrite(self):
        """有历史时，_retrieve 先调 context_rewrite 改写查询。"""
        from app.rag.pipeline import RAGPipeline
        pipeline = RAGPipeline()
        history = [_history("user", "iPhone 15"), _history("assistant", "5999 元")]

        with patch("app.rag.pipeline.rewrite_with_context",
                   return_value="iPhone 15 还包邮吗") as mock_rewrite, \
             patch("app.rag.pipeline.embed_query", return_value=[0.1] * 512), \
             patch("app.rag.pipeline.routed_search",
                   return_value=[{"id": "c1", "content": "x", "score": 0.9, "metadata": {}}]):
            pipeline._retrieve("那个还包邮吗", history=history)
        mock_rewrite.assert_called_once_with("那个还包邮吗", history=history)

    def test_retrieve_with_history_uses_rewritten_query_for_search(self):
        """改写后的查询（非原查询）传给 routed_search。"""
        from app.rag.pipeline import RAGPipeline
        pipeline = RAGPipeline()
        history = [_history("user", "iPhone 15")]

        with patch("app.rag.pipeline.rewrite_with_context",
                   return_value="iPhone 15 还包邮吗"), \
             patch("app.rag.pipeline.embed_query", return_value=[0.1] * 512), \
             patch("app.rag.pipeline.routed_search",
                   return_value=[{"id": "c1"}]) as mock_search:
            pipeline._retrieve("那个还包邮吗", history=history)
            # 验证传给 routed_search 的是改写后的查询
            call_args = mock_search.call_args
            actual_query = call_args[0][0] if call_args[0] else call_args[1].get("query")
            assert actual_query == "iPhone 15 还包邮吗", \
                f"expected rewritten query, got {actual_query}"

    def test_retrieve_no_history_skips_context_rewrite(self):
        """无历史时跳过 context_rewrite（零 LLM 调用）。"""
        from app.rag.pipeline import RAGPipeline
        pipeline = RAGPipeline()

        with patch("app.rag.pipeline.rewrite_with_context",
                   return_value="should_not_be_called") as mock_rewrite, \
             patch("app.rag.pipeline.embed_query", return_value=[0.1] * 512), \
             patch("app.rag.pipeline.routed_search",
                   return_value=[{"id": "c1"}]):
            pipeline._retrieve("退款流程是什么", history=None)
        mock_rewrite.assert_not_called()

    def test_retrieve_empty_history_skips_context_rewrite(self):
        """空历史列表也跳过 context_rewrite。"""
        from app.rag.pipeline import RAGPipeline
        pipeline = RAGPipeline()

        with patch("app.rag.pipeline.rewrite_with_context",
                   return_value="should_not_be_called") as mock_rewrite, \
             patch("app.rag.pipeline.embed_query", return_value=[0.1] * 512), \
             patch("app.rag.pipeline.routed_search",
                   return_value=[{"id": "c1"}]):
            pipeline._retrieve("退款流程是什么", history=[])
        mock_rewrite.assert_not_called()

    def test_retrieve_context_rewrite_failure_fail_open(self):
        """context_rewrite 异常时 fail-open 用原查询检索。"""
        from app.rag.pipeline import RAGPipeline
        pipeline = RAGPipeline()
        history = [_history("user", "iPhone 15")]

        with patch("app.rag.pipeline.rewrite_with_context",
                   side_effect=Exception("rewrite error")), \
             patch("app.rag.pipeline.embed_query", return_value=[0.1] * 512), \
             patch("app.rag.pipeline.routed_search",
                   return_value=[{"id": "c1"}]) as mock_search:
            # 不应抛异常
            result = pipeline._retrieve("那个还包邮吗", history=history)
            # 验证用原查询检索
            call_args = mock_search.call_args
            actual_query = call_args[0][0] if call_args[0] else call_args[1].get("query")
            assert actual_query == "那个还包邮吗"
            assert len(result) >= 1

    def test_retrieve_context_rewrite_returns_original_uses_original(self):
        """context_rewrite 返回原查询（独立查询）时，用原查询检索。"""
        from app.rag.pipeline import RAGPipeline
        pipeline = RAGPipeline()
        history = [_history("user", "iPhone 15")]

        # context_rewrite 判定无需改写，返回原查询
        with patch("app.rag.pipeline.rewrite_with_context",
                   return_value="运费怎么计算"), \
             patch("app.rag.pipeline.embed_query", return_value=[0.1] * 512), \
             patch("app.rag.pipeline.routed_search",
                   return_value=[{"id": "c1"}]) as mock_search:
            pipeline._retrieve("运费怎么计算", history=history)
            call_args = mock_search.call_args
            actual_query = call_args[0][0] if call_args[0] else call_args[1].get("query")
            assert actual_query == "运费怎么计算"


if __name__ == "__main__":
    import pytest
    pytest.main([__file__, "-v"])
