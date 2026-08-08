"""test_context_rewrite — 多轮对话上下文改写测试。

Source: plan/rag-query-rewrite-adaptive Phase 4 step 10
AC-8: 多轮对话 HitRate@5 >= 0.85（指代消解后检索命中）
AC-14: fail-open（LLM 失败/无历史 返回原查询）

核心功能：
  - 指代消解：「那个还包邮吗」+历史提到 iPhone → 「iPhone 15 还包邮吗」
  - 上下文补全：「怎么办」+历史提到退款 → 「退款怎么办」
  - 无历史/空历史 → 返回原查询（无需改写）
  - LLM 失败 → fail-open 返回原查询
"""
import sys
import os
from unittest.mock import patch, MagicMock

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))


def _history(role: str, content: str) -> dict:
    return {"role": role, "content": content}


class TestContextRewrite:
    """context_rewrite 主功能测试。"""

    def test_no_history_returns_original(self):
        """无历史时返回原查询（fail-open，无需改写）。"""
        from app.rag.context_rewrite import rewrite_with_context
        result = rewrite_with_context("退款流程是什么", history=None)
        assert result == "退款流程是什么"

    def test_empty_history_returns_original(self):
        """空历史列表返回原查询。"""
        from app.rag.context_rewrite import rewrite_with_context
        result = rewrite_with_context("退款流程是什么", history=[])
        assert result == "退款流程是什么"

    def test_coreference_resolution(self):
        """指代消解：'那个' + 历史提到 iPhone → 完整查询。"""
        from app.rag.context_rewrite import rewrite_with_context
        history = [
            _history("user", "iPhone 15 多少钱"),
            _history("assistant", "iPhone 15 售价 5999 元"),
        ]
        with patch("app.rag.context_rewrite._call_llm",
                   return_value="iPhone 15 还包邮吗"):
            result = rewrite_with_context("那个还包邮吗", history=history)
        assert "iPhone" in result
        assert "包邮" in result

    def test_context_completion(self):
        """上下文补全：'怎么办' + 历史提到退款 → '退款怎么办'。"""
        from app.rag.context_rewrite import rewrite_with_context
        history = [
            _history("user", "我想退款"),
            _history("assistant", "好的，请问您的订单号是多少"),
        ]
        with patch("app.rag.context_rewrite._call_llm",
                   return_value="退款怎么办"):
            result = rewrite_with_context("怎么办", history=history)
        assert "退款" in result

    def test_fail_open_llm_exception(self):
        """LLM 异常时 fail-open 返回原查询。"""
        from app.rag.context_rewrite import rewrite_with_context
        history = [_history("user", "iPhone 15"), _history("assistant", "5999 元")]
        with patch("app.rag.context_rewrite._call_llm", side_effect=Exception("LLM error")):
            result = rewrite_with_context("那个还包邮吗", history=history)
        assert result == "那个还包邮吗"

    def test_fail_open_empty_llm_response(self):
        """LLM 返回空字符串时 fail-open 返回原查询。"""
        from app.rag.context_rewrite import rewrite_with_context
        history = [_history("user", "iPhone 15")]
        with patch("app.rag.context_rewrite._call_llm", return_value=""):
            result = rewrite_with_context("那个还包邮吗", history=history)
        assert result == "那个还包邮吗"

    def test_fail_open_non_string_response(self):
        """LLM 返回非字符串时 fail-open 返回原查询。"""
        from app.rag.context_rewrite import rewrite_with_context
        history = [_history("user", "iPhone 15")]
        with patch("app.rag.context_rewrite._call_llm", return_value=None):
            result = rewrite_with_context("那个还包邮吗", history=history)
        assert result == "那个还包邮吗"

    def test_history_truncated_to_recent_3(self):
        """历史只取最近 3 轮（防止 prompt 过长）。"""
        from app.rag.context_rewrite import rewrite_with_context, _format_history
        history = []
        for i in range(10):
            history.append(_history("user", f"旧问题{i}"))
            history.append(_history("assistant", f"旧答案{i}"))
        formatted = _format_history(history)
        # 只应包含最近 3 轮（6 条消息）
        assert "旧问题0" not in formatted
        assert "旧问题9" in formatted

    def test_short_history_not_truncated(self):
        """短历史（<=3 轮）不截断。"""
        from app.rag.context_rewrite import _format_history
        history = [_history("user", "iPhone"), _history("assistant", "5999")]
        formatted = _format_history(history)
        assert "iPhone" in formatted
        assert "5999" in formatted

    def test_explicit_no_rewrite_for_independent_query(self):
        """独立查询（无指代）即使有历史也保持原意。"""
        from app.rag.context_rewrite import rewrite_with_context
        history = [_history("user", "iPhone 15"), _history("assistant", "5999 元")]
        # LLM 判定无需改写，返回原查询
        with patch("app.rag.context_rewrite._call_llm",
                   return_value="运费怎么计算"):
            result = rewrite_with_context("运费怎么计算", history=history)
        assert result == "运费怎么计算"


if __name__ == "__main__":
    import pytest
    pytest.main([__file__, "-v"])
