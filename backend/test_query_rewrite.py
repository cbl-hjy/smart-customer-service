"""test_query_rewrite — 查询改写模块单元测试。

Source: plan/rag-deepening-kb-expansion Phase 2 step 6
AC-5: 短查询 HitRate@5 >= 0.85（expand/hyde 模式提升短查询召回）
AC-6: faithfulness >= 0.90（改写不引入幻觉）
AC-14: fail-open（LLM 失败降级原查询，返回非空）

rewrite_query 接口设计：
  - mode="expand": 短查询扩写为更丰富的检索文本（返回 str）
  - mode="decompose": 复合查询拆子问题（返回 list[str]）
  - mode="hyde": 生成假设文档（返回 str）
  - history: Optional[List[Dict]] 预留参数（Phase 4 context_rewrite 复用）
  - fail-open: LLM 失败时返回原查询（expand/hyde）或 [原查询]（decompose）
"""
import sys
import os
from unittest.mock import patch, MagicMock
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import pytest


# ── expand 模式 ──────────────────────────────────────────────────────────

class TestRewriteQueryExpand:
    """expand 模式：短查询扩写为更丰富的检索文本。"""

    def test_expand_returns_string(self):
        """expand 模式返回非空字符串。"""
        from app.rag.query_rewrite import rewrite_query
        with patch("app.rag.query_rewrite._call_llm",
                   return_value="订单金额满99元包邮，不满99元收取运费10元，偏远地区25元"):
            result = rewrite_query("包邮吗", mode="expand")
        assert isinstance(result, str)
        assert len(result) > 0
        assert "包邮" in result or "运费" in result

    def test_expand_fail_open_returns_original(self):
        """expand 模式 LLM 失败时 fail-open 返回原查询。"""
        from app.rag.query_rewrite import rewrite_query
        with patch("app.rag.query_rewrite._call_llm", side_effect=Exception("LLM unavailable")):
            result = rewrite_query("包邮吗", mode="expand")
        assert result == "包邮吗"

    def test_expand_empty_llm_response_fail_open(self):
        """expand 模式 LLM 返回空字符串时 fail-open 返回原查询。"""
        from app.rag.query_rewrite import rewrite_query
        with patch("app.rag.query_rewrite._call_llm", return_value=""):
            result = rewrite_query("包邮吗", mode="expand")
        assert result == "包邮吗"


# ── decompose 模式 ───────────────────────────────────────────────────────

class TestRewriteQueryDecompose:
    """decompose 模式：复合查询分解为子查询列表。"""

    def test_decompose_returns_list(self):
        """decompose 模式返回子查询列表（>=2 个）。"""
        from app.rag.query_rewrite import rewrite_query
        with patch("app.rag.query_rewrite._call_llm",
                   return_value={"sub_queries": ["退款流程是什么", "到账时间多久"]}):
            result = rewrite_query("退款流程和到账时间", mode="decompose")
        assert isinstance(result, list)
        assert len(result) >= 2

    def test_decompose_fail_open_returns_original(self):
        """decompose 模式 LLM 失败时 fail-open 返回 [原查询]。"""
        from app.rag.query_rewrite import rewrite_query
        with patch("app.rag.query_rewrite._call_llm", side_effect=Exception("LLM unavailable")):
            result = rewrite_query("退款流程和到账时间", mode="decompose")
        assert isinstance(result, list)
        assert result == ["退款流程和到账时间"]

    def test_decompose_max_sub_queries(self):
        """decompose 模式限制子问题 <=3 个。"""
        from app.rag.query_rewrite import rewrite_query
        with patch("app.rag.query_rewrite._call_llm",
                   return_value={"sub_queries": ["子1", "子2", "子3", "子4", "子5"]}):
            result = rewrite_query("测试查询", mode="decompose")
        assert len(result) <= 3


# ── hyde 模式 ────────────────────────────────────────────────────────────

class TestRewriteQueryHyde:
    """hyde 模式：生成假设文档用于向量检索。"""

    def test_hyde_returns_string(self):
        """hyde 模式返回非空字符串（假设文档）。"""
        from app.rag.query_rewrite import rewrite_query
        with patch("app.rag.query_rewrite._call_llm",
                   return_value="订单金额满99元包邮，偏远地区运费25元，大件按详情页标注"):
            result = rewrite_query("包邮吗", mode="hyde")
        assert isinstance(result, str)
        assert len(result) > 0

    def test_hyde_fail_open_returns_original(self):
        """hyde 模式 LLM 失败时 fail-open 返回原查询。"""
        from app.rag.query_rewrite import rewrite_query
        with patch("app.rag.query_rewrite._call_llm", side_effect=Exception("LLM unavailable")):
            result = rewrite_query("包邮吗", mode="hyde")
        assert result == "包邮吗"


# ── history 参数（Phase 4 预留）──────────────────────────────────────────

class TestRewriteQueryHistory:
    """history 参数预留（Phase 4 context_rewrite 复用接口）。"""

    def test_history_param_accepted_expand(self):
        """expand 模式接受 history 参数不报错。"""
        from app.rag.query_rewrite import rewrite_query
        history = [
            {"role": "user", "content": "退款多久到账"},
            {"role": "assistant", "content": "1-3个工作日"},
        ]
        with patch("app.rag.query_rewrite._call_llm", return_value="退款到账时间"):
            result = rewrite_query("它还没到账", mode="expand", history=history)
        assert isinstance(result, str)

    def test_history_none_default(self):
        """history 默认 None 不报错。"""
        from app.rag.query_rewrite import rewrite_query
        with patch("app.rag.query_rewrite._call_llm", return_value="测试扩写"):
            result = rewrite_query("测试", mode="expand")
        assert isinstance(result, str)


# ── 无效模式 ─────────────────────────────────────────────────────────────

class TestRewriteQueryInvalidMode:
    """无效模式处理。"""

    def test_invalid_mode_raises_value_error(self):
        """无效模式抛 ValueError。"""
        from app.rag.query_rewrite import rewrite_query
        with pytest.raises(ValueError, match="mode"):
            rewrite_query("测试", mode="invalid_mode")
