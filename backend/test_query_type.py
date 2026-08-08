"""test_query_type — query_type 分类器单元测试。

Source: plan/rag-query-rewrite-adaptive Phase 1 step 2
AC-3: 自适应检索对 4 种 query_type 路由准确率 100%

优先级: short > complex > multi_hop > simple
"""
import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from app.rag.query_type import classify_query_type, QueryType


def test_short_length_threshold():
    """short: 查询长度 <= 12。"""
    assert classify_query_type("包邮吗") == QueryType.SHORT  # 3
    assert classify_query_type("开发票") == QueryType.SHORT  # 3
    assert classify_query_type("退货流程") == QueryType.SHORT  # 4
    # 边界：恰好 12 字符（用 _make_len 确保精确）
    assert classify_query_type(_make_len(12)) == QueryType.SHORT


def _make_len(n: int) -> str:
    """生成恰好 n 字符的字符串。"""
    base = "一二三四五六七八九十"
    s = ""
    while len(s) < n:
        s += base
    return s[:n]


def test_short_boundary_12():
    """边界：恰好 12 字符判 short。"""
    assert classify_query_type(_make_len(12)) == QueryType.SHORT


def test_short_boundary_13_not_short():
    """边界：13 字符不判 short。"""
    result = classify_query_type(_make_len(13))
    assert result != QueryType.SHORT


def test_complex_conjunction_markers():
    """complex: 含'和/与/还有/以及'连接词（长度 >12 才能越过 short 优先级）。"""
    assert classify_query_type("退款流程是什么和到账时间要多久") == QueryType.COMPLEX  # 15, 含"和"
    assert classify_query_type("运费怎么算与多久能到货呢请问") == QueryType.COMPLEX  # 14, 含"与"
    assert classify_query_type("退货流程还有退款流程区别是什么") == QueryType.COMPLEX  # 15, 含"还有"
    assert classify_query_type("运费以及到货时间怎么计算呢") == QueryType.COMPLEX  # 13, 含"以及"


def test_complex_multiple_question_marks():
    """complex: 含 >=2 个问号（长度 >12 才能越过 short 优先级）。"""
    assert classify_query_type("退款流程是什么？到账要多久呢？") == QueryType.COMPLEX  # 15, 2 问号
    assert classify_query_type("怎么退货呢？运费谁出呢？请问") == QueryType.COMPLEX  # 15, 2 问号


def test_complex_comma_separated_subquestions():
    """complex: 逗号分隔的子问题 >=2 个（长度 >12 才能越过 short 优先级）。"""
    assert classify_query_type("退款流程是什么，到账要多久") == QueryType.COMPLEX  # 13, 逗号
    assert classify_query_type("怎么退货，运费谁出，多久到") == QueryType.COMPLEX  # 13, 2 逗号


def test_multi_hop_entity_linking():
    """multi_hop: 命中 GraphRAG entity_linking（长度 >12 且无 complex 标记）。"""
    from unittest.mock import MagicMock, patch

    kg = MagicMock()
    with patch("app.rag.query_type.entity_linking", return_value=["钻石会员", "TechPro"]):
        result = classify_query_type("钻石会员买TechPro耳机质量问题", kg=kg)  # 15 字符, 无 complex 标记
        assert result == QueryType.MULTI_HOP


def test_multi_hop_no_entity_linking():
    """multi_hop: entity_linking 未命中应判 simple。"""
    from unittest.mock import MagicMock, patch

    kg = MagicMock()
    with patch("app.rag.query_type.entity_linking", return_value=[]):
        result = classify_query_type("普通用户退货流程是什么流程", kg=kg)  # 13 字符, 无 complex 标记
        assert result == QueryType.SIMPLE


def test_simple_default():
    """simple: 长度 >12 且无 complex 标记且无 entity_linking。"""
    assert classify_query_type("普通用户退货流程是什么流程") == QueryType.SIMPLE  # 13, 无标记
    assert classify_query_type("七天无理由退货怎么操作呢请问") == QueryType.SIMPLE  # 14, 无标记


def test_simple_no_kg():
    """无 kg 时，长查询无 complex 标记应判 simple。"""
    assert classify_query_type("普通用户退货流程是什么流程") == QueryType.SIMPLE
    assert classify_query_type("七天无理由退货怎么操作呢请问") == QueryType.SIMPLE


def test_priority_short_over_complex():
    """short 优先于 complex（短查询即使含连接词也先判 short）。"""
    result = classify_query_type("你和我的")  # 4 字符含"和"
    assert result == QueryType.SHORT


def test_priority_complex_over_multi_hop():
    """complex 优先于 multi_hop（含连接词的复合问题先拆分）。"""
    from unittest.mock import MagicMock, patch

    kg = MagicMock()
    with patch("app.rag.query_type.entity_linking", return_value=["钻石会员"]):
        result = classify_query_type("钻石会员退款和到账时间流程", kg=kg)  # 13, 含"和"
        assert result == QueryType.COMPLEX


def test_empty_query():
    """空查询应判 simple（兜底）。"""
    assert classify_query_type("") == QueryType.SIMPLE


def test_very_long_query():
    """超长查询无 complex 标记应判 simple。"""
    long_query = "请问一下这个商品的详细规格参数是什么" * 10
    assert classify_query_type(long_query) == QueryType.SIMPLE


# ── Phase 3 强化：multi_hop 需要 >=2 个实体 ──

def test_multi_hop_single_entity_degrades_to_simple():
    """Phase 3 强化：单实体命中降级 simple（图遍历开销不值得）。"""
    from unittest.mock import MagicMock, patch

    kg = MagicMock()
    # 单实体命中
    with patch("app.rag.query_type.entity_linking", return_value=["钻石会员"]):
        result = classify_query_type("钻石会员的退款流程是什么流程呢", kg=kg)  # 15 字符, 无 complex 标记
        assert result == QueryType.SIMPLE


def test_multi_hop_two_entities_still_multi_hop():
    """Phase 3 强化：>=2 实体命中仍判 multi_hop。"""
    from unittest.mock import MagicMock, patch

    kg = MagicMock()
    with patch("app.rag.query_type.entity_linking", return_value=["钻石会员", "TechPro"]):
        result = classify_query_type("钻石会员买TechPro耳机质量问题", kg=kg)  # 15 字符
        assert result == QueryType.MULTI_HOP


def test_multi_hop_three_entities_still_multi_hop():
    """Phase 3 强化：3 个实体命中仍判 multi_hop。"""
    from unittest.mock import MagicMock, patch

    kg = MagicMock()
    with patch("app.rag.query_type.entity_linking",
               return_value=["钻石会员", "TechPro", "金牌会员"]):
        result = classify_query_type("钻石会员TechPro金牌会员对比质量问题", kg=kg)
        assert result == QueryType.MULTI_HOP


if __name__ == "__main__":
    import pytest
    pytest.main([__file__, "-v"])

