"""路由函数测试。

Source: plan/cost-observability Phase 1 step 3
AC-3: route_model("退款我的订单SF12345678901") -> (large, "tool_keyword")
AC-4: route_model("你好") -> (small, "default_small")
AC-5: route_model("a"*101) -> (large, "long_query")
AC-9: 路由异常 fail-open 走大模型
"""
import pytest
from unittest.mock import patch

from app.cost.router import route_model


class TestRouteModelToolKeyword:
    """AC-3: 命中工具关键词 -> 大模型 + tool_keyword 信号。"""

    def test_refund_keyword(self):
        model, signal = route_model("我要退款")
        assert model == "deepseek-reasoner"
        assert signal == "tool_keyword"

    def test_cancel_keyword(self):
        model, signal = route_model("取消订单")
        assert model == "deepseek-reasoner"
        assert signal == "tool_keyword"

    def test_logistics_keyword(self):
        model, signal = route_model("查物流")
        assert model == "deepseek-reasoner"
        assert signal == "tool_keyword"

    def test_order_keyword(self):
        model, signal = route_model("订单SF12345678901")
        assert model == "deepseek-reasoner"
        assert signal == "tool_keyword"

    def test_multiple_keywords(self):
        model, signal = route_model("退款订单物流")
        assert model == "deepseek-reasoner"
        assert signal == "tool_keyword"


class TestRouteModelDefaultSmall:
    """AC-4: 普通短查询 -> 小模型 + default_small 信号。"""

    def test_short_greeting(self):
        model, signal = route_model("你好")
        assert model == "deepseek-chat"
        assert signal == "default_small"

    def test_short_question(self):
        model, signal = route_model("在吗")
        assert model == "deepseek-chat"
        assert signal == "default_small"

    def test_medium_query_no_keyword(self):
        model, signal = route_model("请问你们的营业时间是什么时候")
        assert model == "deepseek-chat"
        assert signal == "default_small"


class TestRouteModelLongQuery:
    """AC-5: 长查询（>100 字）-> 大模型 + long_query 信号。"""

    def test_long_query(self):
        model, signal = route_model("a" * 101)
        assert model == "deepseek-reasoner"
        assert signal == "long_query"

    def test_exactly_100_chars(self):
        model, signal = route_model("a" * 100)
        assert model == "deepseek-chat"
        assert signal == "default_small"

    def test_long_query_with_keyword(self):
        # 关键词优先于长度判据
        model, signal = route_model("退款" + "a" * 100)
        assert model == "deepseek-reasoner"
        assert signal == "tool_keyword"


class TestRouteModelFailOpen:
    """AC-9: 异常时 fail-open 走大模型。"""

    def test_none_input(self):
        model, signal = route_model(None)
        assert model == "deepseek-reasoner"
        assert signal == "fail_open"

    def test_non_string_input(self):
        model, signal = route_model(12345)
        assert model == "deepseek-reasoner"
        assert signal == "fail_open"

    def test_empty_string(self):
        model, signal = route_model("")
        assert model == "deepseek-reasoner"
        assert signal == "fail_open"
