"""输出侧 PII 脱敏测试。

覆盖 AC-7/8/9:
- AC-7: 订单号 SF\\d{11} + 退款单 RF\\d{11} 打码
- AC-8: 手机号 1[3-9]\\d{9} 打码
- AC-9: 异常 fail-open 返回原文
"""
from unittest.mock import patch

import pytest

from app.safety.output_guard import mask_pii


class TestMaskPiiOrderRefund:
    """AC-7: 订单号 + 退款单 + 工单打码。"""

    def test_order_number_masked(self):
        assert mask_pii("您的订单SF20250801001已下单") == "您的订单SF***已下单"

    def test_refund_number_masked(self):
        assert mask_pii("退款单RF20250801005已创建") == "退款单RF***已创建"

    def test_order_and_refund_in_same_text(self):
        text = "订单SF20250801001退款单RF20250801005"
        assert mask_pii(text) == "订单SF***退款单RF***"

    def test_ticket_number_masked(self):
        assert mask_pii("工单HD123456已创建") == "工单HD***已创建"


class TestMaskPiiPhone:
    """AC-8: 手机号打码（保留前3后4）。"""

    def test_phone_masked(self):
        assert mask_pii("联系手机13812345678") == "联系手机138****5678"

    def test_phone_150_prefix(self):
        assert mask_pii("手机15012345678") == "手机150****5678"

    def test_phone_189_prefix(self):
        assert mask_pii("电话18987654321") == "电话189****4321"

    def test_phone_not_match_non_mobile_prefix(self):
        result = mask_pii("编号10000000000")
        assert "10000000000" in result


class TestMaskPiiTrackingNumber:
    """运单号 SF\\d{10} 必须与订单号 SF\\d{11} 区分（先匹配长的）。"""

    def test_tracking_number_masked(self):
        assert mask_pii("运单SF1234567890已发货") == "运单SF***已发货"

    def test_order_takes_priority_over_tracking(self):
        text = "订单SF20250801001"
        result = mask_pii(text)
        assert result == "订单SF***"
        assert "1" not in result.split("SF***")[1]


class TestMaskPiiFailOpen:
    """AC-9: 异常时 fail-open 返回原文。"""

    def test_re_sub_exception_returns_original(self):
        original = "订单SF20250801001"
        with patch("app.safety.output_guard.re.sub", side_effect=Exception("mock error")):
            result = mask_pii(original)
            assert result == original

    def test_empty_string(self):
        assert mask_pii("") == ""

    def test_no_pii(self):
        text = "这是一段正常的话，没有任何 PII"
        assert mask_pii(text) == text

    def test_multiple_pii_in_long_text(self):
        text = (
            "客户手机13812345678咨询订单SF20250801001的退款，"
            "退款单RF20250801005已创建，运单SF1234567890已退货，工单HD654321跟进中。"
        )
        result = mask_pii(text)
        assert "13812345678" not in result
        assert "SF20250801001" not in result
        assert "RF20250801005" not in result
        assert "SF1234567890" not in result
        assert "HD654321" not in result
        assert "138****5678" in result
        assert "SF***" in result
        assert "RF***" in result
        assert "HD***" in result
