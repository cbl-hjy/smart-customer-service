"""工具入参校验测试。

覆盖 AC-6:
- order_id="invalid" 传入校验返回 (False, 错误提示)
- 合法 order_id 返回 (True, "")

校验规则（与 PII_PATTERNS 一致）:
- 订单号: SF + 11位数字
- 退款单号: RF + 11位数字
- 运单号: SF + 10位数字
"""
import pytest

from app.safety.tool_param_validator import validate_order_id


class TestValidateOrderId:
    """AC-6: 订单号校验（SF + 11位数字）。"""

    def test_valid_order_id(self):
        assert validate_order_id("SF20250801001") == (True, "")

    def test_invalid_no_prefix(self):
        ok, msg = validate_order_id("invalid")
        assert ok is False
        assert "订单号" in msg

    def test_invalid_wrong_length(self):
        ok, msg = validate_order_id("SF123")
        assert ok is False
        assert "订单号" in msg

    def test_invalid_rf_prefix(self):
        """RF 是退款单号，不是订单号。"""
        ok, msg = validate_order_id("RF20250801005")
        assert ok is False

    def test_invalid_empty(self):
        ok, msg = validate_order_id("")
        assert ok is False

    def test_invalid_none(self):
        ok, msg = validate_order_id(None)
        assert ok is False

