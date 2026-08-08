"""工具入参校验：在调用 backend 前校验 order_id 格式。

校验规则与 PII_PATTERNS 一致：
- 订单号: SF + 11位数字

返回 (bool, str)：(合法, 错误消息)。合法时错误消息为空。
"""
import re
from typing import Tuple

# 校验正则（fullmatch：必须整串匹配，避免部分匹配通过）
_ORDER_ID_RE = re.compile(r"SF\d{11}")


def validate_order_id(order_id: str) -> Tuple[bool, str]:
    """校验订单号格式：SF + 11位数字。

    Args:
        order_id: 待校验的订单号

    Returns:
        (True, "") 合法；(False, 错误提示) 非法
    """
    if not order_id or not isinstance(order_id, str):
        return (False, "订单号不能为空")
    if not _ORDER_ID_RE.fullmatch(order_id):
        return (False, "订单号格式不正确：需要 SF + 11位数字")
    return (True, "")

