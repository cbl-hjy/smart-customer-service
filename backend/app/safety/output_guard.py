"""输出侧 PII 脱敏：LLM 输出送前端前打码敏感信息。

fail-open 策略：脱敏异常时返回原文，不阻塞业务（与 RAG fail-open 风格一致）。
"""
import logging
import re
from typing import List, Tuple, Pattern, Union, Callable

from app.safety import PII_PATTERNS

logger = logging.getLogger(__name__)


def mask_pii(text: str) -> str:
    """打码 PII（订单号/退款单/工单/手机号/运单号）。

    Args:
        text: 待脱敏的文本

    Returns:
        打码后的文本；异常时 fail-open 返回原文

    匹配顺序按 PII_PATTERNS 定义：先 11 位订单号/退款单，再 10 位运单号，
    避免 SF\d{10} 截断 SF\d{11} 的尾部数字。
    """
    if not text:
        return text
    try:
        for pattern, replacement in PII_PATTERNS:
            # 用 re.sub 而非 pattern.sub：使 fail-open 可被测试拦截（patch re.sub 生效）
            if callable(replacement):
                text = re.sub(pattern, replacement, text)
            else:
                text = re.sub(pattern, replacement, text)
        return text
    except Exception as e:
        logger.warning(f"mask_pii 失败，fail-open 返回原文: {e}")
        return text
