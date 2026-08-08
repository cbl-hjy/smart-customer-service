"""规则路由:基于工具关键词 + 消息长度判据选模型。

Source: plan/cost-observability Phase 1 step 3
AC-3/4/5/9: 路由函数返回 (model_name, route_signal)

设计原则:
  - 零 LLM 成本: 纯函数 + 关键词集合，不调 LLM
  - fail-open: 异常时走大模型（不阻塞业务）
  - 可迭代: 关键词集合可积累 bad case 升级
"""
import logging
from typing import Tuple

from app.config import DEEPSEEK_LARGE_MODEL, DEEPSEEK_SMALL_MODEL

logger = logging.getLogger(__name__)

# 工具关键词:命中任一 -> 大模型（涉及业务操作，需更强推理）
TOOL_KEYWORDS = frozenset({
    "退款", "取消", "物流", "订单", "发货", "运单", "退货", "换货",
    "赔偿", "投诉", "人工", "客服", "催", "破损", "丢失",
})

# 长查询阈值:超过此长度 -> 大模型（复杂描述需更强理解）
LONG_QUERY_THRESHOLD = 100


def route_model(message: str) -> Tuple[str, str]:
    """规则路由:返回 (model_name, route_signal)。

    判据优先级:
      1. 命中工具关键词 -> 大模型 + "tool_keyword"
      2. 消息长度 > 100 -> 大模型 + "long_query"
      3. 其他 -> 小模型 + "default_small"
      4. 异常 -> 大模型 + "fail_open" (AC-9)

    Args:
        message: 用户消息

    Returns:
        (model_name, route_signal) 元组
    """
    try:
        if not isinstance(message, str) or not message:
            # 异常输入 -> fail-open 走大模型
            return (DEEPSEEK_LARGE_MODEL, "fail_open")

        # 1. 工具关键词优先
        if any(kw in message for kw in TOOL_KEYWORDS):
            return (DEEPSEEK_LARGE_MODEL, "tool_keyword")

        # 2. 长查询
        if len(message) > LONG_QUERY_THRESHOLD:
            return (DEEPSEEK_LARGE_MODEL, "long_query")

        # 3. 默认小模型
        return (DEEPSEEK_SMALL_MODEL, "default_small")

    except Exception as e:
        logger.warning(f"route_model 异常，fail-open 走大模型: {e}")
        return (DEEPSEEK_LARGE_MODEL, "fail_open")
