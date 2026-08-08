"""ticket_state — 工单状态机 + SLA 超时升级核心逻辑。

Source: plan/ticket-system step 2
AC-4: 状态机 open -> in_progress -> resolved -> closed (不可回退)
AC-5: SLA 超时升级，查询时实时计算 effective_priority (不写 DB)
"""
from datetime import datetime
from typing import Optional

from app.business.models import SupportTicket


# 状态枚举
class TicketStatus:
    OPEN = "open"
    IN_PROGRESS = "in_progress"
    RESOLVED = "resolved"
    CLOSED = "closed"


# 优先级枚举
class TicketPriority:
    NORMAL = "normal"
    HIGH = "high"
    URGENT = "urgent"


# 状态机转换映射： (current_status, action) -> new_status
_TRANSITIONS = {
    (TicketStatus.OPEN, "progress"): TicketStatus.IN_PROGRESS,
    (TicketStatus.IN_PROGRESS, "resolve"): TicketStatus.RESOLVED,
    (TicketStatus.RESOLVED, "close"): TicketStatus.CLOSED,
}

# 优先级升级顺序
_PRIORITY_ORDER = [TicketPriority.NORMAL, TicketPriority.HIGH, TicketPriority.URGENT]


def transition(current_status: str, action: str) -> str:
    """状态机转换函数。

    Args:
        current_status: 当前状态 (open/in_progress/resolved/closed)
        action: 动作 (progress/resolve/close)

    Returns:
        新状态

    Raises:
        ValueError: 非法转换（未知状态/未知动作/不允许的转换）
    """
    key = (current_status, action)
    if key in _TRANSITIONS:
        return _TRANSITIONS[key]
    valid_statuses = {s for s, _ in _TRANSITIONS.keys()} | {TicketStatus.CLOSED}
    valid_actions = {a for _, a in _TRANSITIONS.keys()}
    if current_status not in valid_statuses:
        raise ValueError(f"非法状态转换: 未知状态 \'{current_status}\'")
    if action not in valid_actions:
        raise ValueError(f"非法状态转换: 未知动作 \'{action}\'")
    raise ValueError(
        f"非法状态转换: {current_status} --{action}--> 不允许"
        f"（当前状态不支持此动作，可能已终态或需先进入下一状态）"
    )


def bump_priority(priority: str) -> str:
    """优先级升一级。

    Args:
        priority: 当前优先级 (normal/high/urgent)

    Returns:
        升级后的优先级（urgent 保持不变）
    """
    if priority not in _PRIORITY_ORDER:
        raise ValueError(f"未知优先级: {priority}")
    idx = _PRIORITY_ORDER.index(priority)
    return _PRIORITY_ORDER[min(idx + 1, len(_PRIORITY_ORDER) - 1)]


def compute_effective_priority(
    ticket: SupportTicket,
    now: Optional[datetime] = None,
) -> str:
    """SLA 超时实时计算 effective_priority（不修改 DB）。

    规则：
    - resolved/closed 状态不再升级（已处理完毕）
    - open 状态超过 sla_response_deadline -> 升一级
    - open/in_progress 状态超过 sla_resolve_deadline -> 升一级

    Args:
        ticket: 工单对象
        now: 当前时间（None 用 datetime.utcnow()，测试可注入）

    Returns:
        effective priority（可能升级后的）
    """
    if now is None:
        now = datetime.utcnow()

    base = ticket.priority

    if ticket.status in (TicketStatus.RESOLVED, TicketStatus.CLOSED):
        return base

    if ticket.status == TicketStatus.OPEN and now > ticket.sla_response_deadline:
        return bump_priority(base)

    if ticket.status in (TicketStatus.OPEN, TicketStatus.IN_PROGRESS) and now > ticket.sla_resolve_deadline:
        return bump_priority(base)

    return base
