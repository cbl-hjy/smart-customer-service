"""test_ticket_state — 工单状态机 + SLA 超时升级测试。

Source: plan/ticket-system step 2
AC-4: 状态机 open -> in_progress -> resolved -> closed，非法转换抛 ValueError
AC-5: SLA 超时升级，超过响应/解决截止时间 priority 自动升级（now 参数可注入）
"""
from datetime import datetime, timedelta
import pytest

from app.business.ticket_state import (
    TicketStatus,
    TicketPriority,
    transition,
    bump_priority,
    compute_effective_priority,
)
from app.business.models import SupportTicket


def _make_ticket(status="open", priority="normal",
                 resp_deadline=None, resolve_deadline=None,
                 created_at=None):
    """构造测试用 SupportTicket（不写 DB）。"""
    now = datetime.utcnow()
    return SupportTicket(
        ticket_id="HD20260803123456",
        user_id="userA",
        reason="测试",
        status=status,
        priority=priority,
        sla_response_deadline=resp_deadline or now + timedelta(minutes=30),
        sla_resolve_deadline=resolve_deadline or now + timedelta(hours=24),
        created_at=created_at or now,
    )


class TestStateMachine:
    """AC-4: 状态机合法/非法转换。"""

    def test_open_to_in_progress(self):
        """open -> in_progress 合法。"""
        result = transition("open", "progress")
        assert result == "in_progress"

    def test_in_progress_to_resolved(self):
        """in_progress -> resolved 合法。"""
        result = transition("in_progress", "resolve")
        assert result == "resolved"

    def test_resolved_to_closed(self):
        """resolved -> closed 合法。"""
        result = transition("resolved", "close")
        assert result == "closed"

    def test_open_to_resolved_illegal(self):
        """open -> resolve 非法（跳过 in_progress）。"""
        with pytest.raises(ValueError, match="非法状态转换"):
            transition("open", "resolve")

    def test_resolved_to_in_progress_illegal(self):
        """resolved -> in_progress 非法（不可回退）。"""
        with pytest.raises(ValueError, match="非法状态转换"):
            transition("resolved", "progress")

    def test_closed_to_any_illegal(self):
        """closed 状态不能再转换。"""
        with pytest.raises(ValueError, match="非法状态转换"):
            transition("closed", "progress")
        with pytest.raises(ValueError, match="非法状态转换"):
            transition("closed", "resolve")

    def test_unknown_action_raises(self):
        """未知 action 抛 ValueError。"""
        with pytest.raises(ValueError):
            transition("open", "unknown_action")

    def test_unknown_status_raises(self):
        """未知 status 抛 ValueError。"""
        with pytest.raises(ValueError):
            transition("unknown_status", "progress")


class TestPriorityBump:
    """AC-5: priority 升级。"""

    def test_bump_normal_to_high(self):
        """normal -> high。"""
        assert bump_priority("normal") == "high"

    def test_bump_high_to_urgent(self):
        """high -> urgent。"""
        assert bump_priority("high") == "urgent"

    def test_bump_urgent_stays_urgent(self):
        """urgent 已是最高，保持不变。"""
        assert bump_priority("urgent") == "urgent"


class TestEffectivePriority:
    """AC-5: SLA 超时实时计算 effective_priority。"""

    def test_no_overdue_returns_base(self):
        """未超时，返回原 priority。"""
        now = datetime.utcnow()
        ticket = _make_ticket(
            priority="normal",
            resp_deadline=now + timedelta(minutes=10),
            resolve_deadline=now + timedelta(hours=10),
        )
        assert compute_effective_priority(ticket, now=now) == "normal"

    def test_response_overdue_bumps_priority(self):
        """响应超时（open 状态且超过响应截止），priority 升级。"""
        now = datetime.utcnow()
        ticket = _make_ticket(
            status="open",
            priority="normal",
            resp_deadline=now - timedelta(minutes=5),  # 响应已超时
            resolve_deadline=now + timedelta(hours=20),
        )
        assert compute_effective_priority(ticket, now=now) == "high"

    def test_resolve_overdue_bumps_priority(self):
        """解决超时（in_progress 状态且超过解决截止），priority 升级。"""
        now = datetime.utcnow()
        ticket = _make_ticket(
            status="in_progress",
            priority="normal",
            resp_deadline=now - timedelta(minutes=40),  # 响应已过
            resolve_deadline=now - timedelta(hours=2),  # 解决已超时
        )
        assert compute_effective_priority(ticket, now=now) == "high"

    def test_resolved_status_not_bumped(self):
        """resolved 状态不再升级（已解决）。"""
        now = datetime.utcnow()
        ticket = _make_ticket(
            status="resolved",
            priority="normal",
            resp_deadline=now - timedelta(hours=1),
            resolve_deadline=now - timedelta(hours=1),
        )
        assert compute_effective_priority(ticket, now=now) == "normal"

    def test_closed_status_not_bumped(self):
        """closed 状态不再升级。"""
        now = datetime.utcnow()
        ticket = _make_ticket(
            status="closed",
            priority="normal",
            resp_deadline=now - timedelta(hours=48),
            resolve_deadline=now - timedelta(hours=48),
        )
        assert compute_effective_priority(ticket, now=now) == "normal"

    def test_urgent_stays_urgent_when_overdue(self):
        """urgent 超时仍为 urgent。"""
        now = datetime.utcnow()
        ticket = _make_ticket(
            status="open",
            priority="urgent",
            resp_deadline=now - timedelta(minutes=5),
            resolve_deadline=now + timedelta(hours=20),
        )
        assert compute_effective_priority(ticket, now=now) == "urgent"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
