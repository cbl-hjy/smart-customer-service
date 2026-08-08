"""test_ticket_model — SupportTicket 数据模型测试。

Source: plan/ticket-system step 1
AC-1: SupportTicket 表创建，含 ticket_id/user_id/order_id?/reason/status/priority/SLA 截止时间字段
"""
from datetime import datetime
import pytest
from sqlmodel import SQLModel, Session
from sqlalchemy import create_engine

from app.business.models import SupportTicket


@pytest.fixture
def engine():
    """内存 SQLite 引擎。"""
    eng = create_engine("sqlite:///:memory:", echo=False)
    SQLModel.metadata.create_all(eng)
    return eng


class TestSupportTicketModel:
    """AC-1: SupportTicket 模型字段完整性。"""

    def test_support_ticket_table_exists(self, engine):
        """SupportTicket 表可创建。"""
        with Session(engine) as session:
            from sqlalchemy import inspect
            inspector = inspect(engine)
            assert "support_tickets" in inspector.get_table_names()

    def test_create_ticket_with_required_fields(self, engine):
        """必填字段：ticket_id/user_id/reason/status/priority/SLA 截止时间。"""
        now = datetime.utcnow()
        with Session(engine) as session:
            ticket = SupportTicket(
                ticket_id="HD20260803123456",
                user_id="userA",
                reason="商品质量问题",
                status="open",
                priority="normal",
                sla_response_deadline=now,
                sla_resolve_deadline=now,
            )
            session.add(ticket)
            session.commit()
            session.refresh(ticket)

            assert ticket.ticket_id == "HD20260803123456"
            assert ticket.user_id == "userA"
            assert ticket.reason == "商品质量问题"
            assert ticket.status == "open"
            assert ticket.priority == "normal"

    def test_optional_order_id(self, engine):
        """order_id 可选（转人工时不一定有订单上下文）。"""
        now = datetime.utcnow()
        with Session(engine) as session:
            ticket = SupportTicket(
                ticket_id="HD20260803123457",
                user_id="userA",
                reason="咨询政策",
                status="open",
                priority="normal",
                sla_response_deadline=now,
                sla_resolve_deadline=now,
                order_id=None,
            )
            session.add(ticket)
            session.commit()
            assert ticket.order_id is None

    def test_optional_timestamps(self, engine):
        """resolved_at / closed_at 可选（创建时为 None）。"""
        now = datetime.utcnow()
        with Session(engine) as session:
            ticket = SupportTicket(
                ticket_id="HD20260803123458",
                user_id="userA",
                reason="投诉",
                status="open",
                priority="high",
                sla_response_deadline=now,
                sla_resolve_deadline=now,
            )
            session.add(ticket)
            session.commit()
            assert ticket.resolved_at is None
            assert ticket.closed_at is None

    def test_created_at_auto_set(self, engine):
        """created_at 自动设置。"""
        now = datetime.utcnow()
        with Session(engine) as session:
            ticket = SupportTicket(
                ticket_id="HD20260803123459",
                user_id="userA",
                reason="退款纠纷",
                status="open",
                priority="urgent",
                sla_response_deadline=now,
                sla_resolve_deadline=now,
            )
            session.add(ticket)
            session.commit()
            session.refresh(ticket)
            assert ticket.created_at is not None


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
