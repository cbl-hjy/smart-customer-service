"""test_ticket_backend — backend 工单方法测试。

Source: plan/ticket-system step 4
AC-2: create_ticket 持久化工单，返回真实 ticket_id
AC-3: query_tickets/get_ticket 按 user_id 隔离
AC-4: progress/resolve/close 状态机推进
"""
from datetime import datetime, timedelta
import pytest
from sqlmodel import SQLModel
from sqlalchemy.ext.asyncio import create_async_engine, AsyncSession
from sqlalchemy.orm import sessionmaker

from app.business.models import User, Order, SupportTicket
from app.business.backend import MockBackend
from app.business.ticket_state import TicketStatus


@pytest.fixture
def backend_factory():
    """构造内存 backend。"""
    engine = create_async_engine("sqlite+aiosqlite:///:memory:", echo=False)

    async def _setup():
        async with engine.begin() as conn:
            await conn.run_sync(SQLModel.metadata.create_all)
        async_session = sessionmaker(engine, class_=AsyncSession, expire_on_commit=False)
        async with async_session() as session:
            session.add_all([
                User(user_id="userA", name="张三", phone="13800000001", vip_level="gold"),
                User(user_id="userB", name="李四", phone="13800000002", vip_level="normal"),
            ])
            await session.commit()
        return MockBackend(async_session)

    return _setup


class TestCreateTicket:
    """AC-2: create_ticket 持久化工单。"""

    @pytest.mark.asyncio
    async def test_create_ticket_returns_real_ticket_id(self, backend_factory):
        """create_ticket 返回真实 ticket_id（HD 开头，非随机）。"""
        backend = await backend_factory()
        result = await backend.create_ticket(user_id="userA", reason="商品质量问题")

        assert result is not None
        assert result["ticket_id"].startswith("HD")
        assert len(result["ticket_id"]) >= 14  # HD + 日期 + 序号
        assert result["status"] == "open"
        assert result["priority"] == "normal"
        assert "sla_response_deadline" in result
        assert "sla_resolve_deadline" in result

    @pytest.mark.asyncio
    async def test_create_ticket_with_order_id(self, backend_factory):
        """create_ticket 可选关联 order_id。"""
        backend = await backend_factory()
        result = await backend.create_ticket(
            user_id="userA", reason="退款纠纷", order_id="SF20250801001"
        )
        assert result["order_id"] == "SF20250801001"

    @pytest.mark.asyncio
    async def test_create_ticket_persists_to_db(self, backend_factory):
        """工单持久化到 DB（再查能查到）。"""
        backend = await backend_factory()
        result = await backend.create_ticket(user_id="userA", reason="投诉")

        # 再查询验证持久化
        tickets = await backend.query_tickets(user_id="userA")
        assert len(tickets) == 1
        assert tickets[0]["ticket_id"] == result["ticket_id"]
        assert tickets[0]["reason"] == "投诉"

    @pytest.mark.asyncio
    async def test_create_ticket_sets_sla_deadlines(self, backend_factory):
        """create_ticket 设置 SLA 截止时间（响应 30 分钟，解决 24 小时）。"""
        backend = await backend_factory()
        before = datetime.utcnow()
        result = await backend.create_ticket(user_id="userA", reason="测试")

        resp_dl = datetime.fromisoformat(result["sla_response_deadline"])
        resolve_dl = datetime.fromisoformat(result["sla_resolve_deadline"])

        # 响应截止：创建后 ~30 分钟
        assert resp_dl > before
        assert (resp_dl - before).total_seconds() >= 25 * 60  # 至少 25 分钟
        assert (resp_dl - before).total_seconds() <= 35 * 60  # 至多 35 分钟
        # 解决截止：创建后 ~24 小时
        assert resolve_dl > resp_dl
        assert (resolve_dl - before).total_seconds() >= 23 * 3600
        assert (resolve_dl - before).total_seconds() <= 25 * 3600


class TestQueryTicketsUserIsolation:
    """AC-3: query_tickets 按 user_id 隔离。"""

    @pytest.mark.asyncio
    async def test_user_a_cannot_see_user_b_tickets(self, backend_factory):
        """user A 查不到 user B 的工单。"""
        backend = await backend_factory()
        await backend.create_ticket(user_id="userA", reason="userA 的工单")
        await backend.create_ticket(user_id="userB", reason="userB 的工单")

        tickets_a = await backend.query_tickets(user_id="userA")
        assert len(tickets_a) == 1
        assert tickets_a[0]["reason"] == "userA 的工单"

        tickets_b = await backend.query_tickets(user_id="userB")
        assert len(tickets_b) == 1
        assert tickets_b[0]["reason"] == "userB 的工单"

    @pytest.mark.asyncio
    async def test_get_ticket_user_isolation(self, backend_factory):
        """user A 用 user B 的 ticket_id 查不到。"""
        backend = await backend_factory()
        result = await backend.create_ticket(user_id="userB", reason="userB 工单")

        # user A 查 user B 的工单
        ticket = await backend.get_ticket(ticket_id=result["ticket_id"], user_id="userA")
        assert ticket is None

        # user B 查自己的工单
        ticket = await backend.get_ticket(ticket_id=result["ticket_id"], user_id="userB")
        assert ticket is not None
        assert ticket["ticket_id"] == result["ticket_id"]

    @pytest.mark.asyncio
    async def test_get_ticket_includes_effective_priority(self, backend_factory):
        """get_ticket 返回含 effective_priority。"""
        backend = await backend_factory()
        result = await backend.create_ticket(user_id="userA", reason="测试")
        ticket = await backend.get_ticket(ticket_id=result["ticket_id"], user_id="userA")

        assert ticket is not None
        assert "effective_priority" in ticket
        assert ticket["effective_priority"] == "normal"  # 未超时


class TestTicketStateTransitions:
    """AC-4: progress/resolve/close 状态机推进。"""

    @pytest.mark.asyncio
    async def test_progress_open_to_in_progress(self, backend_factory):
        """progress: open -> in_progress。"""
        backend = await backend_factory()
        result = await backend.create_ticket(user_id="userA", reason="测试")
        updated = await backend.progress_ticket(ticket_id=result["ticket_id"])

        assert updated["status"] == "in_progress"
        assert updated["ticket_id"] == result["ticket_id"]

    @pytest.mark.asyncio
    async def test_resolve_in_progress_to_resolved(self, backend_factory):
        """resolve: in_progress -> resolved。"""
        backend = await backend_factory()
        result = await backend.create_ticket(user_id="userA", reason="测试")
        await backend.progress_ticket(ticket_id=result["ticket_id"])
        updated = await backend.resolve_ticket(ticket_id=result["ticket_id"])

        assert updated["status"] == "resolved"
        assert updated["resolved_at"] is not None

    @pytest.mark.asyncio
    async def test_close_resolved_to_closed(self, backend_factory):
        """close: resolved -> closed。"""
        backend = await backend_factory()
        result = await backend.create_ticket(user_id="userA", reason="测试")
        await backend.progress_ticket(ticket_id=result["ticket_id"])
        await backend.resolve_ticket(ticket_id=result["ticket_id"])
        updated = await backend.close_ticket(ticket_id=result["ticket_id"])

        assert updated["status"] == "closed"
        assert updated["closed_at"] is not None

    @pytest.mark.asyncio
    async def test_illegal_transition_raises(self, backend_factory):
        """非法转换抛 ValueError（open 直接 resolve）。"""
        backend = await backend_factory()
        result = await backend.create_ticket(user_id="userA", reason="测试")

        with pytest.raises(ValueError, match="非法状态转换"):
            await backend.resolve_ticket(ticket_id=result["ticket_id"])  # open -> resolve 非法

    @pytest.mark.asyncio
    async def test_progress_nonexistent_ticket_returns_none(self, backend_factory):
        """操作不存在的工单返回 None。"""
        backend = await backend_factory()
        result = await backend.progress_ticket(ticket_id="HD_NOT_EXIST")
        assert result is None


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
