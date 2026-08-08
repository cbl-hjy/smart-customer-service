"""test_ticket_tools — 工具层集成测试。

Source: plan/ticket-system step 5-7
AC-2: transfer_to_human 改造为持久化工单创建
AC-3: query_ticket 新工具，用户查自己的工单
"""
from datetime import datetime
import pytest
from unittest.mock import patch, MagicMock, AsyncMock
from sqlmodel import SQLModel
from sqlalchemy.ext.asyncio import create_async_engine, AsyncSession
from sqlalchemy.orm import sessionmaker

from app.business.models import User, SupportTicket
from app.business.backend import MockBackend
from app.agent.tools import ToolDispatcher, TOOLS


@pytest.fixture
def backend_factory():
    """构造内存 backend。"""
    engine = create_async_engine("sqlite+aiosqlite:///:memory:", echo=False)

    async def _setup():
        async with engine.begin() as conn:
            await conn.run_sync(SQLModel.metadata.create_all)
        async_session = sessionmaker(engine, class_=AsyncSession, expire_on_commit=False)
        async with async_session() as session:
            session.add(User(user_id="userA", name="张三", phone="13800000001", vip_level="gold"))
            await session.commit()
        return MockBackend(async_session)

    return _setup


class TestTransferToHumanPersists:
    """AC-2: transfer_to_human 改造为持久化。"""

    @pytest.mark.asyncio
    async def test_transfer_to_human_creates_ticket(self, backend_factory):
        """transfer_to_human 调 backend.create_ticket 持久化。"""
        backend = await backend_factory()
        dispatcher = ToolDispatcher(backend=backend)

        result = await dispatcher.execute(
            tool_name="transfer_to_human",
            arguments={"reason": "商品质量问题投诉"},
            user_id="userA",
        )

        assert result is not None
        assert "ticket_id" in result
        assert result["ticket_id"].startswith("HD")
        assert "script" in result
        assert result["ticket_id"] in result["script"]  # script 含真实 ticket_id

        # 验证持久化
        tickets = await backend.query_tickets(user_id="userA")
        assert len(tickets) == 1
        assert tickets[0]["ticket_id"] == result["ticket_id"]
        assert tickets[0]["reason"] == "商品质量问题投诉"

    @pytest.mark.asyncio
    async def test_transfer_to_human_no_random_ticket(self, backend_factory):
        """ticket_id 是持久化的真实 ID，不是每次随机的。"""
        backend = await backend_factory()
        dispatcher = ToolDispatcher(backend=backend)

        result = await dispatcher.execute(
            tool_name="transfer_to_human",
            arguments={"reason": "投诉"},
            user_id="userA",
        )
        ticket_id = result["ticket_id"]

        # 再查工单，ID 一致
        tickets = await backend.query_tickets(user_id="userA")
        assert tickets[0]["ticket_id"] == ticket_id


class TestQueryTicketTool:
    """AC-3: query_ticket 新工具。"""

    def test_query_ticket_in_tools_schema(self):
        """query_ticket 已加入 TOOLS schema。"""
        tool_names = [t["function"]["name"] for t in TOOLS]
        assert "query_ticket" in tool_names

    @pytest.mark.asyncio
    async def test_query_ticket_returns_user_tickets(self, backend_factory):
        """query_ticket 返回当前用户的工单列表。"""
        backend = await backend_factory()
        # 先创建 2 个工单
        await backend.create_ticket(user_id="userA", reason="工单1")
        await backend.create_ticket(user_id="userA", reason="工单2")

        dispatcher = ToolDispatcher(backend=backend)
        result = await dispatcher.execute(
            tool_name="query_ticket",
            arguments={},
            user_id="userA",
        )

        assert result is not None
        assert "tickets" in result
        assert len(result["tickets"]) == 2

    @pytest.mark.asyncio
    async def test_query_ticket_user_isolation(self, backend_factory):
        """query_ticket 按 user_id 隔离（user A 查不到 user B 工单）。"""
        backend = await backend_factory()
        await backend.create_ticket(user_id="userA", reason="userA 工单")
        await backend.create_ticket(user_id="userB", reason="userB 工单")

        dispatcher = ToolDispatcher(backend=backend)
        result = await dispatcher.execute(
            tool_name="query_ticket",
            arguments={},
            user_id="userA",
        )

        assert len(result["tickets"]) == 1
        assert result["tickets"][0]["reason"] == "userA 工单"

    @pytest.mark.asyncio
    async def test_query_ticket_empty_list(self, backend_factory):
        """无工单时返回空列表。"""
        backend = await backend_factory()
        dispatcher = ToolDispatcher(backend=backend)

        result = await dispatcher.execute(
            tool_name="query_ticket",
            arguments={},
            user_id="userA",
        )

        assert result is not None
        assert result["tickets"] == []


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
