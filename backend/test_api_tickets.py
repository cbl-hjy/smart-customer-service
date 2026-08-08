"""test_api_tickets — 工单 API 端点测试。

Source: plan/ticket-system step 8-10
AC-6: GET /api/tickets 返回当前用户工单列表（user_id 隔离）
AC-7: GET /api/tickets/{id} 返回详情含 effective_priority
AC-8: POST /progress、/resolve、/close 正确推进状态机
"""
import pytest
from httpx import AsyncClient, ASGITransport
from sqlmodel import SQLModel

from app.main import app
from app.models.database import engine as conv_engine
from app.business.backend import MockBackend
from app.business.models import User, SupportTicket
from sqlalchemy.ext.asyncio import create_async_engine, AsyncSession
from sqlalchemy.orm import sessionmaker
from datetime import datetime, timedelta


@pytest.fixture
def setup_backend(monkeypatch):
    """替换 MockBackend 的 session_factory 为内存 DB。"""
    test_engine = create_async_engine("sqlite+aiosqlite:///:memory:", echo=False)

    async def _setup():
        async with test_engine.begin() as conn:
            await conn.run_sync(SQLModel.metadata.create_all)
        async_session = sessionmaker(test_engine, class_=AsyncSession, expire_on_commit=False)
        async with async_session() as session:
            session.add(User(user_id="userA", name="张三", phone="13800000001", vip_level="gold"))
            session.add(User(user_id="userB", name="李四", phone="13800000002", vip_level="normal"))
            await session.commit()
        return MockBackend(async_session)

    # mock orchestrator 的 backend 获取方式（chat.py 里直接 new MockBackend）
    # 这里直接 mock MockBackend.__new__ 返回我们的实例
    return _setup


class TestGetTicketsList:
    """AC-6: GET /api/tickets 用户工单列表 + 隔离。"""

    @pytest.mark.asyncio
    async def test_get_tickets_returns_user_tickets(self, setup_backend):
        """GET /api/tickets?user_id=userA 返回 userA 的工单。"""
        backend = await setup_backend()
        await backend.create_ticket(user_id="userA", reason="测试工单1")
        await backend.create_ticket(user_id="userA", reason="测试工单2")

        # mock 依赖
        import app.api.tickets as tickets_module
        original_get_backend = tickets_module.get_backend
        async def fake_get_backend():
            return backend
        monkeypatch_setattr(tickets_module, "get_backend", fake_get_backend)

        transport = ASGITransport(app=app)
        async with AsyncClient(transport=transport, base_url="http://test") as client:
            resp = await client.get("/api/tickets?user_id=userA")

        assert resp.status_code == 200
        data = resp.json()
        assert "tickets" in data
        assert len(data["tickets"]) == 2

    @pytest.mark.asyncio
    async def test_get_tickets_user_isolation(self, setup_backend):
        """user A 查不到 user B 的工单。"""
        backend = await setup_backend()
        await backend.create_ticket(user_id="userA", reason="userA 工单")
        await backend.create_ticket(user_id="userB", reason="userB 工单")

        import app.api.tickets as tickets_module
        async def fake_get_backend():
            return backend
        monkeypatch_setattr(tickets_module, "get_backend", fake_get_backend)

        transport = ASGITransport(app=app)
        async with AsyncClient(transport=transport, base_url="http://test") as client:
            resp = await client.get("/api/tickets?user_id=userA")

        assert resp.status_code == 200
        tickets = resp.json()["tickets"]
        assert len(tickets) == 1
        assert tickets[0]["reason"] == "userA 工单"


class TestGetTicketDetail:
    """AC-7: GET /api/tickets/{id} 详情含 effective_priority。"""

    @pytest.mark.asyncio
    async def test_get_ticket_detail_includes_effective_priority(self, setup_backend):
        """详情返回含 effective_priority 字段。"""
        backend = await setup_backend()
        result = await backend.create_ticket(user_id="userA", reason="详情测试")

        import app.api.tickets as tickets_module
        async def fake_get_backend():
            return backend
        monkeypatch_setattr(tickets_module, "get_backend", fake_get_backend)

        transport = ASGITransport(app=app)
        async with AsyncClient(transport=transport, base_url="http://test") as client:
            resp = await client.get(f"/api/tickets/{result['ticket_id']}?user_id=userA")

        assert resp.status_code == 200
        ticket = resp.json()
        assert ticket["ticket_id"] == result["ticket_id"]
        assert "effective_priority" in ticket
        assert ticket["effective_priority"] == "normal"

    @pytest.mark.asyncio
    async def test_get_ticket_not_found(self, setup_backend):
        """不存在的工单返回 404。"""
        backend = await setup_backend()

        import app.api.tickets as tickets_module
        async def fake_get_backend():
            return backend
        monkeypatch_setattr(tickets_module, "get_backend", fake_get_backend)

        transport = ASGITransport(app=app)
        async with AsyncClient(transport=transport, base_url="http://test") as client:
            resp = await client.get("/api/tickets/HD_NOT_EXIST?user_id=userA")

        assert resp.status_code == 404


class TestTicketStateTransitions:
    """AC-8: POST /progress、/resolve、/close 状态推进。"""

    @pytest.mark.asyncio
    async def test_progress_transition(self, setup_backend):
        """POST /progress: open -> in_progress。"""
        backend = await setup_backend()
        result = await backend.create_ticket(user_id="userA", reason="测试")

        import app.api.tickets as tickets_module
        async def fake_get_backend():
            return backend
        monkeypatch_setattr(tickets_module, "get_backend", fake_get_backend)

        transport = ASGITransport(app=app)
        async with AsyncClient(transport=transport, base_url="http://test") as client:
            resp = await client.post(f"/api/tickets/{result['ticket_id']}/progress")

        assert resp.status_code == 200
        assert resp.json()["status"] == "in_progress"

    @pytest.mark.asyncio
    async def test_resolve_transition(self, setup_backend):
        """POST /resolve: in_progress -> resolved。"""
        backend = await setup_backend()
        result = await backend.create_ticket(user_id="userA", reason="测试")
        await backend.progress_ticket(ticket_id=result["ticket_id"])

        import app.api.tickets as tickets_module
        async def fake_get_backend():
            return backend
        monkeypatch_setattr(tickets_module, "get_backend", fake_get_backend)

        transport = ASGITransport(app=app)
        async with AsyncClient(transport=transport, base_url="http://test") as client:
            resp = await client.post(f"/api/tickets/{result['ticket_id']}/resolve")

        assert resp.status_code == 200
        assert resp.json()["status"] == "resolved"

    @pytest.mark.asyncio
    async def test_close_transition(self, setup_backend):
        """POST /close: resolved -> closed。"""
        backend = await setup_backend()
        result = await backend.create_ticket(user_id="userA", reason="测试")
        await backend.progress_ticket(ticket_id=result["ticket_id"])
        await backend.resolve_ticket(ticket_id=result["ticket_id"])

        import app.api.tickets as tickets_module
        async def fake_get_backend():
            return backend
        monkeypatch_setattr(tickets_module, "get_backend", fake_get_backend)

        transport = ASGITransport(app=app)
        async with AsyncClient(transport=transport, base_url="http://test") as client:
            resp = await client.post(f"/api/tickets/{result['ticket_id']}/close")

        assert resp.status_code == 200
        assert resp.json()["status"] == "closed"

    @pytest.mark.asyncio
    async def test_illegal_transition_returns_400(self, setup_backend):
        """非法转换返回 400。"""
        backend = await setup_backend()
        result = await backend.create_ticket(user_id="userA", reason="测试")
        # open 直接 resolve 非法

        import app.api.tickets as tickets_module
        async def fake_get_backend():
            return backend
        monkeypatch_setattr(tickets_module, "get_backend", fake_get_backend)

        transport = ASGITransport(app=app)
        async with AsyncClient(transport=transport, base_url="http://test") as client:
            resp = await client.post(f"/api/tickets/{result['ticket_id']}/resolve")

        assert resp.status_code == 400
        assert "非法状态转换" in resp.json()["detail"]

    @pytest.mark.asyncio
    async def test_progress_nonexistent_returns_404(self, setup_backend):
        """操作不存在的工单返回 404。"""
        backend = await setup_backend()

        import app.api.tickets as tickets_module
        async def fake_get_backend():
            return backend
        monkeypatch_setattr(tickets_module, "get_backend", fake_get_backend)

        transport = ASGITransport(app=app)
        async with AsyncClient(transport=transport, base_url="http://test") as client:
            resp = await client.post("/api/tickets/HD_NOT_EXIST/progress")

        assert resp.status_code == 404


# helper: monkeypatch setattr
def monkeypatch_setattr(module, attr, value):
    """简单替换模块属性（避免 import pytest monkeypatch fixture）。"""
    setattr(module, attr, value)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
