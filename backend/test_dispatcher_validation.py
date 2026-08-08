"""ToolDispatcher 入参校验集成测试。

覆盖 AC-6 集成侧:
- order_id="invalid" 传入 ToolDispatcher 返回格式错误提示
- 校验失败时不调 backend（隔离 SQL 查询）
- 合法 order_id 正常路由到 backend

Source: plan/safety-guardrails Phase 2 step 9
"""
import pytest
import pytest_asyncio
from unittest.mock import AsyncMock, patch
from sqlmodel import SQLModel
from sqlalchemy.ext.asyncio import create_async_engine, AsyncSession
from sqlalchemy.orm import sessionmaker

from app.business.models import User, Order
from app.business.backend import MockBackend
from app.agent.tools import ToolDispatcher


@pytest_asyncio.fixture
async def dispatcher():
    """内存 SQLite + mock 数据。"""
    engine = create_async_engine("sqlite+aiosqlite:///:memory:", echo=False)
    async with engine.begin() as conn:
        await conn.run_sync(SQLModel.metadata.create_all)
    async_session = sessionmaker(engine, class_=AsyncSession, expire_on_commit=False)

    async with async_session() as session:
        session.add_all([
            User(user_id="userA", name="张三", phone="13800000001", vip_level="gold"),
            Order(
                order_id="SF20250801001", user_id="userA", status="shipping",
                items=[{"product_id": "P001", "name": "无线耳机", "qty": 1, "price": 299}],
                amount=299,
            ),
        ])
        await session.commit()

    backend = MockBackend(async_session)
    yield ToolDispatcher(backend=backend)


class TestDispatcherOrderValidation:
    """AC-6: ToolDispatcher 对 order_id 做格式校验，失败返回 error 不调 backend。"""

    @pytest.mark.asyncio
    async def test_query_order_invalid_id_returns_error(self, dispatcher):
        """query_order 传入非法 order_id → 返回 error，不调 backend。"""
        result = await dispatcher.execute(
            tool_name="query_order",
            arguments={"order_id": "invalid"},
            user_id="userA",
        )
        assert result is not None
        assert "error" in result
        assert "订单号" in result["error"]

    @pytest.mark.asyncio
    async def test_track_logistics_invalid_id_returns_error(self, dispatcher):
        """track_logistics 传入非法 order_id → 返回 error。"""
        result = await dispatcher.execute(
            tool_name="track_logistics",
            arguments={"order_id": "SF123"},
            user_id="userA",
        )
        assert result is not None
        assert "error" in result
        assert "订单号" in result["error"]

    @pytest.mark.asyncio
    async def test_start_refund_invalid_id_returns_error(self, dispatcher):
        """start_refund 传入非法 order_id → 返回 error。"""
        result = await dispatcher.execute(
            tool_name="start_refund",
            arguments={"order_id": "RF20250801005", "reason": "质量问题"},
            user_id="userA",
        )
        assert result is not None
        assert "error" in result
        assert "订单号" in result["error"]

    @pytest.mark.asyncio
    async def test_cancel_order_invalid_id_returns_error(self, dispatcher):
        """cancel_order 传入非法 order_id → 返回 error。"""
        result = await dispatcher.execute(
            tool_name="cancel_order",
            arguments={"order_id": "wrong", "reason": "不想要了"},
            user_id="userA",
        )
        assert result is not None
        assert "error" in result
        assert "订单号" in result["error"]

    @pytest.mark.asyncio
    async def test_invalid_order_id_does_not_call_backend(self, dispatcher):
        """校验失败时不调 backend.query_order（隔离 SQL 查询）。"""
        with patch.object(
            dispatcher._backend, "query_order", new=AsyncMock()
        ) as mock_backend:
            result = await dispatcher.execute(
                tool_name="query_order",
                arguments={"order_id": "invalid"},
                user_id="userA",
            )
            assert "error" in result
            mock_backend.assert_not_called()

    @pytest.mark.asyncio
    async def test_valid_order_id_routes_to_backend(self, dispatcher):
        """合法 order_id 正常路由到 backend（不误拦）。"""
        result = await dispatcher.execute(
            tool_name="query_order",
            arguments={"order_id": "SF20250801001"},
            user_id="userA",
        )
        assert result is not None
        assert result.get("order_id") == "SF20250801001"
        assert "error" not in result
