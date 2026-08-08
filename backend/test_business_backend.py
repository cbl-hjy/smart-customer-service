"""Mock 业务后端单元测试。

覆盖:
- query_order 正常查询
- query_order user_id 隔离（AC-4 核心：userA 查 userB 订单返回 None）
- track_logistics user_id 隔离
- start_refund 事务（AC-3 核心：INSERT refunds + UPDATE orders.status）
- cancel_order 状态转换合法性

Source: plan/agent-tool-calling step 1, 3
"""
import pytest
import pytest_asyncio
from sqlmodel import SQLModel
from sqlalchemy.ext.asyncio import create_async_engine, AsyncSession
from sqlalchemy.orm import sessionmaker

from app.business.models import User, Order, Logistics, Refund
from app.business.backend import MockBackend


@pytest_asyncio.fixture
async def backend():
    """每个测试用内存 SQLite，隔离干净。"""
    engine = create_async_engine("sqlite+aiosqlite:///:memory:", echo=False)
    async with engine.begin() as conn:
        await conn.run_sync(SQLModel.metadata.create_all)
    async_session = sessionmaker(engine, class_=AsyncSession, expire_on_commit=False)

    # 灌入 mock 数据：userA 有 SF001，userB 有 SF002
    async with async_session() as session:
        session.add_all([
            User(user_id="userA", name="张三", phone="13800000001", vip_level="gold"),
            User(user_id="userB", name="李四", phone="13800000002", vip_level="silver"),
            Order(
                order_id="SF20250801001",
                user_id="userA",
                status="shipping",
                items=[{"product_id": "P001", "name": "无线耳机", "qty": 1, "price": 299}],
                amount=299,
            ),
            Order(
                order_id="SF20250801002",
                user_id="userB",
                status="delivered",
                items=[{"product_id": "P002", "name": "手机壳", "qty": 2, "price": 39}],
                amount=78,
            ),
            Logistics(
                tracking_id="SF1234567890",
                order_id="SF20250801001",
                carrier="顺丰速运",
                current_location="深圳转运中心",
                status="运输中",
                eta="2026-08-02",
                timeline=[
                    {"time": "2026-08-01 09:00", "location": "上海仓库", "event": "已揽收"},
                    {"time": "2026-08-01 14:00", "location": "深圳转运中心", "event": "运输中"},
                ],
            ),
        ])
        await session.commit()

    yield MockBackend(async_session)


@pytest.mark.asyncio
async def test_query_order_returns_order_for_owner(backend):
    """userA 查自己的订单 SF001 -> 返回订单详情。"""
    order = await backend.query_order(order_id="SF20250801001", user_id="userA")
    assert order is not None
    assert order["order_id"] == "SF20250801001"
    assert order["status"] == "shipping"
    assert order["items"][0]["name"] == "无线耳机"


@pytest.mark.asyncio
async def test_query_order_blocks_cross_user_access(backend):
    """AC-4 核心：userA 查 userB 的订单 SF002 -> 返回 None（不泄露）。"""
    order = await backend.query_order(order_id="SF20250801002", user_id="userA")
    assert order is None, "userA 不应能查到 userB 的订单"


@pytest.mark.asyncio
async def test_query_order_nonexistent_returns_none(backend):
    """查不存在的订单号 -> None。"""
    order = await backend.query_order(order_id="SF99999999999", user_id="userA")
    assert order is None


@pytest.mark.asyncio
async def test_track_logistics_returns_timeline(backend):
    """查物流轨迹 -> 返回含 timeline。"""
    logistics = await backend.track_logistics(order_id="SF20250801001", user_id="userA")
    assert logistics is not None
    assert logistics["carrier"] == "顺丰速运"
    assert len(logistics["timeline"]) >= 2
    assert logistics["current_location"] == "深圳转运中心"


@pytest.mark.asyncio
async def test_track_logistics_blocks_cross_user(backend):
    """AC-4：userA 查 userB 订单的物流 -> None。"""
    logistics = await backend.track_logistics(order_id="SF20250801002", user_id="userA")
    assert logistics is None


@pytest.mark.asyncio
async def test_start_refund_creates_refund_and_updates_order(backend):
    """AC-3 核心：start_refund 原子地 INSERT refunds + UPDATE orders.status。"""
    refund = await backend.start_refund(order_id="SF20250801001", user_id="userA", reason="商品质量问题")
    assert refund is not None
    assert refund["refund_id"].startswith("RF")
    assert refund["status"] == "pending"
    assert refund["order_id"] == "SF20250801001"
    assert refund["amount"] == 299

    # 验证订单状态已更新为 refunded
    order = await backend.query_order(order_id="SF20250801001", user_id="userA")
    assert order["status"] == "refunded"


@pytest.mark.asyncio
async def test_start_refund_blocks_cross_user(backend):
    """AC-4：userA 对 userB 的订单发起退款 -> None，不创建退款。"""
    refund = await backend.start_refund(order_id="SF20250801002", user_id="userA", reason="试图越权")
    assert refund is None


@pytest.mark.asyncio
async def test_cancel_order_updates_status(backend):
    """cancel_order 把订单状态改为 cancelled。"""
    result = await backend.cancel_order(order_id="SF20250801001", user_id="userA", reason="不想要了")
    assert result is True
    order = await backend.query_order(order_id="SF20250801001", user_id="userA")
    assert order["status"] == "cancelled"


@pytest.mark.asyncio
async def test_cancel_order_blocks_cross_user(backend):
    """AC-4：userA 取消 userB 的订单 -> False。"""
    result = await backend.cancel_order(order_id="SF20250801002", user_id="userA", reason="试图越权")
    assert result is False


@pytest.mark.asyncio
async def test_cancel_order_nonexistent_returns_false(backend):
    result = await backend.cancel_order(order_id="SF99999999999", user_id="userA", reason="x")
    assert result is False
