"""test_membership_backend.py — 会员体系 backend 测试。

Source: plan/membership step 2/3, AC-4/5/6/7/8/9/10
"""
import pytest
import pytest_asyncio
from datetime import datetime
from sqlmodel import SQLModel
from sqlalchemy.ext.asyncio import create_async_engine, AsyncSession
from sqlalchemy.orm import sessionmaker
from sqlalchemy import select

from app.business.models import User, MembershipBenefit, Coupon
from app.business.backend import MockBackend
from app.business.seed import MOCK_BENEFITS, MOCK_COUPONS, MOCK_USERS


@pytest_asyncio.fixture
async def backend():
    """构造内存 backend 并灌入 seed 数据。"""
    engine = create_async_engine("sqlite+aiosqlite:///:memory:", echo=False)
    async with engine.begin() as conn:
        await conn.run_sync(SQLModel.metadata.create_all)

    async_session = sessionmaker(engine, class_=AsyncSession, expire_on_commit=False)
    async with async_session() as session:
        for b in MOCK_BENEFITS:
            session.add(MembershipBenefit(**b))
        for c in MOCK_COUPONS:
            session.add(Coupon(**c))
        for u in MOCK_USERS:
            session.add(User(**u))
        await session.commit()
        yield MockBackend(async_session)


# AC-4: MockBackend 初始化 3 等级权益 + 3 用户积分
@pytest.mark.asyncio
async def test_ac4_seed_benefits_and_points(backend):
    """AC-4: seed 灌入 3 等级权益(normal/silver/gold) + 3 用户积分(userA=1200/userB=500/userC=0)"""
    async with backend._session_factory() as session:
        benefits = (await session.execute(select(MembershipBenefit))).scalars().all()
        levels = {b.vip_level for b in benefits}
        assert "normal" in levels
        assert "silver" in levels
        assert "gold" in levels

        users = (await session.execute(select(User))).scalars().all()
        points_map = {u.user_id: u.points for u in users}
        assert points_map.get("userA") == 1200
        assert points_map.get("userB") == 500
        assert points_map.get("userC") == 0


# AC-5: MockBackend 初始化 >=3 张优惠券(含 active/used/expired)
@pytest.mark.asyncio
async def test_ac5_seed_coupons_with_statuses(backend):
    """AC-5: seed 灌入 >=3 张优惠券,含 active/used/expired 三种状态"""
    async with backend._session_factory() as session:
        coupons = (await session.execute(select(Coupon))).scalars().all()
        assert len(coupons) >= 3
        statuses = {c.status for c in coupons}
        assert "active" in statuses
        assert "used" in statuses
        assert "expired" in statuses


# ============ get_user (plan/membership step 3) ============

@pytest.mark.asyncio
async def test_get_user_returns_user_with_vip_and_points(backend):
    """get_user(userA) 返回 dict 含 vip_level=gold + points=1200"""
    result = await backend.get_user("userA")
    assert result is not None
    assert result["user_id"] == "userA"
    assert result["vip_level"] == "gold"
    assert result["points"] == 1200


@pytest.mark.asyncio
async def test_get_user_returns_none_for_nonexistent(backend):
    """get_user 不存在的用户返回 None"""
    result = await backend.get_user("nonexistent_user")
    assert result is None


# ============ query_membership (plan/membership step 3, AC-6) ============

@pytest.mark.asyncio
async def test_ac6_query_membership_returns_full_info(backend):
    """AC-6: query_membership(userA) 返回 {vip_level, points, benefits}"""
    result = await backend.query_membership("userA")
    assert result is not None
    assert result["vip_level"] == "gold"
    assert result["points"] == 1200
    benefits = result["benefits"]
    assert benefits["discount_rate"] == 0.9
    assert benefits["priority_support"] is True
    assert benefits["free_shipping"] is True


@pytest.mark.asyncio
async def test_ac6_query_membership_normal_user(backend):
    """AC-6: query_membership(userC) 返回 normal 等级权益"""
    result = await backend.query_membership("userC")
    assert result is not None
    assert result["vip_level"] == "normal"
    assert result["points"] == 0
    benefits = result["benefits"]
    assert benefits["discount_rate"] == 1.0
    assert benefits["priority_support"] is False
    assert benefits["free_shipping"] is False


@pytest.mark.asyncio
async def test_ac6_query_membership_nonexistent_returns_none(backend):
    """AC-6: query_membership 不存在用户返回 None"""
    result = await backend.query_membership("nonexistent_user")
    assert result is None


# ============ redeem_coupon (plan/membership step 3, AC-7/8/9/10) ============

@pytest.mark.asyncio
async def test_ac7_redeem_coupon_active_to_used(backend):
    """AC-7: redeem_coupon 核销 active 优惠券 → status 变 used,返回核销成功"""
    result = await backend.redeem_coupon("CPN001", "userA")
    assert result is not None
    assert result["success"] is True
    assert result["status"] == "used"
    assert result["coupon_id"] == "CPN001"


@pytest.mark.asyncio
async def test_ac8_redeem_coupon_already_used(backend):
    """AC-8: redeem_coupon 核销已 used 券 → 返回错误'已核销'"""
    result = await backend.redeem_coupon("CPN002", "userA")
    assert result is not None
    assert result["success"] is False
    assert "已核销" in result["error"]


@pytest.mark.asyncio
async def test_ac9_redeem_coupon_expired(backend):
    """AC-9: redeem_coupon 核销已过期券 → 返回错误'已过期'"""
    result = await backend.redeem_coupon("CPN004", "userB")
    assert result is not None
    assert result["success"] is False
    assert "已过期" in result["error"]


@pytest.mark.asyncio
async def test_ac10_redeem_coupon_cross_user_isolation(backend):
    """AC-10: redeem_coupon 跨用户核销 → 返回错误'无权访问'(隔离红线)"""
    result = await backend.redeem_coupon("CPN001", "userB")
    assert result is not None
    assert result["success"] is False
    assert "无权访问" in result["error"]
