"""test_membership_tools — query_membership + redeem_coupon 工具测试。

Source: plan/membership step 4, AC-6/7
"""
import pytest
import pytest_asyncio
from sqlmodel import SQLModel
from sqlalchemy.ext.asyncio import create_async_engine, AsyncSession
from sqlalchemy.orm import sessionmaker

from app.business.models import User, MembershipBenefit, Coupon
from app.business.backend import MockBackend
from app.business.seed import MOCK_BENEFITS, MOCK_COUPONS, MOCK_USERS
from app.agent.tools import ToolDispatcher, TOOLS


@pytest_asyncio.fixture
async def dispatcher():
    """内存 SQLite + 灌入 mock 会员数据。"""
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

    backend = MockBackend(async_session)
    yield ToolDispatcher(backend)


# ============ TOOLS schema 验证 ============

class TestMembershipToolsSchema:
    """query_membership + redeem_coupon 工具 schema 注册。"""

    def test_query_membership_in_tools_list(self):
        """TOOLS 列表含 query_membership。"""
        names = [t["function"]["name"] for t in TOOLS]
        assert "query_membership" in names, "TOOLS 应包含 query_membership"

    def test_redeem_coupon_in_tools_list(self):
        """TOOLS 列表含 redeem_coupon。"""
        names = [t["function"]["name"] for t in TOOLS]
        assert "redeem_coupon" in names, "TOOLS 应包含 redeem_coupon"

    def test_query_membership_schema_no_required_params(self):
        """query_membership schema 无必填参数(user_id 由系统注入)。"""
        tool = next(t for t in TOOLS if t["function"]["name"] == "query_membership")
        assert tool["function"]["parameters"].get("required", []) == []

    def test_redeem_coupon_schema_requires_coupon_id(self):
        """redeem_coupon schema 必填 coupon_id。"""
        tool = next(t for t in TOOLS if t["function"]["name"] == "redeem_coupon")
        props = tool["function"]["parameters"]["properties"]
        assert "coupon_id" in props
        assert "coupon_id" in tool["function"]["parameters"]["required"]


# ============ 工具执行测试 ============

@pytest.mark.asyncio
async def test_query_membership_tool_returns_info(dispatcher):
    """AC-6: query_membership 工具返回 {vip_level, points, benefits}"""
    result = await dispatcher.execute(
        tool_name="query_membership",
        arguments={},
        user_id="userA",
    )
    assert result is not None
    assert result["vip_level"] == "gold"
    assert result["points"] == 1200
    assert "benefits" in result


@pytest.mark.asyncio
async def test_redeem_coupon_tool_success(dispatcher):
    """AC-7: redeem_coupon 工具核销 active 优惠券成功"""
    result = await dispatcher.execute(
        tool_name="redeem_coupon",
        arguments={"coupon_id": "CPN001"},
        user_id="userA",
    )
    assert result is not None
    assert result["success"] is True
    assert result["status"] == "used"


@pytest.mark.asyncio
async def test_redeem_coupon_tool_cross_user_blocked(dispatcher):
    """AC-10: redeem_coupon 工具跨用户核销被拦截"""
    result = await dispatcher.execute(
        tool_name="redeem_coupon",
        arguments={"coupon_id": "CPN001"},
        user_id="userB",
    )
    assert result is not None
    assert result["success"] is False
    assert "无权访问" in result["error"]
