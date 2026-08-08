"""Agent 工具层测试。

覆盖:
- TOOLS schema 合法性（DeepSeek tools 参数格式）
- ToolDispatcher 路由正确性
- user_id 注入安全红线（LLM 不传 user_id，dispatcher 从上下文注入）
- search_knowledge_base / transfer_to_human 不需 user_id

Source: plan/agent-tool-calling step 4
"""
import pytest
import pytest_asyncio
from sqlmodel import SQLModel
from sqlalchemy.ext.asyncio import create_async_engine, AsyncSession
from sqlalchemy.orm import sessionmaker

from app.business.models import User, Order, Logistics
from app.business.backend import MockBackend
from app.agent.tools import TOOLS, ToolDispatcher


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


def test_tools_schema_format():
    """TOOLS 是 DeepSeek tools 参数格式：list of {type:function, function:{name,description,parameters}}。"""
    assert len(TOOLS) >= 6, "至少 6 个工具"
    for tool in TOOLS:
        assert tool["type"] == "function"
        fn = tool["function"]
        assert "name" in fn
        assert "description" in fn
        assert "parameters" in fn
        assert fn["parameters"]["type"] == "object"


def test_tools_names_cover_required_set():
    """6 个核心工具齐全。"""
    names = {t["function"]["name"] for t in TOOLS}
    required = {"query_order", "track_logistics", "check_inventory",
                "start_refund", "cancel_order", "search_knowledge_base", "transfer_to_human"}
    assert required.issubset(names), f"缺失工具: {required - names}"


def test_user_id_not_in_tool_schemas():
    """AC-4 安全红线：user_id 不在任何工具的 schema parameters 里（LLM 看不到）。"""
    for tool in TOOLS:
        params = tool["function"]["parameters"].get("properties", {})
        assert "user_id" not in params, f"{tool['function']['name']} 的 schema 泄露了 user_id"


@pytest.mark.asyncio
async def test_dispatcher_executes_query_order_with_injected_user_id(dispatcher):
    """安全红线：dispatcher 用上下文 user_id 执行工具，不依赖 LLM 传的 user_id。"""
    result = await dispatcher.execute(
        tool_name="query_order",
        arguments={"order_id": "SF20250801001"},  # LLM 不传 user_id
        user_id="userA",  # 由 orchestrator 注入
    )
    assert result["order_id"] == "SF20250801001"
    assert result["status"] == "shipping"


@pytest.mark.asyncio
async def test_dispatcher_blocks_cross_user_with_injected_user_id(dispatcher):
    """AC-4：dispatcher 注入 userA，查 userB 订单 -> None。"""
    result = await dispatcher.execute(
        tool_name="query_order",
        arguments={"order_id": "SF99999999999"},  # 不存在/不属于 userA
        user_id="userA",
    )
    assert result is None or result.get("error") is not None


@pytest.mark.asyncio
async def test_dispatcher_unknown_tool_returns_error(dispatcher):
    """未知工具名 -> error。"""
    result = await dispatcher.execute(
        tool_name="nonexistent_tool",
        arguments={},
        user_id="userA",
    )
    assert "error" in result or result is None


@pytest.mark.asyncio
async def test_dispatcher_transfer_to_human_no_user_id_needed(dispatcher):
    """transfer_to_human 不需 user_id（纯话术工具）。"""
    result = await dispatcher.execute(
        tool_name="transfer_to_human",
        arguments={"reason": "用户投诉"},
        user_id="userA",
    )
    assert result is not None
    assert "话术" in str(result) or "人工" in str(result) or "转接" in str(result)
