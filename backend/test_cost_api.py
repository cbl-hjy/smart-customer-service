"""成本查询 API 测试。

Source: plan/cost-observability Phase 3 step 12
AC-7: GET /api/cost/summary?group_by=model 返回按模型聚合统计
"""
import pytest
import pytest_asyncio
from httpx import AsyncClient, ASGITransport
from sqlmodel import SQLModel

from app.main import app
from app.models.database import engine
from app.cost.models import CostRecord


@pytest_asyncio.fixture(autouse=True)
async def setup_db():
    """每个测试前重建表。"""
    from sqlalchemy import text
    async with engine.begin() as conn:
        await conn.execute(text("DROP TABLE IF EXISTS cost_records"))
        await conn.run_sync(SQLModel.metadata.create_all)
    yield
    # 清理 cost_records 表
    async with engine.begin() as conn:
        await conn.execute(text("DELETE FROM cost_records"))


@pytest.mark.asyncio
async def test_summary_group_by_model():
    """AC-7: 按 model 聚合返回 token 统计。"""
    from sqlalchemy.ext.asyncio import AsyncSession
    # 灌入测试数据
    async with AsyncSession(engine) as session:
        session.add(CostRecord(
            session_id="s1", user_id="u1", route_signal="tool_keyword",
            model_used="deepseek-reasoner", prompt_tokens=100, completion_tokens=50,
            total_tokens=150, ttft_ms=800, cached=False,
        ))
        session.add(CostRecord(
            session_id="s2", user_id="u1", route_signal="default_small",
            model_used="deepseek-chat", prompt_tokens=20, completion_tokens=10,
            total_tokens=30, ttft_ms=200, cached=False,
        ))
        session.add(CostRecord(
            session_id="s3", user_id="u1", route_signal="default_small",
            model_used="deepseek-chat", prompt_tokens=0, completion_tokens=0,
            total_tokens=0, ttft_ms=0, cached=True,
        ))
        await session.commit()

    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        resp = await client.get("/api/cost/summary?group_by=model")

    assert resp.status_code == 200
    data = resp.json()
    assert "groups" in data
    # 按 model 分组应有 2 组
    assert len(data["groups"]) == 2

    model_groups = {g["group_key"]: g for g in data["groups"]}
    assert "deepseek-reasoner" in model_groups
    assert "deepseek-chat" in model_groups

    # reasoner: 1 条，总 150 token
    r = model_groups["deepseek-reasoner"]
    assert r["request_count"] == 1
    assert r["total_tokens"] == 150

    # chat: 2 条（含 1 条 cached），总 30 token
    c = model_groups["deepseek-chat"]
    assert c["request_count"] == 2
    assert c["total_tokens"] == 30


@pytest.mark.asyncio
async def test_summary_group_by_session():
    """按 session 聚合。"""
    from sqlalchemy.ext.asyncio import AsyncSession
    async with AsyncSession(engine) as session:
        session.add(CostRecord(
            session_id="sess-a", user_id="u1", route_signal="default_small",
            model_used="deepseek-chat", prompt_tokens=10, completion_tokens=5,
            total_tokens=15, ttft_ms=100, cached=False,
        ))
        session.add(CostRecord(
            session_id="sess-a", user_id="u1", route_signal="tool_keyword",
            model_used="deepseek-reasoner", prompt_tokens=50, completion_tokens=30,
            total_tokens=80, ttft_ms=500, cached=False,
        ))
        session.add(CostRecord(
            session_id="sess-b", user_id="u1", route_signal="default_small",
            model_used="deepseek-chat", prompt_tokens=20, completion_tokens=10,
            total_tokens=30, ttft_ms=200, cached=False,
        ))
        await session.commit()

    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        resp = await client.get("/api/cost/summary?group_by=session")

    assert resp.status_code == 200
    data = resp.json()
    session_groups = {g["group_key"]: g for g in data["groups"]}
    assert len(session_groups) == 2
    assert session_groups["sess-a"]["total_tokens"] == 95  # 15+80
    assert session_groups["sess-a"]["request_count"] == 2
    assert session_groups["sess-b"]["total_tokens"] == 30


@pytest.mark.asyncio
async def test_summary_empty_db():
    """空 DB 返回空 groups。"""
    from sqlalchemy import text
    async with engine.begin() as conn:
        await conn.execute(text("DELETE FROM cost_records"))

    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        resp = await client.get("/api/cost/summary?group_by=model")

    assert resp.status_code == 200
    assert resp.json()["groups"] == []
