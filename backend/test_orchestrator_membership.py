"""test_orchestrator_membership — gold 会员专属话术测试。

Source: plan/membership step 5, AC-11/12
"""
from unittest.mock import patch, MagicMock, AsyncMock

import pytest
from sqlmodel import SQLModel
from sqlalchemy.ext.asyncio import create_async_engine, AsyncSession
from sqlalchemy.orm import sessionmaker

from app.business.models import User, MembershipBenefit
from app.business.backend import MockBackend
from app.business.seed import MOCK_BENEFITS
from app.agent.orchestrator import AgentOrchestrator


def _make_backend_factory(vip_level="gold"):
    """构造含指定 vip_level 用户的 backend factory。"""
    engine = create_async_engine("sqlite+aiosqlite:///:memory:", echo=False)

    async def _setup():
        async with engine.begin() as conn:
            await conn.run_sync(SQLModel.metadata.create_all)
        async_session = sessionmaker(engine, class_=AsyncSession, expire_on_commit=False)
        async with async_session() as session:
            session.add(User(
                user_id="testU", name="测试", phone="13800000001",
                vip_level=vip_level, points=500,
            ))
            for b in MOCK_BENEFITS:
                session.add(MembershipBenefit(**b))
            await session.commit()
        return MockBackend(async_session)

    return _setup


def _mock_llm_response(content, tool_calls=None):
    msg = MagicMock()
    msg.content = content
    msg.tool_calls = tool_calls
    resp = MagicMock()
    resp.choices = [MagicMock(message=msg)]
    resp.usage = MagicMock(
        total_tokens=10, prompt_tokens=5, completion_tokens=5
    )
    return resp


def _mock_cache():
    mock_cache_inst = MagicMock()
    mock_cache_inst.lookup = AsyncMock(return_value=None)
    mock_cache_inst.store = AsyncMock()
    return mock_cache_inst


@pytest.mark.asyncio
async def test_ac11_gold_member_gets_membership_suffix():
    """AC-11: gold 会员 done 事件含 membership_suffix(非空)"""
    backend = await _make_backend_factory("gold")()
    orchestrator = AgentOrchestrator(backend=backend)

    with patch("app.agent.orchestrator.detect_injection",
               return_value=(False, "", False)), \
         patch("app.agent.orchestrator.assess_emotion",
               return_value={"emotion": "neutral", "urgency": "low",
                             "escalate_now": False}), \
         patch("app.agent.orchestrator.get_cache", return_value=_mock_cache()), \
         patch.object(orchestrator._client.chat.completions, "create",
                      return_value=_mock_llm_response("您好，有什么可以帮您？")):
        events = []
        async for ev in orchestrator.stream_chat(
            message="你好",
            user_id="testU",
            session_id="test_session",
        ):
            events.append(ev)

    done_events = [e for e in events if e["type"] == "done"]
    assert len(done_events) > 0
    done_data = done_events[-1]["data"]
    assert "membership_suffix" in done_data
    assert done_data["membership_suffix"] != ""


@pytest.mark.asyncio
async def test_ac12_normal_member_no_suffix():
    """AC-12: normal 会员 done 事件 membership_suffix 为空字符串"""
    backend = await _make_backend_factory("normal")()
    orchestrator = AgentOrchestrator(backend=backend)

    with patch("app.agent.orchestrator.detect_injection",
               return_value=(False, "", False)), \
         patch("app.agent.orchestrator.assess_emotion",
               return_value={"emotion": "neutral", "urgency": "low",
                             "escalate_now": False}), \
         patch("app.agent.orchestrator.get_cache", return_value=_mock_cache()), \
         patch.object(orchestrator._client.chat.completions, "create",
                      return_value=_mock_llm_response("您好，有什么可以帮您？")):
        events = []
        async for ev in orchestrator.stream_chat(
            message="你好",
            user_id="testU",
            session_id="test_session",
        ):
            events.append(ev)

    done_events = [e for e in events if e["type"] == "done"]
    assert len(done_events) > 0
    done_data = done_events[-1]["data"]
    assert done_data.get("membership_suffix", "") == ""
