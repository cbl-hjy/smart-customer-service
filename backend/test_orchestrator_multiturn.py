"""test_orchestrator_multiturn — 多轮对话 RAG 拦截测试。

Source: spec/multi-turn-rag AC-1, AC-2, AC-3, AC-8, AC-9
方案 M: orchestrator 拦截 search_knowledge_base 的 tool_call,用 history 改写 query

核心行为:
  - AC-1: search_knowledge_base 被拦截,query 被 history 改写
  - AC-2: 无 history 时不改写(零开销)
  - AC-3: context_rewrite 异常时 fail-open 用原 query
  - AC-8: 改写日志可见(logger.info 记录原 query → 改写 query)
  - AC-9: 其他工具(query_order 等)不被拦截
"""
import sys
import os
import json
import pytest
from unittest.mock import patch, MagicMock, AsyncMock
from sqlmodel import SQLModel
from sqlalchemy.ext.asyncio import create_async_engine, AsyncSession
from sqlalchemy.orm import sessionmaker

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from app.business.models import User, Order
from app.business.backend import MockBackend
from app.agent.orchestrator import AgentOrchestrator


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
                Order(
                    order_id="SF20250801001", user_id="userA", status="shipping",
                    items=[{"product_id": "P001", "name": "无线耳机", "qty": 1, "price": 299}],
                    amount=299,
                ),
            ])
            await session.commit()
        return MockBackend(async_session)

    return _setup


def _mock_llm_response_with_tool_call(tool_name, arguments):
    """构造 mock LLM response,带单个 tool_call。"""
    mock_tc = MagicMock()
    mock_tc.id = "tc1"
    mock_tc.function.name = tool_name
    mock_tc.function.arguments = json.dumps(arguments) if isinstance(arguments, dict) else arguments
    mock_msg = MagicMock()
    mock_msg.tool_calls = [mock_tc]
    mock_msg.content = None
    mock_resp = MagicMock()
    mock_resp.choices = [MagicMock(message=mock_msg)]
    mock_resp.usage = MagicMock(total_tokens=10, prompt_tokens=5, completion_tokens=5)
    return mock_resp


def _mock_cache():
    mock_cache_inst = MagicMock()
    mock_cache_inst.lookup = AsyncMock(return_value=None)
    mock_cache_inst.store = AsyncMock()
    return mock_cache_inst


def _history(role, content):
    return {"role": role, "content": content}


class TestOrchestratorMultiTurn:
    """orchestrator 多轮对话 RAG 拦截测试。"""

    @pytest.mark.asyncio
    async def test_search_knowledge_base_rewritten_with_history(self, backend_factory):
        """AC-1: search_knowledge_base 被拦截,query 被 history 改写。"""
        backend = await backend_factory()
        orch = AgentOrchestrator(backend)
        history = [
            _history("user", "iPhone 15 多少钱"),
            _history("assistant", "iPhone 15 售价 5999 元"),
        ]

        # 第一次 LLM 调用返回 tool_call,第二次返回最终答案(无 tool_call)
        mock_tool_response = _mock_llm_response_with_tool_call(
            "search_knowledge_base", {"query": "那个还包邮吗"}
        )
        mock_final_response = MagicMock()
        mock_final_msg = MagicMock()
        mock_final_msg.tool_calls = None
        mock_final_msg.content = "iPhone 15 包邮"
        mock_final_response.choices = [MagicMock(message=mock_final_msg)]
        mock_final_response.usage = MagicMock(total_tokens=10, prompt_tokens=5, completion_tokens=5)

        responses = [mock_tool_response, mock_final_response]

        captured_args = {}
        async def fake_execute(tool_name, arguments, user_id):
            captured_args["tool_name"] = tool_name
            captured_args["query"] = arguments.get("query")
            return {"chunks": [], "answer": "mock"}
        orch._dispatcher.execute = fake_execute

        # mock LLM create (而非 asyncio.to_thread,避免与 rewrite_with_context 的 to_thread 冲突)
        call_count = [0]
        def fake_create(*args, **kwargs):
            result = responses[call_count[0]]
            call_count[0] += 1
            return result

        with patch("app.agent.orchestrator.rewrite_with_context", return_value="iPhone 15 还包邮吗") as mock_rw, \
             patch("app.agent.orchestrator.assess_emotion", return_value={"emotion":"neutral","urgency":"low","escalate_now":False,"reason":"普通"}), \
             patch("app.agent.orchestrator.route_model", return_value=("deepseek-chat", "short")), \
             patch("app.agent.orchestrator.get_cache", return_value=_mock_cache()), \
             patch.object(orch._client.chat.completions, "create", side_effect=fake_create):
            events = []
            async for ev in orch.stream_chat("那个还包邮吗", user_id="userA", session_id="s1", history=history):
                events.append(ev)

        mock_rw.assert_called_once_with("那个还包邮吗", history)
        assert captured_args["query"] == "iPhone 15 还包邮吗"

    @pytest.mark.asyncio
    async def test_no_history_no_rewrite(self, backend_factory):
        """AC-2: 无 history 时不触发改写(零 LLM 调用)。"""
        backend = await backend_factory()
        orch = AgentOrchestrator(backend)

        mock_response = _mock_llm_response_with_tool_call(
            "search_knowledge_base", {"query": "退款流程"}
        )

        captured_args = {}
        async def fake_execute(tool_name, arguments, user_id):
            captured_args["query"] = arguments.get("query")
            return {"chunks": [], "answer": "mock"}
        orch._dispatcher.execute = fake_execute

        with patch("app.agent.orchestrator.rewrite_with_context") as mock_rw, \
             patch("app.agent.orchestrator.assess_emotion", return_value={"emotion":"neutral","urgency":"low","escalate_now":False,"reason":"普通"}), \
             patch("app.agent.orchestrator.route_model", return_value=("deepseek-chat", "short")), \
             patch("app.agent.orchestrator.get_cache", return_value=_mock_cache()), \
             patch.object(orch._client.chat.completions, "create", return_value=mock_response):
            events = []
            async for ev in orch.stream_chat("退款流程", user_id="userA", session_id="s1", history=None):
                events.append(ev)

        mock_rw.assert_not_called()
        assert captured_args["query"] == "退款流程"

    @pytest.mark.asyncio
    async def test_rewrite_exception_fail_open(self, backend_factory):
        """AC-3: context_rewrite 异常时 fail-open 用原 query。"""
        backend = await backend_factory()
        orch = AgentOrchestrator(backend)
        history = [_history("user", "iPhone 15"), _history("assistant", "5999 元")]

        mock_response = _mock_llm_response_with_tool_call(
            "search_knowledge_base", {"query": "那个包邮吗"}
        )

        captured_args = {}
        async def fake_execute(tool_name, arguments, user_id):
            captured_args["query"] = arguments.get("query")
            return {"chunks": [], "answer": "mock"}
        orch._dispatcher.execute = fake_execute

        # mock LLM create (而非 asyncio.to_thread,让 rewrite_with_context 的异常正常抛出)
        with patch("app.agent.orchestrator.rewrite_with_context", side_effect=Exception("LLM timeout")), \
             patch("app.agent.orchestrator.route_model", return_value=("deepseek-chat", "short")), \
             patch("app.agent.orchestrator.get_cache", return_value=_mock_cache()), \
             patch.object(orch._client.chat.completions, "create", return_value=mock_response):
            events = []
            async for ev in orch.stream_chat("那个包邮吗", user_id="userA", session_id="s1", history=history):
                events.append(ev)

        assert captured_args["query"] == "那个包邮吗"

    @pytest.mark.asyncio
    async def test_other_tools_not_intercepted(self, backend_factory):
        """AC-9: 其他工具(query_order)不被拦截,参数原样透传。"""
        backend = await backend_factory()
        orch = AgentOrchestrator(backend)
        history = [_history("user", "查订单"), _history("assistant", "订单号是 SF20250801001")]

        mock_response = _mock_llm_response_with_tool_call(
            "query_order", {"order_id": "SF20250801001"}
        )

        captured_args = {}
        async def fake_execute(tool_name, arguments, user_id):
            captured_args["tool_name"] = tool_name
            captured_args["order_id"] = arguments.get("order_id")
            return {"order": "mock"}
        orch._dispatcher.execute = fake_execute

        with patch("app.agent.orchestrator.rewrite_with_context") as mock_rw, \
             patch("app.agent.orchestrator.assess_emotion", return_value={"emotion":"neutral","urgency":"low","escalate_now":False,"reason":"普通"}), \
             patch("app.agent.orchestrator.route_model", return_value=("deepseek-chat", "short")), \
             patch("app.agent.orchestrator.get_cache", return_value=_mock_cache()), \
             patch.object(orch._client.chat.completions, "create", return_value=mock_response):
            events = []
            async for ev in orch.stream_chat("查订单", user_id="userA", session_id="s1", history=history):
                events.append(ev)

        mock_rw.assert_not_called()
        assert captured_args["order_id"] == "SF20250801001"
