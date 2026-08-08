"""SSE 流式聊天端点 — Phase 1-4 的核心。

POST /api/chat
  请求体: {"message": "怎么退款", "session_id": "可选", "tenant_id": "default"}
  响应: text/event-stream (SSE)

SSE 事件流:
  1. session   → 告诉前端会话 ID（首次对话时前端需要知道）
  2. sources   → 检索到的知识库片段（让用户看到引用了什么）
  3. token ×N  → LLM 逐 token 输出（打字机效果）
  4. done      → 完成信号（含 message_id 和 token 用量）
  5. error     → 出错时（如 API key 无效、模型加载失败）

为什么用 StreamingResponse 而不是 FastAPI 的 EventSourceResponse？
  - FastAPI 没有内置 EventSourceResponse（需要 sse-starlette 包）
  - StreamingResponse + 手动拼 "data: ..." 就够了，MVP 不加依赖
  - Phase 2 如果需要重连/心跳，再考虑 sse-starlette

技术细节：
  - SSE 格式：每条消息 "data: {json}\\n\\n"（两个换行结尾）
  - X-Accel-Buffering: no 防止 nginx/uvicorn 缓冲 SSE 流
  - DB session 在流式响应中需要手动管理（不能用 Depends，因为
    StreamingResponse 发送后 Depends 的清理会先执行，导致 session 关闭）
"""
import os
import json
import asyncio
import logging
from fastapi import APIRouter, HTTPException
from fastapi.responses import StreamingResponse
from sqlalchemy.ext.asyncio import AsyncSession

from app.api.schemas import ChatRequest
from app.models.database import engine, Message
from app.cost.models import CostRecord  # plan/cost-observability Phase 3
from app.observability.phoenix_client import flush_phoenix
from app.rag.pipeline import get_pipeline
from app.agent.orchestrator import AgentOrchestrator
from app.business.backend import MockBackend
from app.models.database import engine as conv_engine
from sqlalchemy.ext.asyncio import create_async_engine, AsyncSession
from sqlalchemy.orm import sessionmaker
from app.services import conversation as conv_service

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api", tags=["chat"])

# ── Agent 业务后端单例 ─────────────────────────────────
# WHY: 业务 DB 独立于会话 DB（conversations.db），用单独的 SQLite 文件。
# seed_mock_data.py 灌入数据后，这里启动时加载。
import os as _os
_BUSINESS_DB_PATH = _os.getenv("BUSINESS_DB_PATH", "sqlite+aiosqlite:///./data/business.db")
_business_engine = create_async_engine(_BUSINESS_DB_PATH, echo=False)
_business_session_factory = sessionmaker(_business_engine, class_=AsyncSession, expire_on_commit=False)

# 沙箱环境 reset business.db journal_mode（business.db 可能被历史 WAL 设置污染）
# 用 sync sqlite3 直接 PRAGMA，避免 async engine 启动时序问题
import sqlite3 as _sqlite3
_biz_db_file = _BUSINESS_DB_PATH.replace("sqlite+aiosqlite:///", "").replace("sqlite:///", "")
if _biz_db_file.startswith("./"):
    _biz_db_file = _os.path.join(_os.getcwd(), _biz_db_file)
try:
    _biz_conn = _sqlite3.connect(_biz_db_file)
    _biz_conn.execute(f"PRAGMA journal_mode={_os.getenv('SQLITE_JOURNAL_MODE', 'WAL')}")
    _biz_conn.close()
except Exception as _e:
    logger.warning(f"reset business.db journal_mode 失败: {_e}")

_mock_backend = MockBackend(_business_session_factory)
_agent_orchestrator = AgentOrchestrator(backend=_mock_backend)


def _sse_event(event_type: str, data: dict) -> str:
    """格式化一条 SSE 事件。

    SSE 协议：每条消息以 "data: <payload>\\n\\n" 结尾。
    浏览器 EventSource API 会自动解析。

    为什么不设 event: 字段？
      - 用 JSON 里的 type 字段区分事件类型更灵活
      - EventSource 的 event 字段需要前端注册多个事件监听器，麻烦
      - 统一用 data 里的 type，前端只监听 message 事件就行
    """
    payload = json.dumps({"type": event_type, **data}, ensure_ascii=False)
    return f"data: {payload}\n\n"


def _calc_confidence(sources):
    """计算综合置信度：top-1 rerank_score 归一化分 × 70% + top-1/top-2 相对差距 × 30%。

    为什么这样设计？
      - 单看 top-1 rerank 分：漏掉了"候选之间差距"这个信号——所有都 0.5 时
        显然没单一候选 0.9 时自信。
      - top-1/top-2 相对差距：差距越大，说明 rerank 越确信，越自信。
      - 70/30 权重：让"绝对相关度"为主，"区分度"为辅（用户更关心"答得对不对"）。
    """
    if not sources:
        return None
    # 优先用 rerank_score（已是 0-1 归一化），否则退回向量分
    scores = []
    for s in sources:
        r = s.get("rerank_score")
        scores.append(float(r) if r is not None else float(s.get("score", 0)))
    if not scores:
        return None
    top1 = scores[0]
    top2 = scores[1] if len(scores) > 1 else 0.0
    gap = max(0.0, top1 - top2)  # 差距，0~1
    conf = 0.7 * top1 + 0.3 * gap
    return round(min(1.0, conf), 4)


@router.post("/chat")
async def chat(req: ChatRequest):
    """流式聊天端点。

    流程：
      1. 创建/获取会话
      2. 存用户消息到 DB
      3. 加载对话历史（最近 5 轮）
      4. 调用 RAG 管道流式生成
      5. 逐事件 yield SSE
      6. 流式结束后存 assistant 消息到 DB
    """
    # ── Step 1: 创建或获取会话 ──
    # 手动创建 DB session（不用 Depends，原因见模块 docstring）
    async with AsyncSession(engine) as db:
        if req.session_id:
            # 继续已有会话
            session = await conv_service.get_session(db, req.session_id)
            if not session:
                raise HTTPException(status_code=404, detail=f"会话不存在: {req.session_id}")
            if session.status == "closed":
                raise HTTPException(status_code=400, detail="会话已关闭，请创建新会话")
        else:
            # 首次对话，创建新会话
            session = await conv_service.create_session(db, tenant_id=req.tenant_id)

        session_id = session.session_id

        # ── Step 2: 存用户消息 ──
        user_msg = await conv_service.add_message(
            db, session_id=session_id, role="user", content=req.message
        )
        # 在 session 关闭前取出 id：AsyncSession 默认 expire_on_commit=True，
        # 关闭后 user_msg.id 会失效，断连清理孤儿消息时需要可靠的 id（B6）。
        user_msg_id = user_msg.id

        # ── Step 3: 加载对话历史 ──
        # 取最近 5 轮（不含当前这条 user 消息，因为 pipeline 会自动把 query 加到末尾）
        history = await conv_service.get_conversation_history(db, session_id, max_turns=5)
        # 去掉最后一条（刚存的 user 消息），因为 pipeline.stream_query 会把 req.message 作为 query 传入
        if history and history[-1]["role"] == "user" and history[-1]["content"] == req.message:
            history = history[:-1]

    # DB session 在这里关闭了（async with 退出）
    # 后续流式生成不需要 DB，直到流结束后再开一个新 session 存 assistant 消息

    # ── Step 4: 流式生成 ──
    pipeline = get_pipeline()

    async def event_stream():
        """SSE 事件生成器。

        这是一个 async generator，StreamingResponse 会逐条发送。
        """
        # 先发 session_id（前端需要知道会话 ID 来维护状态）
        yield _sse_event("session", {"session_id": session_id})

        full_answer = ""
        sources_data = None
        usage_data = None
        intent_info = None
        answered = False  # 是否已成功送达 done（B6：断连时据此判断是否清理孤儿 user 消息）

        try:
            async for event in _agent_orchestrator.stream_chat(
                message=req.message, user_id=req.user_id, session_id=session_id, history=history
            ):
                event_type = event.get("type")

                if event_type == "tool_call":
                    # Agent function calling: LLM 决定调工具，透传给前端渲染过程卡片
                    yield _sse_event("tool_call", {"data": event.get("data", {})})

                elif event_type == "tool_result":
                    # 工具执行结果，透传给前端
                    yield _sse_event("tool_result", {"data": event.get("data", {})})

                elif event_type == "sources":
                    sources_data = event.get("data", [])
                    yield _sse_event("sources", {"data": sources_data})

                elif event_type == "token":
                    token = event.get("data", "")
                    full_answer += token
                    yield _sse_event("token", {"data": token})

                elif event_type == "error":
                    # pipeline 主动上报的错误（如 B3：LLM 生成失败）：转发给前端。
                    # 此时尚未 done（assistant 消息未存），前端会展示错误态让用户重试。
                    yield _sse_event("error", {"message": event.get("message", "生成失败")})
                    return

                elif event_type == "done":
                    done_data = event.get("data", {})
                    usage_data = done_data.get("usage", {})
                    ttft_ms_val = done_data.get("ttft_ms", 0)  # ttft_ms 在 done 事件 data 内
                    answered = True  # 标记已成功送达（B6：断连时不清理 user 消息）
                    # 透传缓存命中标记：pipeline 在 done 事件里塞了 "cached"（命中 True / 未命中 False），
                    # 前端据此展示"⚡ 缓存命中"徽标。默认 False 兼容历史行为。
                    cached = done_data.get("cached", False)
                    # ── Step 6: 存 assistant 消息到 DB ──
                    # 流式结束后，开新 DB session 存消息（含 Phase 3 intent/escalated）
                    confidence_val = _calc_confidence(sources_data)
                    try:
                        async with AsyncSession(engine) as db:
                            assistant_msg = await conv_service.add_message(
                                db,
                                session_id=session_id,
                                role="assistant",
                                content=full_answer,
                                sources=sources_data,
                                confidence=confidence_val,
                                intent=intent_info.get("intent") if intent_info else None,
                                escalated=bool(intent_info.get("escalated")) if intent_info else False,
                            )
                    except Exception as e:
                        assistant_msg = None
                        logger.error(f"保存 assistant 消息失败: {e}")

                    # plan/cost-observability Phase 3: 写 CostRecord (AC-2/AC-10)
                    # 复用同一 DB session，与 assistant 消息同事务
                    try:
                        async with AsyncSession(engine) as cost_db:
                            cost_record = CostRecord(
                                session_id=session_id,
                                user_id=req.user_id,
                                message_id=assistant_msg.id if assistant_msg else None,
                                intent=intent_info.get("intent") if intent_info else None,
                                route_signal=usage_data.get("route_signal", "unknown"),
                                model_used=usage_data.get("model_used", "unknown"),
                                prompt_tokens=usage_data.get("prompt_tokens", 0),
                                completion_tokens=usage_data.get("completion_tokens", 0),
                                total_tokens=usage_data.get("total_tokens", 0),
                                ttft_ms=ttft_ms_val,
                                cached=bool(usage_data.get("cached", False)),
                            )
                            cost_db.add(cost_record)
                            await cost_db.commit()
                    except Exception as cost_err:
                        logger.warning(f"写 CostRecord 失败（不阻塞业务）: {cost_err}")

                    # Phase 3-B 转人工提示：done 事件已有 escalated 布尔字段，
                    # 这里补一段明确的提示文案（escalated_message），前端可直接展示
                    # 在转人工卡片上。仅记录+提示，不接任何外部工单/坐席系统。
                    is_escalated = bool(intent_info.get("escalated")) if intent_info else False
                    done_payload = {
                        "usage": usage_data,
                        "answer_length": len(full_answer),
                        "intent": intent_info,
                        "escalated": is_escalated,
                        "cached": cached,
                        "message_id": assistant_msg.id if assistant_msg is not None else None,
                        "confidence": confidence_val,
                    }
                    if is_escalated:
                        done_payload["escalated_message"] = (
                            "正在为您转接人工客服，请稍候。本次对话已记录并标记为待人工跟进。"
                        )
                    yield _sse_event("done", done_payload)

            # ── Step 7: 导出本轮 trace 到 Phoenix ──
            # 走到这里说明 stream_query 已完全耗尽——OpenInference instrumentor 正是在
            # 流迭代器耗尽的那一刻才 end() LLM span，所以这是最早能安全 flush 的时机。
            # 放线程池执行：force_flush 是阻塞调用，直接 await 会卡住 event loop。
            # 注意：语义缓存命中时本轮压根没有 LLM 调用，自然没有 span 可导出（属正常现象）。
            await asyncio.to_thread(flush_phoenix)

        except asyncio.CancelledError:
            # ── B6 修复：客户端断开连接（Starlette 取消本生成器，抛出 CancelledError）──
            # CancelledError 是 BaseException 子类，不会被下方 `except Exception` 捕获，
            # 必须单独处理，否则：① 意图分类等已结束的 span 永不 flush（trace 丢失）
            #                  ② DB 已存 user 消息却无 assistant（孤儿消息）
            #                  ③ LLM 后台线程白跑（已无法避免，但至少不丢 trace）。
            logger.info(f"客户端断开连接，终止流式响应 session={session_id} answered={answered}")
            # 断连时刻本任务处于「被取消态」，handler 内的后续 await 可能被再次取消
            # （CancelledError 具传染性，且不被 except Exception 捕获，会穿透导致清理半途夭折）。
            # 因此把「flush trace + 清理孤儿」派发成独立后台任务，脱离取消上下文跑完。
            asyncio.create_task(
                _after_disconnect(user_msg_id, answered),
                name="after-disconnect-cleanup",
            )
            # 不 re-raise：连接已断开，向上抛只会触发框架的取消噪音日志
            return

        except Exception as e:
            logger.error(f"流式生成失败: {e}", exc_info=True)
            # 失败路径同样 flush：已结束的 span（如意图分类）不该因异常而丢失
            try:
                await asyncio.to_thread(flush_phoenix)
            except Exception:
                pass
            yield _sse_event("error", {"message": f"生成失败: {str(e)}"})

    # 返回 SSE 流
    # X-Accel-Buffering: no → 防止 nginx 缓冲（否则流式效果失效）
    # Cache-Control: no-cache → 浏览器不缓存 SSE 响应
    return StreamingResponse(
        event_stream(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
            "Connection": "keep-alive",
        },
    )


async def _after_disconnect(user_msg_id: int, answered: bool):
    """断连后清理（B6）：独立后台任务，脱离取消上下文跑完。

    1) 尽力导出已产生的 trace（不丢失意图分类等已结束的 span）
    2) 若尚未成功送达 done（assistant 消息未存），删除孤儿 user 消息
    """
    # 1) 尽力导出 trace（best-effort，失败忽略）
    try:
        await asyncio.to_thread(flush_phoenix)
    except Exception:
        pass
    # 2) 清理孤儿 user 消息（仅当本轮未成功送达 done）
    if not answered and user_msg_id is not None:
        try:
            async with AsyncSession(engine) as db:
                orphan = await db.get(Message, user_msg_id)
                if orphan:
                    await db.delete(orphan)
                    await db.commit()
        except Exception as e:
            logger.warning(f"清理孤儿 user 消息失败（忽略）: {e}")
