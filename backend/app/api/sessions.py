"""会话管理端点 — CRUD 会话 + 获取消息历史。

RESTful 设计：
  POST   /api/sessions              创建会话
  GET    /api/sessions              列出会话
  GET    /api/sessions/{id}         获取会话详情
  GET    /api/sessions/{id}/messages  获取消息历史
  DELETE /api/sessions/{id}         关闭会话（软删除，不真删）

为什么 DELETE 是软删除（改状态）而不是真删？
  - 对话历史有审计价值（Phase 4 的 Bad KB 需要分析失败案例）
  - 用户可能误操作，软删除可恢复
  - Phase 5 的管理后台需要统计历史数据
"""
import logging
from typing import List
from fastapi import APIRouter, Depends, HTTPException, Query
from sqlalchemy.ext.asyncio import AsyncSession

from app.api.deps import get_db
from app.api.schemas import (
    SessionCreateRequest,
    SessionResponse,
    MessageResponse,
)
from app.services import conversation as conv_service

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/sessions", tags=["sessions"])


def _to_session_response(session) -> SessionResponse:
    """DB 模型 → API 响应模型。"""
    return SessionResponse(
        session_id=session.session_id,
        tenant_id=session.tenant_id,
        status=session.status,
        message_count=session.message_count,
        created_at=session.created_at,
        updated_at=session.updated_at,
    )


@router.post("", response_model=SessionResponse, status_code=201)
async def create_session(req: SessionCreateRequest, db: AsyncSession = Depends(get_db)):
    """创建新会话。"""
    session = await conv_service.create_session(db, tenant_id=req.tenant_id)
    return _to_session_response(session)


@router.get("", response_model=List[SessionResponse])
async def list_sessions(
    tenant_id: str = Query(None, description="按租户过滤"),
    limit: int = Query(50, ge=1, le=200, description="返回数量"),
    offset: int = Query(0, ge=0, description="偏移量（分页用）"),
    db: AsyncSession = Depends(get_db),
):
    """列出会话（按更新时间倒序）。"""
    sessions = await conv_service.list_sessions(db, tenant_id=tenant_id, limit=limit, offset=offset)
    return [_to_session_response(s) for s in sessions]


@router.get("/{session_id}", response_model=SessionResponse)
async def get_session(session_id: str, db: AsyncSession = Depends(get_db)):
    """获取会话详情。"""
    session = await conv_service.get_session(db, session_id)
    if not session:
        raise HTTPException(status_code=404, detail=f"会话不存在: {session_id}")
    return _to_session_response(session)


@router.get("/{session_id}/messages", response_model=List[MessageResponse])
async def get_messages(
    session_id: str,
    limit: int = Query(100, ge=1, le=500, description="返回数量"),
    db: AsyncSession = Depends(get_db),
):
    """获取会话的消息历史（按时间正序）。"""
    # 先检查会话是否存在
    session = await conv_service.get_session(db, session_id)
    if not session:
        raise HTTPException(status_code=404, detail=f"会话不存在: {session_id}")

    messages = await conv_service.get_messages(db, session_id, limit=limit)

    return [
        MessageResponse(
            id=msg.id,
            session_id=msg.session_id,
            role=msg.role,
            content=msg.content,
            created_at=msg.created_at,
            sources=conv_service.parse_message_sources(msg),
            confidence=msg.confidence,
            intent=msg.intent,
            escalated=msg.escalated,
        )
        for msg in messages
    ]


@router.delete("/{session_id}", response_model=SessionResponse)
async def close_session(session_id: str, db: AsyncSession = Depends(get_db)):
    """关闭会话（状态改为 closed，不删除数据）。"""
    session = await conv_service.get_session(db, session_id)
    if not session:
        raise HTTPException(status_code=404, detail=f"会话不存在: {session_id}")

    closed = await conv_service.close_session(db, session_id)
    return _to_session_response(closed)
