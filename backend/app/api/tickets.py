"""工单 API 端点 — 用户侧查询 + 客服侧状态流转。

Source: plan/ticket-system step 8-10
AC-6: GET /api/tickets 返回当前用户工单列表（user_id 隔离）
AC-7: GET /api/tickets/{id} 返回详情含 effective_priority
AC-8: POST /progress、/resolve、/close 正确推进状态机
"""
import logging

from fastapi import APIRouter, Query, HTTPException

from app.business.backend import MockBackend
# P1 修复：复用 chat.py 的 _mock_backend 单例，避免双 engine 跨连接可见性问题
# （transfer_to_human 走 orchestrator→chat.py backend 创建工单，
#  tickets API 走同一 backend 查询，保证连接可见性一致）
from app.api.chat import _mock_backend

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/tickets", tags=["tickets"])


async def get_backend() -> MockBackend:
    """依赖注入：返回 chat.py 的 MockBackend 单例。

    测试时可 monkeypatch 替换为内存 backend。
    """
    return _mock_backend


@router.get("")
async def list_tickets(
    user_id: str = Query(..., description="用户 ID（多租户隔离红线）"),
):
    """AC-6: 获取当前用户的工单列表（按 user_id 过滤）。

    user A 看不到 user B 的工单（安全红线）。
    """
    backend = await get_backend()
    tickets = await backend.query_tickets(user_id=user_id)
    return {"tickets": tickets}


@router.get("/{ticket_id}")
async def get_ticket(
    ticket_id: str,
    user_id: str = Query(..., description="用户 ID（多租户隔离红线）"),
):
    """AC-7: 获取工单详情（含 effective_priority）。

    按 user_id 隔离：用户只能查自己的工单。
    """
    backend = await get_backend()
    ticket = await backend.get_ticket(ticket_id=ticket_id, user_id=user_id)
    if ticket is None:
        raise HTTPException(status_code=404, detail=f"工单不存在或无权访问: {ticket_id}")
    return ticket


@router.post("/{ticket_id}/progress")
async def progress_ticket(ticket_id: str):
    """AC-8: 客服接单（open -> in_progress）。

    客服侧 API，不验 user_id（demo 阶段无鉴权，生产环境加 admin token）。
    """
    backend = await get_backend()
    try:
        result = await backend.progress_ticket(ticket_id=ticket_id)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    if result is None:
        raise HTTPException(status_code=404, detail=f"工单不存在: {ticket_id}")
    return result


@router.post("/{ticket_id}/resolve")
async def resolve_ticket(ticket_id: str):
    """AC-8: 客服解决（in_progress -> resolved）。"""
    backend = await get_backend()
    try:
        result = await backend.resolve_ticket(ticket_id=ticket_id)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    if result is None:
        raise HTTPException(status_code=404, detail=f"工单不存在: {ticket_id}")
    return result


@router.post("/{ticket_id}/close")
async def close_ticket(ticket_id: str):
    """AC-8: 关闭工单（resolved -> closed）。"""
    backend = await get_backend()
    try:
        result = await backend.close_ticket(ticket_id=ticket_id)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    if result is None:
        raise HTTPException(status_code=404, detail=f"工单不存在: {ticket_id}")
    return result
