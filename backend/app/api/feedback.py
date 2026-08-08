"""用户反馈端点 — 记录满意度评分和评语。

POST /api/feedback
  请求体: {"message_id": 1, "session_id": "xxx", "rating": 5, "comment": "回答很准确"}

设计考虑：
  - 反馈是独立的 POST，不嵌入聊天流（解耦）
  - 前端在收到 assistant 消息后，展示评分按钮，用户点击后发反馈
  - rating <= 2 的反馈在 Phase 4 会自动记入 Bad KB（坏向量库）
  - 反馈支持更新（同一 message_id 多次提交以最后一次为准）

为什么不做 PUT /api/feedback/{id}？
  - 前端不一定知道 feedback_id（可能页面刷新后丢失）
  - 用 message_id 作为逻辑键，POST 幂等更简单
"""
import logging
from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.api.deps import get_db
from app.api.schemas import FeedbackRequest, FeedbackResponse
from app.models.database import Message, ConversationFeedback
from app.services import conversation as conv_service

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api", tags=["feedback"])


@router.post("/feedback", response_model=FeedbackResponse, status_code=201)
async def submit_feedback(req: FeedbackRequest, db: AsyncSession = Depends(get_db)):
    """提交反馈。

    如果同一 message_id 已有反馈，则更新（以最后一次为准）。
    """
    # 验证消息存在
    result = await db.execute(
        select(Message).where(Message.id == req.message_id)
    )
    msg = result.scalar_one_or_none()
    if not msg:
        raise HTTPException(status_code=404, detail=f"消息不存在: {req.message_id}")

    # 验证 session_id 匹配（防止跨会话乱提交）
    if msg.session_id != req.session_id:
        raise HTTPException(status_code=400, detail="session_id 与消息不匹配")

    # 检查是否已有反馈（有则更新）
    result = await db.execute(
        select(ConversationFeedback).where(
            ConversationFeedback.message_id == req.message_id
        )
    )
    existing = result.scalar_one_or_none()

    if existing:
        existing.rating = req.rating
        existing.comment = req.comment
        await db.commit()
        await db.refresh(existing)
        logger.info(f"反馈更新: message_id={req.message_id}, rating={req.rating}")
        return FeedbackResponse(
            id=existing.id,
            message_id=existing.message_id,
            rating=existing.rating,
            comment=existing.comment,
        )
    else:
        feedback = await conv_service.add_feedback(
            db,
            message_id=req.message_id,
            session_id=req.session_id,
            rating=req.rating,
            comment=req.comment,
        )
        logger.info(f"反馈新增: message_id={req.message_id}, rating={req.rating}")
        return FeedbackResponse(
            id=feedback.id,
            message_id=feedback.message_id,
            rating=feedback.rating,
            comment=feedback.comment,
        )
