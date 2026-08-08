"""对话服务层 — 封装数据库 CRUD，供 API 层调用。

为什么需要服务层？
  - API 层（chat.py / sessions.py）只管 HTTP 收发，不该直接写 SQL
  - 服务层隔离数据库逻辑：改 DB 结构不影响 API，反之亦然
  - Phase 3 加意图分类、转人工时，只改服务层，API 路由不用动
  - 集中管理会话生命周期：创建会话 → 存消息 → 更新计数 → 关闭会话

核心函数：
  - create_session()     创建新会话
  - get_session()        获取会话信息
  - list_sessions()      列出会话
  - close_session()      关闭会话
  - add_message()        存一条消息（user 或 assistant）
  - get_messages()       获取会话消息历史
  - get_conversation_history()  获取对话历史（RAG 格式）
  - add_feedback()       存用户反馈
"""
import json
import uuid
from datetime import datetime, timezone
from typing import List, Dict, Any, Optional

from sqlalchemy import select, update, desc
from sqlalchemy.ext.asyncio import AsyncSession

from app.models.database import Session as SessionModel, Message, ConversationFeedback


async def create_session(db: AsyncSession, tenant_id: str = "default") -> SessionModel:
    """创建新会话，返回 session 对象。

    session_id 用 UUID4：全局唯一，不依赖数据库自增 ID，
    前端可以安全地在本地生成临时 ID 再和服务端对齐。
    """
    session = SessionModel(
        session_id=str(uuid.uuid4()),
        tenant_id=tenant_id,
        status="active",
    )
    db.add(session)
    await db.commit()
    await db.refresh(session)
    return session


async def get_session(db: AsyncSession, session_id: str) -> Optional[SessionModel]:
    """按 session_id 查询会话。"""
    result = await db.execute(
        select(SessionModel).where(SessionModel.session_id == session_id)
    )
    return result.scalar_one_or_none()


async def list_sessions(
    db: AsyncSession,
    tenant_id: Optional[str] = None,
    limit: int = 50,
    offset: int = 0,
) -> List[SessionModel]:
    """列出会话（按更新时间倒序）。

    tenant_id 可选过滤：多租户场景下只看自己的会话。
    """
    query = select(SessionModel).order_by(desc(SessionModel.updated_at))
    if tenant_id:
        query = query.where(SessionModel.tenant_id == tenant_id)
    query = query.limit(limit).offset(offset)
    result = await db.execute(query)
    return list(result.scalars().all())


async def close_session(db: AsyncSession, session_id: str) -> Optional[SessionModel]:
    """关闭会话（状态改为 closed）。"""
    await db.execute(
        update(SessionModel)
        .where(SessionModel.session_id == session_id)
        .values(status="closed", updated_at=datetime.now(timezone.utc))
    )
    await db.commit()
    return await get_session(db, session_id)


async def add_message(
    db: AsyncSession,
    session_id: str,
    role: str,
    content: str,
    sources: Optional[List[Dict]] = None,
    confidence: Optional[float] = None,
    intent: Optional[str] = None,
    escalated: bool = False,
) -> Message:
    """存一条消息，并更新会话的消息计数。

    sources 存为 JSON 字符串（SQLite 不支持原生 JSON 数组）。
    读取时需要 json.loads() 反序列化。
    """
    msg = Message(
        session_id=session_id,
        role=role,
        content=content,
        sources=json.dumps(sources, ensure_ascii=False) if sources else None,
        confidence=confidence,
        intent=intent,
        escalated=escalated,
    )
    db.add(msg)

    # 同步更新会话的 message_count 和 updated_at
    session = await get_session(db, session_id)
    if session:
        session.message_count += 1
        session.updated_at = datetime.now(timezone.utc)

    await db.commit()
    await db.refresh(msg)
    return msg


async def get_messages(
    db: AsyncSession,
    session_id: str,
    limit: int = 100,
) -> List[Message]:
    """获取会话消息历史（按时间正序）。

    limit=100：MVP 阶段不做分页，直接返回最近 100 条。
    Phase 3 会加滑动窗口（只取最近 5 轮 = 10 条）。
    """
    result = await db.execute(
        select(Message)
        .where(Message.session_id == session_id)
        .order_by(Message.created_at.asc())
        .limit(limit)
    )
    return list(result.scalars().all())


async def get_conversation_history(
    db: AsyncSession,
    session_id: str,
    max_turns: int = 5,
) -> List[Dict[str, str]]:
    """获取对话历史，格式化为 RAG 管道需要的格式。

    返回 [{"role": "user", "content": "..."}, {"role": "assistant", "content": "..."}, ...]

    max_turns=5：只取最近 5 轮（10 条消息），避免 context 过长。
    为什么 5 轮？DeepSeek context window 64K，但每轮带 RAG 上下文约 3000 tokens，
    5 轮 = 15000 tokens 上下文，加上系统 prompt 和检索结果，总量可控。

    Phase 3 会改为：短期滑动窗口（5 轮）+ 旧轮次摘要。
    """
    # 取最近 max_turns*2 条消息（每轮 = user + assistant）
    result = await db.execute(
        select(Message)
        .where(Message.session_id == session_id)
        .order_by(desc(Message.created_at))
        .limit(max_turns * 2)
    )
    messages = list(result.scalars().all())
    # 反转为正序（旧→新）
    messages.reverse()

    history = []
    for msg in messages:
        # 只传 user 和 assistant 消息，跳过 system
        if msg.role in ("user", "assistant"):
            history.append({"role": msg.role, "content": msg.content})

    return history


async def add_feedback(
    db: AsyncSession,
    message_id: int,
    session_id: str,
    rating: int,
    comment: Optional[str] = None,
) -> ConversationFeedback:
    """存用户反馈。

    Phase 4 会用：
      - rating <= 2 的反馈自动记入 Bad KB（坏向量库）
      - 按会话聚合统计满意度
    """
    feedback = ConversationFeedback(
        message_id=message_id,
        session_id=session_id,
        rating=rating,
        comment=comment,
    )
    db.add(feedback)
    await db.commit()
    await db.refresh(feedback)
    return feedback


def parse_message_sources(msg: Message) -> Optional[List[Dict]]:
    """将 Message 的 sources 字段（JSON 字符串）解析为列表。

    封装在这里是因为 json.loads + 异常处理是通用逻辑，
    API 层不该重复写。
    """
    if not msg.sources:
        return None
    try:
        return json.loads(msg.sources)
    except (json.JSONDecodeError, TypeError):
        return None
