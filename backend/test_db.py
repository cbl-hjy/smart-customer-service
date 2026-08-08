"""验证数据库层是否正常工作。"""
import asyncio
import uuid
from app.models.database import init_db, get_session, Session, Message, ConversationFeedback
from sqlmodel import select


async def main():
    # 1. 初始化数据库
    await init_db()
    print("✅ 数据库表创建成功")

    # 2. 插入一条会话
    session_id = str(uuid.uuid4())
    async for session in get_session():
        # 创建会话
        new_session = Session(session_id=session_id, tenant_id="merchant_001")
        session.add(new_session)

        # 创建两条消息
        msg1 = Message(session_id=session_id, role="user", content="商品坏了怎么退款？")
        msg2 = Message(session_id=session_id, role="assistant", content="7天内可申请退款...", confidence=0.92, intent="refund")
        session.add(msg1)
        session.add(msg2)

        # 创建反馈
        feedback = ConversationFeedback(message_id=1, session_id=session_id, rating=5, comment="回答很详细")
        session.add(feedback)

        await session.commit()
        print(f"✅ 插入会话: {session_id}")
        print(f"✅ 插入 2 条消息 + 1 条反馈")

        # 3. 查询验证
        result = await session.execute(select(Message).where(Message.session_id == session_id))
        messages = result.scalars().all()
        print(f"✅ 查询到 {len(messages)} 条消息:")
        for msg in messages:
            print(f"   [{msg.role}] {msg.content[:30]}... (confidence={msg.confidence})")


if __name__ == "__main__":
    asyncio.run(main())
