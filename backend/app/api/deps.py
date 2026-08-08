"""依赖注入 — FastAPI Depends() 用的共享依赖。

为什么单独放一个文件？
  - 数据库 session 获取是跨端点共享的逻辑
  - RAG 管道单例获取也是共享的
  - 集中管理避免循环 import
"""
from typing import AsyncGenerator

from sqlalchemy.ext.asyncio import AsyncSession
from app.models.database import engine


async def get_db() -> AsyncGenerator[AsyncSession, None]:
    """获取异步数据库 session（FastAPI Depends 用）。

    每个请求创建一个独立 session，请求结束自动关闭。
    异常时自动回滚。
    """
    async with AsyncSession(engine) as session:
        try:
            yield session
            await session.commit()
        except Exception:
            await session.rollback()
            raise
