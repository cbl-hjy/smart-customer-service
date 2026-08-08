"""语义缓存管理端点 — 便于观测与验证缓存收益。

GET  /api/cache/stats  → 缓存条目数 + 累计命中数（量化省了多少次 LLM 调用）
POST /api/cache/clear  → 清空缓存（验证脚本第一步用它重置状态）

为什么单独一个 router？
  - 缓存是「运维/验证」层面的能力，和 chat/sessions/feedback 业务路由解耦，
    便于单独开关、单独鉴权（后续可加 admin token）。
  - prefix="/api" 与现有 router 风格一致（chat/sessions/feedback 都是 /api 前缀）。
"""
from fastapi import APIRouter

from app.rag.cache import get_cache

router = APIRouter(prefix="/api", tags=["cache"])


@router.get("/cache/stats")
async def cache_stats():
    """返回语义缓存统计：{size: 条目数, total_hits: 累计命中数}。

    用于验证缓存是否生效：重复提问后 total_hits 应增长，size 应随不同问题累积。
    """
    return await get_cache().stats()


@router.post("/cache/clear")
async def cache_clear():
    """清空语义缓存（SQLite 全表 + 内存索引）。

    验证脚本第一步调用，确保每次跑验证都从干净状态开始，结论可复现。
    """
    await get_cache().clear()
    return {"cleared": True}
