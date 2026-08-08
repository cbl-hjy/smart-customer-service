"""成本查询端点 — 按 session/intent/model 聚合统计。

Source: plan/cost-observability Phase 3 step 12
AC-7: GET /api/cost/summary?group_by=model 返回按模型聚合统计
"""
import logging
from typing import List, Optional
from datetime import datetime

from fastapi import APIRouter, Query
from sqlalchemy import select, func, case, cast, Date

from app.models.database import engine
from app.cost.models import CostRecord
from sqlalchemy.ext.asyncio import AsyncSession as SAAsyncSession

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/cost", tags=["cost"])

# 支持的聚合维度
_GROUP_COLUMNS = {
    "session": CostRecord.session_id,
    "model": CostRecord.model_used,
    "intent": CostRecord.intent,
    "route": CostRecord.route_signal,
    "user": CostRecord.user_id,
}


@router.get("/summary")
async def cost_summary(
    group_by: str = Query("model", description="聚合维度: session/model/intent/route/user"),
    since: Optional[str] = Query(None, description="起始日期 YYYY-MM-DD"),
):
    """按指定维度聚合成本统计。

    返回格式:
    {
        "group_by": "model",
        "groups": [
            {
                "group_key": "deepseek-chat",
                "request_count": 10,
                "total_tokens": 500,
                "prompt_tokens": 400,
                "completion_tokens": 100,
                "cached_count": 2,
                "avg_ttft_ms": 200
            },
            ...
        ]
    }
    """
    if group_by not in _GROUP_COLUMNS:
        return {"error": f"不支持的 group_by: {group_by}, 可选: {list(_GROUP_COLUMNS.keys())}"}

    group_col = _GROUP_COLUMNS[group_by]

    # 构建聚合查询
    stmt = (
        select(
            group_col.label("group_key"),
            func.count(CostRecord.id).label("request_count"),
            func.sum(CostRecord.total_tokens).label("total_tokens"),
            func.sum(CostRecord.prompt_tokens).label("prompt_tokens"),
            func.sum(CostRecord.completion_tokens).label("completion_tokens"),
            func.sum(case((CostRecord.cached == True, 1), else_=0)).label("cached_count"),
            func.avg(CostRecord.ttft_ms).label("avg_ttft_ms"),
        )
        .group_by(group_col)
        .order_by(func.sum(CostRecord.total_tokens).desc())
    )

    # 日期过滤
    if since:
        try:
            since_date = datetime.strptime(since, "%Y-%m-%d").date()
            stmt = stmt.where(cast(CostRecord.created_at, Date) >= since_date)
        except ValueError:
            return {"error": "since 格式应为 YYYY-MM-DD"}

    async with SAAsyncSession(engine) as session:
        result = await session.execute(stmt)
        rows = result.all()

    groups = []
    for row in rows:
        groups.append({
            "group_key": row.group_key,
            "request_count": row.request_count,
            "total_tokens": row.total_tokens or 0,
            "prompt_tokens": row.prompt_tokens or 0,
            "completion_tokens": row.completion_tokens or 0,
            "cached_count": row.cached_count or 0,
            "avg_ttft_ms": int(row.avg_ttft_ms) if row.avg_ttft_ms else 0,
        })

    return {"group_by": group_by, "groups": groups}
