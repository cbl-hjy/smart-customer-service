"""CostRecord 模型 — 成本记录持久化。

Source: plan/cost-observability Phase 1 step 2
AC-2: cost_records 表存在，每轮对话写一条 CostRecord

设计原则:
  - 复用 conversations.db (SQLModel.metadata 共享)
  - 归因维度: session_id / user_id / intent / route_signal / model_used
  - 缓存命中也记一条 (token=0, cached=True) 保证统计完整性 (AC-10)
"""
from datetime import datetime, timezone
from typing import Optional

from sqlmodel import SQLModel, Field


class CostRecord(SQLModel, table=True):
    """成本记录表 — 每轮对话一条（含缓存命中）。

    归因维度: session_id / user_id / intent / route_signal / model_used
    统计字段: prompt_tokens / completion_tokens / total_tokens / ttft_ms
    """

    __tablename__ = "cost_records"

    id: Optional[int] = Field(default=None, primary_key=True)
    session_id: str = Field(index=True)                       # 关联 session
    user_id: str = Field(index=True)                          # 用户隔离
    message_id: Optional[int] = Field(default=None, index=True)  # 关联 message（可空）
    intent: Optional[str] = Field(default=None, index=True)   # 意图（agent 路径未分类时为 None）
    route_signal: str                                          # tool_keyword / long_query / default_small / fail_open
    model_used: str                                            # deepseek-chat / deepseek-reasoner
    prompt_tokens: int = Field(default=0)                     # 输入 token
    completion_tokens: int = Field(default=0)                 # 输出 token
    total_tokens: int = Field(default=0)                      # 总 token
    ttft_ms: int = Field(default=0)                           # 首字延迟（毫秒）
    cached: bool = Field(default=False)                       # 缓存命中标记
    created_at: datetime = Field(
        default_factory=lambda: datetime.now(timezone.utc),
        index=True,
    )
