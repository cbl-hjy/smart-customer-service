"""Pydantic 请求/响应模型 — API 层的数据契约。

为什么需要单独的 schemas 文件？
  - FastAPI 用 Pydantic 做请求体验证 + 响应序列化
  - 和数据库模型（SQLModel）分开：DB 模型是"怎么存"，API 模型是"怎么传"
  - 例如 DB 的 Message 有 sources(JSON string)，API 返回时需要解析成结构化对象
  - 分离后改 DB 结构不影响 API 契约，反之亦然

设计原则：
  - 请求模型用后缀 Request（ChatRequest, FeedbackRequest）
  - 响应模型用后缀 Response（SessionResponse, MessageResponse）
  - 可选字段用 Optional + default=None，不 required 的参数都给默认值
"""
from datetime import datetime
from typing import Optional, List, Any
from pydantic import BaseModel, Field


# ── 请求模型 ──────────────────────────────────────────────

class ChatRequest(BaseModel):
    """聊天请求。

    session_id 可选：不传则创建新会话（首次对话场景）。
    传了则继续已有会话（多轮对话场景）。
    """
    message: str = Field(..., min_length=1, max_length=2000, description="用户消息")
    session_id: Optional[str] = Field(None, description="会话 ID，不传则创建新会话")
    tenant_id: str = Field("default", description="租户 ID（多租户隔离用，MVP 默认 default）")
    user_id: str = Field("userA", description="用户 ID（Agent 多租户隔离红线：工具层按此过滤订单/物流/退款）")


class SessionCreateRequest(BaseModel):
    """创建会话请求。"""
    tenant_id: str = Field("default", description="租户 ID")


class FeedbackRequest(BaseModel):
    """用户反馈请求。

    rating 1-5 星：
      1-2 = 不满意（会记入 Bad KB，Phase 4 用）
      3   = 一般
      4-5 = 满意
    """
    message_id: int = Field(..., description="要评价的消息 ID")
    session_id: str = Field(..., description="会话 ID（冗余，方便按会话聚合统计）")
    rating: int = Field(..., ge=1, le=5, description="满意度 1-5 星")
    comment: Optional[str] = Field(None, max_length=500, description="用户评语（可选）")


# ── 响应模型 ──────────────────────────────────────────────

class SessionResponse(BaseModel):
    """会话信息。"""
    session_id: str
    tenant_id: str
    status: str
    message_count: int
    created_at: datetime
    updated_at: datetime


class SourceInfo(BaseModel):
    """检索来源信息（每条引用的知识库片段）。"""
    source: str = Field(..., description="来源文件名")
    score: float = Field(..., description="相似度分数 0-1")
    preview: str = Field(..., description="内容预览（前 100 字）")


class MessageResponse(BaseModel):
    """消息信息。"""
    id: int
    session_id: str
    role: str
    content: str
    created_at: datetime
    sources: Optional[List[Any]] = Field(None, description="检索来源（仅 assistant 消息）")
    confidence: Optional[float] = None
    intent: Optional[str] = None
    escalated: bool = False


class FeedbackResponse(BaseModel):
    """反馈提交结果。"""
    id: int
    message_id: int
    rating: int
    comment: Optional[str] = None


class HealthResponse(BaseModel):
    """健康检查（含知识库状态）。"""
    status: str = "healthy"
    knowledge_base_count: int = 0
    model_loaded: bool = False


class ErrorResponse(BaseModel):
    """错误响应。"""
    detail: str
    error_code: Optional[str] = None
