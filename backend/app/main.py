"""FastAPI entry point — Smart Customer Service Agent.

应用启动流程：
  1. 设置 HF 镜像（必须在 RAG import 前）
  2. 创建 FastAPI app + CORS 中间件
  3. 注册路由（chat / sessions / feedback）
  4. lifespan: 启动时初始化数据库表

为什么用 lifespan 而不是 @app.on_event("startup")？
  - on_event 在 FastAPI 0.93+ 已废弃，推荐用 lifespan
  - lifespan 支持启动和清理逻辑写在同一个函数里
"""
# ── HF 镜像设置（必须在 RAG 模块 import 之前）──
# 国内 huggingface.co 被墙，必须走 hf-mirror.com 镜像
# 这个设置必须在任何会触发 huggingface_hub import 的代码之前
import os
os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
os.environ.setdefault("HF_HUB_DOWNLOAD_TIMEOUT", "60")

import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from prometheus_client import make_asgi_app

from app.middleware.auth import APIKeyAuthMiddleware
from app.middleware.metrics import MetricsMiddleware
from app.observability.metrics import *  # noqa: F401,F403 — 确保 metric 对象被注册
from app.models.database import init_db
from app.config import ALERT_EVAL_INTERVAL_SECONDS, ALERT_LOG_PATH, ALERT_WEBHOOK_URL
from app.observability.alerts import AlertEvaluator
from app.observability.phoenix_client import init_phoenix
from app.rag.retrieval import count as kb_count
from app.rag.embedding import get_embedding_model
from app.api.chat import router as chat_router
from app.api.sessions import router as sessions_router
from app.api.feedback import router as feedback_router
from app.api.cache import router as cache_router
from app.api.cost import router as cost_router
from app.api.tickets import router as tickets_router

# 配置日志格式
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(name)s] %(levelname)s: %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """应用生命周期管理。

    启动时：
      - 初始化数据库表（如果不存在则创建）
      - 预加载 embedding 模型（避免第一个请求等待 3-5 秒）
      - 检查知识库是否有数据

    关闭时：
      - 目前无需清理（SQLite 不需要显式关闭连接池）
    """
    logger.info("正在初始化数据库...")
    await init_db()
    logger.info("数据库初始化完成")

    # 初始化 Phoenix 可观测性（OpenInference 自动 instrumentor）
    # 必须在第一次 LLM 调用之前安装；失败仅告警，不影响应用启动。
    init_phoenix()

    # 预加载 embedding 模型
    # 为什么在启动时加载而不是懒加载？
    #   - 懒加载会导致第一个聊天请求等 3-5 秒（模型加载时间）
    #   - 启动时加载，用户发请求时模型已就绪，响应更快
    try:
        logger.info("预加载 embedding 模型...")
        get_embedding_model()
        logger.info("Embedding 模型加载完成")
    except Exception as e:
        logger.warning(f"Embedding 模型预加载失败（首次请求时会重试）: {e}")

    # 检查知识库
    try:
        total = kb_count()
        logger.info(f"知识库状态: {total} 条记录")
    except Exception:
        logger.warning("知识库未初始化，请先运行: python ../scripts/ingest.py")

    logger.info("=== Smart Customer Service Agent 启动完成 ===")

    # 启动告警评估器后台 task
    alert_evaluator = AlertEvaluator(
        log_path=ALERT_LOG_PATH,
        webhook_url=ALERT_WEBHOOK_URL,
        eval_interval=ALERT_EVAL_INTERVAL_SECONDS,
    )
    await alert_evaluator.start()
    logger.info("AlertEvaluator 后台 task 已启动")

    yield  # 应用运行期间

    # 停止告警评估器
    await alert_evaluator.stop()

    logger.info("应用关闭")


app = FastAPI(
    title="Smart Customer Service Agent",
    description="企业级 RAG 智能客服 Agent API",
    version="0.1.0",
    lifespan=lifespan,
)

# API Key 鉴权中间件（保护 /api/cache/* 与 /api/sessions 写删操作）
# 注意注册顺序：Starlette 的 add_middleware 是「后加的在外层」。
# 鉴权必须先于 CORS 注册，使 CORS 位于最外层：
#   1. OPTIONS 预检由 CORS 直接短路应答，不会被鉴权拦死；
#   2. 鉴权的 401 响应经 CORS 补齐跨域头，前端能正确读到 401。
# 环境变量 API_KEY 未设置时该中间件完全放行（开发态默认，见 app/middleware/auth.py）。
app.add_middleware(MetricsMiddleware)
app.add_middleware(APIKeyAuthMiddleware)

# CORS 配置
# 为什么 allow_origins 要同时包含 localhost 和 127.0.0.1？
#   - Vite dev server 默认用 localhost
#   - 但有些环境下 localhost 解析到 IPv6 (::1) 导致连接失败
#   - 同时允许两者确保前端能访问
# 生产部署 / 本地多端口测试时，用 CORS_ORIGINS 环境变量注入额外源（逗号分隔）
_DEFAULT_CORS_ORIGINS = [
    "http://localhost:5173",
    "http://127.0.0.1:5173",
    "http://localhost:3000",
    "http://127.0.0.1:3000",
]
_cors_env = os.getenv("CORS_ORIGINS")
allow_origins = (
    [o.strip() for o in _cors_env.split(",") if o.strip()]
    if _cors_env
    else _DEFAULT_CORS_ORIGINS
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=allow_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# 挂载 Prometheus /metrics 端点
metrics_app = make_asgi_app()
app.mount("/metrics", metrics_app)

# 注册路由
app.include_router(chat_router)
app.include_router(sessions_router)
app.include_router(feedback_router)
app.include_router(cache_router)
app.include_router(cost_router)  # plan/cost-observability Phase 3
app.include_router(tickets_router)  # plan/ticket-system Phase 4


# ── 根路由 ──────────────────────────────────────────────────
@app.get("/")
async def root():
    """根路由 — 返回 API 基本信息。"""
    return {
        "status": "ok",
        "message": "Smart Customer Service Agent API",
        "version": "0.1.0",
        "docs": "/docs",
    }


@app.get("/health")
async def health():
    """健康检查 — 合规格式: {status, checks:{db, model}}, DB 失败返回 503。

    设计要点:
      - DB 检查: SELECT 1 验证连接可用
      - 模型检查: embedding 模型已加载
      - db fail 或 model fail → HTTP 503 + status=unhealthy
      - model loading → HTTP 200 + status=healthy(允许启动中)
    前端/编排(docker-compose healthcheck)据此判断后端就绪。
    """
    from fastapi.responses import JSONResponse
    from sqlalchemy import text
    from sqlalchemy.ext.asyncio import AsyncSession
    from app.models.database import engine as _health_engine

    checks = {}

    # DB 检查
    try:
        async with AsyncSession(_health_engine) as db:
            await db.execute(text("SELECT 1"))
        checks["db"] = "ok"
    except Exception as e:
        logger.warning(f"healthcheck DB 失败: {e}")
        checks["db"] = "fail"

    # 模型检查(loading 视为健康,允许启动中)
    try:
        model, _, _ = get_embedding_model()
        checks["model"] = "ok" if model is not None else "loading"
    except Exception as e:
        logger.warning(f"healthcheck 模型加载失败: {e}")
        checks["model"] = "fail"

    # 判定: db 必须 ok; model 允许 ok 或 loading
    healthy = checks.get("db") == "ok" and checks.get("model") in ("ok", "loading")

    # 兼容前端 HealthResponse: model_loaded / knowledge_base_count
    # （前端 Header 据此显示在线状态 + 知识库条数）
    model_loaded = checks.get("model") == "ok"
    knowledge_base_count = 0
    try:
        from app.rag.retrieval import count as _kb_count
        knowledge_base_count = _kb_count()
    except Exception:
        pass

    return JSONResponse(
        status_code=200 if healthy else 503,
        content={
            "status": "healthy" if healthy else "unhealthy",
            "checks": checks,
            "model_loaded": model_loaded,
            "knowledge_base_count": knowledge_base_count,
        },
    )
