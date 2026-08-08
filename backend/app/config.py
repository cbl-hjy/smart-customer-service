"""Application configuration — loads from .env file."""
import os
from dotenv import load_dotenv

load_dotenv()

# DeepSeek LLM
DEEPSEEK_API_KEY = os.getenv("DEEPSEEK_API_KEY", "")
DEEPSEEK_BASE_URL = os.getenv("DEEPSEEK_BASE_URL", "https://api.deepseek.com/v1")
# 模型名通过 .env 覆盖，生产环境建议显式指定（如 deepseek-v4-flash、deepseek-reasoner）
DEEPSEEK_MODEL = os.getenv("DEEPSEEK_MODEL", "deepseek-chat")

# 成本路由:大小模型配置（plan/cost-observability Phase 2 step 5）
# - 大模型: 复杂问题（工具调用/长查询），更强推理但成本高
# - 小模型: 简单问题，成本低 10x，覆盖 60%+ 场景
DEEPSEEK_LARGE_MODEL = os.getenv("DEEPSEEK_LARGE_MODEL", "deepseek-reasoner")
DEEPSEEK_SMALL_MODEL = os.getenv("DEEPSEEK_SMALL_MODEL", "deepseek-chat")

# ChromaDB (vector store)
CHROMA_DB_PATH = os.getenv("CHROMA_DB_PATH", "./data/chroma")

# SQLite (conversation persistence)
SQLITE_DB_PATH = os.getenv("SQLITE_DB_PATH", "./data/conversations.db")

# Server
HOST = os.getenv("HOST", "0.0.0.0")
PORT = int(os.getenv("PORT", "8000"))

# API Key 鉴权（管理端点保护，见 app/middleware/auth.py）
# - 留空（默认）：鉴权禁用，所有端点开放——仅限本地开发
# - 设置后：/api/cache/* 全部方法、/api/sessions* 的写/删操作
#   需要请求头 X-API-Key 与此值匹配，否则 401
# - /health、/api/chat、/api/feedback、/docs 等白名单端点不受影响
API_KEY = os.getenv("API_KEY", "")

# Embedding model
# MVP: BAAI/bge-small-zh-v1.5 (~100MB, 512 维) — 快速下载，先跑通管道
# Phase 2: BAAI/bge-m3 (~2GB, dense+sparse) — 更强效果
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "BAAI/bge-small-zh-v1.5")

# RAG defaults (Phase 1 MVP values)
CHUNK_SIZE = 512
CHUNK_OVERLAP = 64
RETRIEVAL_TOP_K = 5
GENERATION_TEMPERATURE = 0.3
MAX_TOKENS = 2000

# 语义缓存命中阈值
# 余弦相似度 ≥ 该值才复用旧答案。默认 0.90 = 只在「近义/同义」时命中。
# 客服场景答错代价高，故阈值偏保守：宁可漏判（多算一次 LLM）不可误答。
# 想更激进可下调（如 0.85），想更保守可上调（如 0.95）。
SEMANTIC_CACHE_THRESHOLD = float(os.getenv("SEMANTIC_CACHE_THRESHOLD", "0.90"))
# 工单 SLA 配置 (plan/ticket-system step 3)
SLA_RESPONSE_MINUTES = int(os.getenv("SLA_RESPONSE_MINUTES", "30"))  # 响应 SLA: 30 分钟
SLA_RESOLVE_HOURS = int(os.getenv("SLA_RESOLVE_HOURS", "24"))  # 解决 SLA: 24 小时


# 告警配置 (plan/monitoring-alerting step 3)
ALERT_WEBHOOK_URL = os.getenv("ALERT_WEBHOOK_URL", "")  # 空 = 禁用 webhook
ALERT_LOG_PATH = os.getenv("ALERT_LOG_PATH", "./logs/alerts.log")
ALERT_EVAL_INTERVAL_SECONDS = int(os.getenv("ALERT_EVAL_INTERVAL_SECONDS", "30"))
