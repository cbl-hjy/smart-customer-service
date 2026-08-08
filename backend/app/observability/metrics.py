"""Prometheus 指标定义 — 三层分层: 基础设施 RED + 业务层 + LLM 特有层。

Source: plan/monitoring-alerting step 1
所有指标 fail-open: 埋点异常不影响业务请求。
"""
from prometheus_client import Counter, Histogram, Gauge

# ============ 基础设施层 RED ============

HTTP_REQUESTS_TOTAL = Counter(
    "http_requests_total",
    "Total HTTP requests",
    ["method", "status", "endpoint"],
)
HTTP_REQUEST_DURATION = Histogram(
    "http_request_duration_seconds",
    "HTTP request duration in seconds",
    ["endpoint"],
)
HTTP_ERRORS_TOTAL = Counter(
    "http_errors_total",
    "HTTP 5xx errors",
    ["endpoint"],
)

# ============ 业务层 ============

ORDERS_CREATED_TOTAL = Counter(
    "orders_created_total",
    "Orders created",
    ["user_id"],
)
REFUNDS_PROCESSED_TOTAL = Counter(
    "refunds_processed_total",
    "Refunds processed",
    ["reason"],
)
COUPONS_REDEEMED_TOTAL = Counter(
    "coupons_redeemed_total",
    "Coupons redeemed",
    ["status"],
)
MEMBERSHIP_QUERIES_TOTAL = Counter(
    "membership_queries_total",
    "Membership queries",
    ["vip_level"],
)

# ============ LLM 特有层 ============

LLM_TOKENS_TOTAL = Counter(
    "llm_tokens_total",
    "LLM tokens consumed",
    ["model", "type"],
)
LLM_TTFT_SECONDS = Histogram(
    "llm_ttft_seconds",
    "Time to first token in seconds",
)
TOOL_CALLS_TOTAL = Counter(
    "tool_calls_total",
    "Tool calls",
    ["tool_name"],
)
CACHE_HITS_TOTAL = Counter(
    "cache_hits_total",
    "Cache hits and misses",
    ["result"],
)
