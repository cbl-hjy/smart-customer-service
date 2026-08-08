"""FastAPI middleware — RED 指标自动埋点。

Source: plan/monitoring-alerting step 2
排除 /metrics 和 /health 路径，避免自引用。
"""
import logging
import time
from starlette.middleware.base import BaseHTTPMiddleware
from starlette.requests import Request

from app.observability.metrics import (
    HTTP_REQUESTS_TOTAL,
    HTTP_REQUEST_DURATION,
    HTTP_ERRORS_TOTAL,
)

EXCLUDED_PATHS = {"/metrics", "/health"}
logger = logging.getLogger(__name__)


class MetricsMiddleware(BaseHTTPMiddleware):
    """记录 RED 指标: 请求率/延迟/错误率。fail-open。"""

    async def dispatch(self, request: Request, call_next):
        path = request.url.path

        if path in EXCLUDED_PATHS:
            return await call_next(request)

        method = request.method
        start = time.time()

        try:
            response = await call_next(request)
            status = str(response.status_code)
            duration = time.time() - start

            try:
                HTTP_REQUESTS_TOTAL.labels(method=method, status=status, endpoint=path).inc()
                HTTP_REQUEST_DURATION.labels(endpoint=path).observe(duration)
                if response.status_code >= 500:
                    HTTP_ERRORS_TOTAL.labels(endpoint=path).inc()
            except Exception as e:
                logger.warning(f"metrics 埋点失败: {e}")

            return response
        except Exception:
            try:
                HTTP_REQUESTS_TOTAL.labels(method=method, status="500", endpoint=path).inc()
                HTTP_ERRORS_TOTAL.labels(endpoint=path).inc()
            except Exception as e:
                logger.warning(f"metrics 异常路径埋点失败: {e}")
            raise
