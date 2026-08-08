"""API Key 鉴权中间件 — 保护运维/管理类端点。

设计原则（与 CORS 中间件协作）：
  - 环境变量 API_KEY 未设置 → 鉴权完全禁用（开发态默认放行，避免把自己锁外面）
  - API_KEY 已设置 → 仅对「受保护端点」要求请求头 X-API-Key 匹配：
      * /api/cache/*                     全部方法（缓存统计/清空是管理操作）
      * /api/sessions*  的非 GET/HEAD    （创建/关闭会话等写删操作）
    其余端点（/health、/api/chat、/api/feedback、/docs、/openapi.json、/redoc、
    以及 /api/sessions 的只读 GET）一律放行——聊天与前端只读功能不受影响。
  - OPTIONS 预检请求无条件放行：浏览器预检不带自定义头，拦了会直接杀死 CORS。

中间件注册顺序（见 main.py）：
  本中间件必须在 CORSMiddleware **之前** add_middleware——Starlette 的
  add_middleware 是「后加的在外层」，这样 CORS 处于最外层：
    1. OPTIONS 预检由 CORS 直接短路应答，根本到不了鉴权层；
    2. 鉴权返回的 401 响应会经过 CORS 补上 Access-Control-Allow-Origin，
       前端才能读到 401 状态（否则浏览器报 CORS 错误，掩盖真实原因）。

为什么用 BaseHTTPMiddleware 而不是 FastAPI 依赖（Depends）？
  - 依赖注入需要逐个路由挂载，容易漏掉新加的管理端点；
  - 中间件按路径前缀集中管控，策略一目了然，且不侵入路由代码。
"""
import logging

from starlette.middleware.base import BaseHTTPMiddleware
from starlette.requests import Request
from starlette.responses import JSONResponse

from app.config import API_KEY

logger = logging.getLogger(__name__)

# 无条件放行的路径（精确匹配）——即使配置了 API_KEY 也不拦
_WHITELIST_EXACT = {
    "/",
    "/health",
    "/api/chat",
    "/api/feedback",
    "/docs",
    "/openapi.json",
    "/redoc",
}
# 前缀放行（Swagger UI 的静态子资源等）
_WHITELIST_PREFIXES = ("/docs/",)


def _is_protected(path: str, method: str) -> bool:
    """判断请求是否属于受保护端点。

    只保护两类：
      1. /api/cache/*        —— 全部方法（stats/clear 均为管理操作）
      2. /api/sessions*      —— 仅写/删操作（POST/DELETE/PUT/PATCH）；
                                GET/HEAD 是前端拉历史消息的正常读路径，放行。
    """
    if path in _WHITELIST_EXACT or path.startswith(_WHITELIST_PREFIXES):
        return False
    if path.startswith("/api/cache"):
        return True
    if path.startswith("/api/sessions") and method not in ("GET", "HEAD"):
        return True
    return False


class APIKeyAuthMiddleware(BaseHTTPMiddleware):
    """基于 X-API-Key 请求头的轻量鉴权。

    用法：设置环境变量 API_KEY 后，管理类请求需带请求头
      X-API-Key: <API_KEY 的值>
    不匹配返回 401 {"detail": "Unauthorized"}。
    """

    async def dispatch(self, request: Request, call_next):
        # 未配置 API_KEY → 鉴权禁用（开发态默认行为）
        if not API_KEY:
            return await call_next(request)

        # CORS 预检无条件放行（预检不允许带自定义头，拦了会杀死跨域）
        if request.method == "OPTIONS":
            return await call_next(request)

        if _is_protected(request.url.path, request.method):
            provided = request.headers.get("X-API-Key", "")
            if provided != API_KEY:
                logger.warning(
                    f"鉴权失败: {request.method} {request.url.path} "
                    f"(X-API-Key {'缺失' if not provided else '不匹配'})"
                )
                return JSONResponse(status_code=401, content={"detail": "Unauthorized"})

        return await call_next(request)
