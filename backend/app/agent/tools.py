"""Agent 工具层 — DeepSeek function calling 的工具定义与执行 dispatcher。

设计要点:
- TOOLS: DeepSeek chat.completions.create(tools=...) 的参数格式
- ToolDispatcher: 接收 LLM 的 tool_call，路由到 MockBackend 或 RAG 检索
- 安全红线（AC-4）: user_id 不在 TOOLS schema 里（LLM 看不到），
  由 orchestrator 从会话上下文注入 dispatcher.execute(user_id=...)
- transfer_to_human 是纯话术工具，不需 user_id 也不需 backend
"""
import asyncio
import json
from typing import Dict, Any, Optional, List

from app.business.backend import MockBackend
from app.observability.metrics import (
    COUPONS_REDEEMED_TOTAL,
    MEMBERSHIP_QUERIES_TOTAL,
    REFUNDS_PROCESSED_TOTAL,
    TOOL_CALLS_TOTAL,
)
from app.safety.tool_param_validator import validate_order_id


# ============ DeepSeek tools schema ============

TOOLS: List[Dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "query_order",
            "description": "查询订单详情（状态、商品、金额）。当用户询问订单状态、订单信息、我的订单时调用。需要 order_id。",
            "parameters": {
                "type": "object",
                "properties": {
                    "order_id": {"type": "string", "description": "订单号，如 SF20250801001"}
                },
                "required": ["order_id"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "track_logistics",
            "description": "查询物流轨迹（当前位置、预计送达、timeline）。当用户问订单到哪了、何时到、物流状态时调用。需要 order_id。",
            "parameters": {
                "type": "object",
                "properties": {
                    "order_id": {"type": "string", "description": "订单号"}
                },
                "required": ["order_id"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "check_inventory",
            "description": "查询商品 SKU 库存。当用户问有没有货、库存、某规格是否在售时调用。需要 product_id，可选 sku_id 查特定规格。",
            "parameters": {
                "type": "object",
                "properties": {
                    "product_id": {"type": "string", "description": "商品ID，如 P001"},
                    "sku_id": {"type": "string", "description": "可选：特定 SKU ID，如 SKU001。不传则返回该商品所有 SKU 库存"}
                },
                "required": ["product_id"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "search_product",
            "description": "搜索商品。当用户问有没有某类商品、找商品、推荐商品时调用。可按 keyword 模糊搜索（匹配商品名/描述）或按 category 精确过滤。",
            "parameters": {
                "type": "object",
                "properties": {
                    "keyword": {"type": "string", "description": "可选：搜索关键词，模糊匹配商品名/描述"},
                    "category": {"type": "string", "description": "可选：品类精确过滤，如 手机/耳机/服饰/食品/美妆"}
                },
                "required": [],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "start_refund",
            "description": "发起退款申请。只在用户明确表达退款意愿时调用（如'我要退款'、'申请退款'）。需要 order_id 和 reason。",
            "parameters": {
                "type": "object",
                "properties": {
                    "order_id": {"type": "string", "description": "订单号"},
                    "reason": {"type": "string", "description": "退款原因"}
                },
                "required": ["order_id", "reason"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "cancel_order",
            "description": "取消订单。只在用户明确表达取消意愿时调用（如'取消订单'、'不想要了'）。需要 order_id 和 reason。",
            "parameters": {
                "type": "object",
                "properties": {
                    "order_id": {"type": "string", "description": "订单号"},
                    "reason": {"type": "string", "description": "取消原因"}
                },
                "required": ["order_id", "reason"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "search_knowledge_base",
            "description": "搜索知识库（FAQ、退换货政策、支付规则等）。当用户询问政策类、规则类、常见问题时调用。需要 query。",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "搜索关键词或问题"}
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "transfer_to_human",
            "description": "转人工客服。当用户投诉、情绪激动、或问题超出 agent 能力时调用。需要 reason。",
            "parameters": {
                "type": "object",
                "properties": {
                    "reason": {"type": "string", "description": "转人工原因"}
                },
                "required": ["reason"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "query_ticket",
            "description": "查询用户的工单列表及状态。当用户询问工单进度、转人工结果、投诉处理状态时调用。无需参数（user_id 由系统注入）。",
            "parameters": {
                "type": "object",
                "properties": {},
                "required": [],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "query_membership",
            "description": "查询会员权益（等级、积分、折扣率、免邮、优先客服）。当用户询问会员等级、积分、权益、折扣时调用。无需参数（user_id 由系统注入）。",
            "parameters": {
                "type": "object",
                "properties": {},
                "required": [],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "redeem_coupon",
            "description": "核销优惠券。当用户要使用优惠券、核销优惠券时调用。需要 coupon_id。",
            "parameters": {
                "type": "object",
                "properties": {
                    "coupon_id": {"type": "string", "description": "优惠券ID，如 CPN001"}
                },
                "required": ["coupon_id"],
            },
        },
    },
]


# ============ 工具执行 dispatcher ============

# 转人工标准话术
_HUMAN_TRANSFER_SCRIPT = (
    "已为您转接人工客服。"
    "工单号：{ticket_id}。"
    "专业客服专员将在 1-3 分钟内与您联系，请保持电话畅通。"
    "如有紧急情况，您也可拨打客服热线 400-888-8888。"
)


class ToolDispatcher:
    """工具执行 dispatcher。接收 LLM tool_call，路由到 backend 或 RAG。

    安全红线：所有业务工具的 user_id 由 orchestrator 注入，
    不依赖 LLM 传的 arguments（LLM 无法越权）。
    """

    def __init__(self, backend: MockBackend):
        self._backend = backend

    async def execute(
        self,
        tool_name: str,
        arguments: Dict[str, Any],
        user_id: str,
    ) -> Optional[Dict[str, Any]]:
        """执行工具。user_id 由 orchestrator 注入（安全红线）。

        Returns: 工具结果 dict，或 None（工具不存在/执行失败）。
        """
        try:
            # 入参校验（AC-6）：order_id 格式校验，失败返回 error 不调 backend
            if tool_name in ("query_order", "track_logistics", "start_refund", "cancel_order"):
                ok, msg = validate_order_id(arguments.get("order_id", ""))
                if not ok:
                    return {"error": msg}

            if tool_name == "query_order":
                return await self._backend.query_order(
                    order_id=arguments["order_id"], user_id=user_id
                )
            elif tool_name == "track_logistics":
                return await self._backend.track_logistics(
                    order_id=arguments["order_id"], user_id=user_id
                )
            elif tool_name == "check_inventory":
                # plan/presale-kb step 4: 改造为查真实 SKU 库存（替代 mock）
                return await self._backend.check_inventory(
                    product_id=arguments["product_id"],
                    sku_id=arguments.get("sku_id"),
                )
            elif tool_name == "search_product":
                # plan/presale-kb step 5: 商品搜索（keyword + category）
                products = await self._backend.search_products(
                    keyword=arguments.get("keyword"),
                    category=arguments.get("category"),
                )
                return {"products": products}
            elif tool_name == "start_refund":
                result = await self._backend.start_refund(
                    order_id=arguments["order_id"], user_id=user_id, reason=arguments["reason"]
                )
                if isinstance(result, dict) and result.get("refund_id"):
                    try:
                        REFUNDS_PROCESSED_TOTAL.labels(reason=arguments["reason"]).inc()
                    except Exception:
                        pass
                return result
            elif tool_name == "cancel_order":
                success = await self._backend.cancel_order(
                    order_id=arguments["order_id"], user_id=user_id, reason=arguments["reason"]
                )
                return {"success": success, "order_id": arguments["order_id"]} if success else None
            elif tool_name == "search_knowledge_base":
                return await self._search_knowledge_base(arguments["query"])
            elif tool_name == "transfer_to_human":
                # AC-2: 持久化工单（plan/ticket-system step 6）
                ticket = await self._backend.create_ticket(
                    user_id=user_id,
                    reason=arguments["reason"],
                    order_id=arguments.get("order_id"),
                )
                if ticket is None:
                    return {"error": "工单创建失败"}
                ticket_id = ticket["ticket_id"]
                return {
                    "script": _HUMAN_TRANSFER_SCRIPT.format(ticket_id=ticket_id),
                    "ticket_id": ticket_id,
                    "status": ticket["status"],
                    "priority": ticket["priority"],
                }
            elif tool_name == "query_ticket":
                # AC-3: 用户查自己的工单（plan/ticket-system step 7）
                tickets = await self._backend.query_tickets(user_id=user_id)
                return {"tickets": tickets}
            elif tool_name == "query_membership":
                # plan/membership step 4: 查询会员权益（user_id 由系统注入）
                result = await self._backend.query_membership(user_id=user_id)
                try:
                    vip = result.get("vip_level", "normal") if isinstance(result, dict) else "normal"
                    MEMBERSHIP_QUERIES_TOTAL.labels(vip_level=vip).inc()
                except Exception:
                    pass
                return result
            elif tool_name == "redeem_coupon":
                # plan/membership step 4: 核销优惠券（user_id 隔离红线）
                result = await self._backend.redeem_coupon(
                    coupon_id=arguments["coupon_id"], user_id=user_id
                )
                status = "used" if isinstance(result, dict) and result.get("status") == "success" else "failed"
                try:
                    COUPONS_REDEEMED_TOTAL.labels(status=status).inc()
                except Exception:
                    pass
                return result
            else:
                return {"error": f"未知工具: {tool_name}"}
        except KeyError as e:
            return {"error": f"缺少必填参数: {e}"}
        except Exception as e:
            return {"error": f"工具执行失败: {type(e).__name__}: {str(e)}"}

    async def _search_knowledge_base(self, query: str) -> Dict[str, Any]:
        """调用现有 RAG 检索（hybrid + rerank）。复用现有检索硬功。"""
        # 用 asyncio.to_thread 包同步检索（hybrid_search/reranked_search 是同步的）
        result = await asyncio.to_thread(self._sync_rag_search, query)
        return result

    def _sync_rag_search(self, query: str) -> Dict[str, Any]:
        """同步 RAG 检索（在 to_thread 里跑）。复用现有 reranked_search。"""
        try:
            from app.rag.embedding import embed_query
            from app.rag.hybrid import reranked_search

            query_embedding = embed_query(query)
            chunks = reranked_search(
                query_text=query,
                query_embedding=query_embedding,
                top_k=3,
            )
            return {
                "answer_context": "\n\n".join([c["content"] for c in chunks]),
                "sources": [{"id": c.get("id"), "content": c["content"][:200],
                             "score": c.get("score", 0)} for c in chunks],
            }
        except Exception as e:
            return {"error": f"RAG 检索失败: {type(e).__name__}: {str(e)}",
                    "answer_context": "", "sources": []}

