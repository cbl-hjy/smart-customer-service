"""Mock 业务后端 — Agent 工具调用的业务执行层。

安全红线（AC-4）：
  所有 query_* 方法必须接收 user_id 参数，并在 SQL WHERE 中按 user_id 过滤。
  user_id 由 orchestrator 从会话上下文注入，LLM 永远不能决定 user_id。
  这是多租户隔离的核心实现，任何工具调用都不得绕过此层。

事务性（AC-3）：
  start_refund 必须原子地 INSERT refunds + UPDATE orders.status，
  中间失败回滚，避免数据不一致。
"""
import random
from typing import Optional, Dict, Any, List
from datetime import datetime, timedelta
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.business.models import User, Order, Logistics, Refund, SupportTicket, Product, SKU, MembershipBenefit, Coupon
from app.business.ticket_state import (
    transition as ticket_transition,
    compute_effective_priority as ticket_effective_priority,
)
from app.config import SLA_RESPONSE_MINUTES, SLA_RESOLVE_HOURS


class MockBackend:
    """Mock 业务后端。Agent 工具层调此类方法拿业务数据。"""

    def __init__(self, session_factory):
        """session_factory: async_sessionmaker，每次操作开新 session。"""
        self._session_factory = session_factory

    async def query_order(self, order_id: str, user_id: str) -> Optional[Dict[str, Any]]:
        """查询订单详情。按 user_id 过滤（AC-4 多租户隔离红线）。

        Returns: 订单 dict 或 None（订单不存在或不属于该用户）。
        """
        async with self._session_factory() as session:
            stmt = select(Order).where(Order.order_id == order_id, Order.user_id == user_id)
            result = await session.execute(stmt)
            order = result.scalar_one_or_none()
            if order is None:
                return None
            return {
                "order_id": order.order_id,
                "user_id": order.user_id,
                "status": order.status,
                "items": order.items,
                "amount": order.amount,
                "created_at": order.created_at.isoformat() if order.created_at else None,
            }

    async def track_logistics(self, order_id: str, user_id: str) -> Optional[Dict[str, Any]]:
        """查询物流轨迹。先验订单归属（AC-4），再查物流。"""
        async with self._session_factory() as session:
            # 先验订单属于该 user_id
            order_stmt = select(Order).where(Order.order_id == order_id, Order.user_id == user_id)
            order_result = await session.execute(order_stmt)
            if order_result.scalar_one_or_none() is None:
                return None
            # 再查物流
            logi_stmt = select(Logistics).where(Logistics.order_id == order_id)
            logi_result = await session.execute(logi_stmt)
            logistics = logi_result.scalar_one_or_none()
            if logistics is None:
                return None
            return {
                "tracking_id": logistics.tracking_id,
                "order_id": logistics.order_id,
                "carrier": logistics.carrier,
                "current_location": logistics.current_location,
                "status": logistics.status,
                "eta": logistics.eta,
                "timeline": logistics.timeline,
            }

    async def start_refund(self, order_id: str, user_id: str, reason: str) -> Optional[Dict[str, Any]]:
        """发起退款（AC-3）。事务性：原子地 INSERT refunds + UPDATE orders.status。

        Returns: 退款 dict 或 None（订单不属于该 user_id）。
        """
        async with self._session_factory() as session:
            async with session.begin():
                # 先验订单归属（AC-4）
                order_stmt = select(Order).where(Order.order_id == order_id, Order.user_id == user_id)
                order = (await session.execute(order_stmt)).scalar_one_or_none()
                if order is None:
                    return None
                # 生成退款单号 RF + 日期 + 序号
                refund_id = f"RF{datetime.utcnow().strftime('%Y%m%d')}{order_id[-3:]}"
                refund = Refund(
                    refund_id=refund_id,
                    order_id=order_id,
                    user_id=user_id,
                    reason=reason,
                    status="pending",
                    amount=order.amount,
                )
                session.add(refund)
                # 同步更新订单状态为 refunded（事务内原子）
                order.status = "refunded"
                order.updated_at = datetime.utcnow()
                await session.flush()
                return {
                    "refund_id": refund.refund_id,
                    "order_id": refund.order_id,
                    "user_id": refund.user_id,
                    "reason": refund.reason,
                    "status": refund.status,
                    "amount": refund.amount,
                }

    async def cancel_order(self, order_id: str, user_id: str, reason: str) -> bool:
        """取消订单（AC-3）。UPDATE orders.status -> cancelled。

        Returns: True 成功 / False（订单不属于该 user_id 或不存在）。
        """
        async with self._session_factory() as session:
            async with session.begin():
                order_stmt = select(Order).where(Order.order_id == order_id, Order.user_id == user_id)
                order = (await session.execute(order_stmt)).scalar_one_or_none()
                if order is None:
                    return False
                order.status = "cancelled"
                order.updated_at = datetime.utcnow()
                return True
    # ============ 会员体系 (plan/membership step 3) ============

    async def get_user(self, user_id: str) -> Optional[Dict[str, Any]]:
        """查询用户信息(含 vip_level + points)。供 orchestrator 判断 gold 会员用。"""
        async with self._session_factory() as session:
            stmt = select(User).where(User.user_id == user_id)
            result = await session.execute(stmt)
            user = result.scalar_one_or_none()
            if user is None:
                return None
            return {
                "user_id": user.user_id,
                "name": user.name,
                "phone": user.phone,
                "vip_level": user.vip_level,
                "points": user.points,
            }

    async def query_membership(self, user_id: str) -> Optional[Dict[str, Any]]:
        """查询会员权益(AC-6)。返回 {vip_level, points, benefits}。

        join MembershipBenefit 表取等级权益映射。
        """
        async with self._session_factory() as session:
            user_stmt = select(User).where(User.user_id == user_id)
            user = (await session.execute(user_stmt)).scalar_one_or_none()
            if user is None:
                return None
            benefit_stmt = select(MembershipBenefit).where(
                MembershipBenefit.vip_level == user.vip_level
            )
            benefit = (await session.execute(benefit_stmt)).scalar_one_or_none()
            if benefit is None:
                return None
            return {
                "vip_level": user.vip_level,
                "points": user.points,
                "benefits": {
                    "discount_rate": benefit.discount_rate,
                    "priority_support": benefit.priority_support,
                    "free_shipping": benefit.free_shipping,
                    "description": benefit.description,
                },
            }

    async def redeem_coupon(
        self, coupon_id: str, user_id: str
    ) -> Optional[Dict[str, Any]]:
        """核销优惠券(AC-7/8/9/10)。状态机 active→used,校验 user_id 隔离+过期。

        Returns:
            {success: True, coupon_id, status: "used"} 核销成功
            {success: False, error: "..."} 核销失败(已核销/已过期/无权访问)
        """
        async with self._session_factory() as session:
            async with session.begin():
                stmt = select(Coupon).where(
                    Coupon.coupon_id == coupon_id,
                    Coupon.user_id == user_id,
                )
                coupon = (await session.execute(stmt)).scalar_one_or_none()

                # AC-10: 跨用户核销 → 无权访问
                if coupon is None:
                    cross_stmt = select(Coupon).where(Coupon.coupon_id == coupon_id)
                    cross_coupon = (await session.execute(cross_stmt)).scalar_one_or_none()
                    if cross_coupon is not None:
                        return {"success": False, "error": "无权访问此优惠券"}
                    return {"success": False, "error": "优惠券不存在"}

                # AC-9: 已过期券
                if coupon.status == "expired" or coupon.expires_at < datetime.utcnow():
                    return {"success": False, "error": "优惠券已过期"}

                # AC-8: 已核销
                if coupon.status == "used":
                    return {"success": False, "error": "优惠券已核销"}

                # AC-7: active → used
                coupon.status = "used"
                await session.flush()
                return {
                    "success": True,
                    "coupon_id": coupon.coupon_id,
                    "status": "used",
                    "amount": coupon.amount,
                }
    # ============ 商品 + SKU 查询 (plan/presale-kb step 3) ============

    async def query_product(self, product_id: str) -> Optional[Dict[str, Any]]:
        """查询商品详情。Source: plan/presale-kb step 3.

        Returns: 商品 dict 或 None（商品不存在）。
        """
        async with self._session_factory() as session:
            stmt = select(Product).where(Product.product_id == product_id)
            result = await session.execute(stmt)
            product = result.scalar_one_or_none()
            if product is None:
                return None
            return {
                "product_id": product.product_id,
                "name": product.name,
                "category": product.category,
                "brand": product.brand,
                "description": product.description,
                "base_price": product.base_price,
                "status": product.status,
            }

    async def search_products(
        self,
        keyword: Optional[str] = None,
        category: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """搜索商品。Source: plan/presale-kb step 3.

        - keyword: 模糊匹配 name / description（SQL LIKE）
        - category: 精确匹配 category
        - 排除 status=discontinued 的商品

        Returns: 商品列表（无匹配返回空列表）。
        """
        async with self._session_factory() as session:
            stmt = select(Product).where(Product.status == "active")
            if keyword:
                like_pattern = f"%{keyword}%"
                stmt = stmt.where(
                    (Product.name.like(like_pattern))
                    | (Product.description.like(like_pattern))
                )
            if category:
                stmt = stmt.where(Product.category == category)
            result = await session.execute(stmt)
            products = result.scalars().all()
            return [
                {
                    "product_id": p.product_id,
                    "name": p.name,
                    "category": p.category,
                    "brand": p.brand,
                    "base_price": p.base_price,
                    "status": p.status,
                }
                for p in products
            ]

    async def check_inventory(
        self,
        product_id: str,
        sku_id: Optional[str] = None,
    ) -> Optional[Dict[str, Any]]:
        """查询商品 SKU 库存。Source: plan/presale-kb step 3 (AC-7/AC-8/AC-9).

        - 传 product_id：返回该商品所有 SKU 库存
        - 传 product_id + sku_id：返回单个 SKU 库存
        - SKU 不存在（或 sku_id 不属于该 product_id）返回 None

        Returns: {product_id, skus: [...]} 或 None。
        """
        async with self._session_factory() as session:
            # 先验证 product 存在
            product_stmt = select(Product).where(Product.product_id == product_id)
            product = (await session.execute(product_stmt)).scalar_one_or_none()
            if product is None:
                return None

            stmt = select(SKU).where(SKU.product_id == product_id)
            if sku_id is not None:
                stmt = stmt.where(SKU.sku_id == sku_id)
            stmt = stmt.order_by(SKU.sku_id)
            result = await session.execute(stmt)
            skus = result.scalars().all()

            # 单 SKU 查询时，找不到对应 SKU 返回 None（AC-9）
            if sku_id is not None and len(skus) == 0:
                return None

            return {
                "product_id": product_id,
                "skus": [
                    {
                        "sku_id": s.sku_id,
                        "spec": s.spec,
                        "price": s.price,
                        "stock": s.stock,
                        "status": s.sku_status,
                    }
                    for s in skus
                ],
            }

    # ============ 工单系统 (plan/ticket-system step 4) ============

    async def create_ticket(
        self,
        user_id: str,
        reason: str,
        order_id: Optional[str] = None,
    ) -> Optional[Dict[str, Any]]:
        """创建工单（持久化）。AC-2: 返回真实 ticket_id（非随机）。

        自动设置：
        - ticket_id: HD + 日期 + 6 位随机数
        - status: open
        - priority: normal
        - SLA 截止时间: 响应 30 分钟，解决 24 小时（可配置）
        """
        now = datetime.utcnow()
        ticket_id = f"HD{now.strftime('%Y%m%d')}{random.randint(100000, 999999)}"

        async with self._session_factory() as session:
            ticket = SupportTicket(
                ticket_id=ticket_id,
                user_id=user_id,
                order_id=order_id,
                reason=reason,
                status="open",
                priority="normal",
                sla_response_deadline=now + timedelta(minutes=SLA_RESPONSE_MINUTES),
                sla_resolve_deadline=now + timedelta(hours=SLA_RESOLVE_HOURS),
            )
            session.add(ticket)
            await session.commit()
            await session.refresh(ticket)
            return self._ticket_to_dict(ticket)

    async def query_tickets(self, user_id: str) -> List[Dict[str, Any]]:
        """查询用户的工单列表。AC-3: 按 user_id 隔离。"""
        async with self._session_factory() as session:
            stmt = select(SupportTicket).where(
                SupportTicket.user_id == user_id
            ).order_by(SupportTicket.created_at.desc())
            result = await session.execute(stmt)
            tickets = result.scalars().all()
            return [self._ticket_to_dict(t, include_effective_priority=True) for t in tickets]

    async def get_ticket(
        self, ticket_id: str, user_id: str
    ) -> Optional[Dict[str, Any]]:
        """查询单个工单详情。AC-3: 按 user_id 隔离。AC-7: 含 effective_priority。"""
        async with self._session_factory() as session:
            stmt = select(SupportTicket).where(
                SupportTicket.ticket_id == ticket_id,
                SupportTicket.user_id == user_id,
            )
            result = await session.execute(stmt)
            ticket = result.scalar_one_or_none()
            if ticket is None:
                return None
            return self._ticket_to_dict(ticket, include_effective_priority=True)

    async def progress_ticket(self, ticket_id: str) -> Optional[Dict[str, Any]]:
        """客服接单：open -> in_progress。AC-8: 状态机推进。"""
        return await self._transition_ticket(ticket_id, "progress")

    async def resolve_ticket(self, ticket_id: str) -> Optional[Dict[str, Any]]:
        """客服解决：in_progress -> resolved。AC-8。"""
        return await self._transition_ticket(
            ticket_id, "resolve", set_resolved_at=True
        )

    async def close_ticket(self, ticket_id: str) -> Optional[Dict[str, Any]]:
        """关闭工单：resolved -> closed。AC-8。"""
        return await self._transition_ticket(
            ticket_id, "close", set_closed_at=True
        )

    async def _transition_ticket(
        self,
        ticket_id: str,
        action: str,
        set_resolved_at: bool = False,
        set_closed_at: bool = False,
    ) -> Optional[Dict[str, Any]]:
        """状态机转换内部实现。

        Raises:
            ValueError: 非法状态转换（API 层捕获转 400）
        Returns: None 如果工单不存在
        """
        async with self._session_factory() as session:
            stmt = select(SupportTicket).where(SupportTicket.ticket_id == ticket_id)
            result = await session.execute(stmt)
            ticket = result.scalar_one_or_none()
            if ticket is None:
                return None

            # 调状态机转换（非法抛 ValueError）
            new_status = ticket_transition(ticket.status, action)
            ticket.status = new_status
            ticket.updated_at = datetime.utcnow()
            if set_resolved_at:
                ticket.resolved_at = datetime.utcnow()
            if set_closed_at:
                ticket.closed_at = datetime.utcnow()

            await session.commit()
            await session.refresh(ticket)
            return self._ticket_to_dict(ticket, include_effective_priority=True)

    def _ticket_to_dict(
        self, ticket: SupportTicket, include_effective_priority: bool = False
    ) -> Dict[str, Any]:
        """工单对象转 dict。AC-7: 可选含 effective_priority。"""
        result = {
            "ticket_id": ticket.ticket_id,
            "user_id": ticket.user_id,
            "order_id": ticket.order_id,
            "reason": ticket.reason,
            "status": ticket.status,
            "priority": ticket.priority,
            "sla_response_deadline": ticket.sla_response_deadline.isoformat() if ticket.sla_response_deadline else None,
            "sla_resolve_deadline": ticket.sla_resolve_deadline.isoformat() if ticket.sla_resolve_deadline else None,
            "created_at": ticket.created_at.isoformat() if ticket.created_at else None,
            "updated_at": ticket.updated_at.isoformat() if ticket.updated_at else None,
            "resolved_at": ticket.resolved_at.isoformat() if ticket.resolved_at else None,
            "closed_at": ticket.closed_at.isoformat() if ticket.closed_at else None,
        }
        if include_effective_priority:
            result["effective_priority"] = ticket_effective_priority(ticket)
        return result

