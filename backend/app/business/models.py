"""Mock 业务后端数据模型。

6 张表覆盖企业客服核心场景：
- users: 用户身份（多租户隔离主键）
- orders: 订单（status 状态机）
- logistics: 物流轨迹
- refunds: 退款工作流
- product: 商品（售前查询，1:N 关联 SKU）
- sku: 库存计量单位（多规格/价格/库存）

设计原则：
- user_id 是多租户隔离红线，所有查询工具必须按 user_id 过滤
- order.status 枚举覆盖电商全流程
- refund.status 状态机：pending -> approved / rejected
- items / timeline 用 JSON 字段，避免子表带来的复杂度
- product / sku 双表对齐真实电商架构，支持售前搜索与库存查询
"""
from datetime import datetime
from typing import List, Dict, Any, Optional
from sqlmodel import SQLModel, Field, Column
from sqlalchemy import JSON, String, DateTime, Float, Text


class User(SQLModel, table=True):
    """用户表。user_id 是多租户隔离主键。"""
    __tablename__ = "users"

    user_id: str = Field(primary_key=True)
    name: str = Field(max_length=64)
    phone: str = Field(max_length=20)
    vip_level: str = Field(default="normal", max_length=16)  # normal / silver / gold
    points: int = Field(default=0)  # 积分余额
    created_at: datetime = Field(default_factory=datetime.utcnow)


class Order(SQLModel, table=True):
    """订单表。status 状态机覆盖电商全流程。"""
    __tablename__ = "orders"

    order_id: str = Field(primary_key=True)  # 格式: SF + 日期 + 序号，如 SF20250801001
    user_id: str = Field(index=True)  # 多租户隔离红线：所有查询按此过滤
    status: str = Field(max_length=32)  # pending_payment/pending_ship/shipping/delivered/cancelled/refunded
    items: List[Dict[str, Any]] = Field(default=[], sa_column=Column(JSON))
    amount: float = Field(default=0.0)
    created_at: datetime = Field(default_factory=datetime.utcnow)
    updated_at: datetime = Field(default_factory=datetime.utcnow)


class Logistics(SQLModel, table=True):
    """物流轨迹表。一对一关联订单。"""
    __tablename__ = "logistics"

    tracking_id: str = Field(primary_key=True)  # 顺丰运单号
    order_id: str = Field(index=True)  # 关联订单
    carrier: str = Field(max_length=32)  # 承运商
    current_location: str = Field(max_length=128)
    status: str = Field(max_length=32)  # 已揽收/运输中/派送中/已签收
    eta: str = Field(max_length=32)  # 预计送达日期
    timeline: List[Dict[str, Any]] = Field(default=[], sa_column=Column(JSON))


class Refund(SQLModel, table=True):
    """退款表。status 状态机：pending -> approved / rejected。"""
    __tablename__ = "refunds"

    refund_id: str = Field(primary_key=True)  # 格式: RF + 日期 + 序号，如 RF20250801001
    order_id: str = Field(index=True)
    user_id: str = Field(index=True)
    reason: str = Field(max_length=512)
    status: str = Field(default="pending", max_length=16)  # pending/approved/rejected
    amount: float = Field(default=0.0)
    created_at: datetime = Field(default_factory=datetime.utcnow)


class Product(SQLModel, table=True):
    """商品表。Source: plan/presale-kb step 1 (AC-1)。

    1:N 关联 SKU（同商品多规格场景，与真实电商一致）。
    status=discontinued 时 search_product 不返回。
    """
    __tablename__ = "product"

    product_id: str = Field(primary_key=True)  # P001-P005
    name: str = Field(index=True, max_length=128)  # 商品名称
    category: str = Field(index=True, max_length=32)  # 品类：手机/耳机/服饰/食品/美妆
    brand: str = Field(max_length=64)
    description: str = Field(sa_column=Column(Text))
    base_price: float = Field(sa_column=Column(Float))
    status: str = Field(default="active", max_length=16)  # active/discontinued


class SKU(SQLModel, table=True):
    """SKU 表（库存计量单位）。Source: plan/presale-kb step 1 (AC-2)。

    N:1 关联 Product。同一商品可有多个 SKU（不同规格/价格/库存）。
    """
    __tablename__ = "sku"

    sku_id: str = Field(primary_key=True)  # SKU001-SKU015
    product_id: str = Field(index=True)  # 关联 Product.product_id
    spec: str = Field(max_length=128)  # 规格描述：如 "128GB 黑色"
    price: float = Field(sa_column=Column(Float))
    stock: int = Field(default=0)
    sku_status: str = Field(default="active", max_length=16)  # active/out_of_stock


class SupportTicket(SQLModel, table=True):
    """工单表。补全 transfer_to_human 闭环。

    Source: plan/ticket-system step 1
    状态机：open -> in_progress -> resolved -> closed (不可回退)
    priority 支持超时升级（查询时实时计算 effective_priority）
    """
    __tablename__ = "support_tickets"

    ticket_id: str = Field(primary_key=True)  # HD + 日期 + 6 位序号，如 HD20260803123456
    user_id: str = Field(index=True)  # 多租户隔离红线：用户查询按此过滤
    order_id: Optional[str] = Field(default=None)  # 可选关联订单
    reason: str = Field(max_length=512)  # 转人工原因
    status: str = Field(default="open", max_length=16)  # open/in_progress/resolved/closed
    priority: str = Field(default="normal", max_length=16)  # normal/high/urgent
    sla_response_deadline: datetime = Field(sa_column=Column(DateTime))  # 响应 SLA 截止时间
    sla_resolve_deadline: datetime = Field(sa_column=Column(DateTime))  # 解决 SLA 截止时间
    created_at: datetime = Field(default_factory=datetime.utcnow)
    updated_at: datetime = Field(default_factory=datetime.utcnow)
    resolved_at: Optional[datetime] = Field(default=None, sa_column=Column(DateTime))
    closed_at: Optional[datetime] = Field(default=None, sa_column=Column(DateTime))


class MembershipBenefit(SQLModel, table=True):
    """会员等级权益映射表。vip_level → 折扣/优先客服/免邮。"""
    __tablename__ = "membership_benefits"

    vip_level: str = Field(primary_key=True)  # normal / silver / gold
    discount_rate: float  # 折扣率: 1.0 / 0.95 / 0.9
    priority_support: bool  # 优先客服
    free_shipping: bool  # 免邮
    description: str = Field(default="", max_length=256)  # 权益描述


class Coupon(SQLModel, table=True):
    """优惠券表。status 状态机: active → used(不可逆)。"""
    __tablename__ = "coupons"

    coupon_id: str = Field(primary_key=True)  # CPN001-CPN006
    user_id: str = Field(index=True)  # 关联用户(隔离红线)
    amount: float  # 优惠金额
    status: str = Field(default="active", max_length=16)  # active / used / expired
    expires_at: datetime  # 过期时间
    min_spend: float = Field(default=0.0)  # 最低消费门槛
