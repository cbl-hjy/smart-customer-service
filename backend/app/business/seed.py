"""Mock 数据种子脚本 — 灌入真实感业务数据。

数据规范（回应 Architect synthesis）：
- 订单号格式: SF + YYYYMMDD + 3 位序号 (SF20250801001)
- 物流轨迹: 真实城市 + 顺丰流程 (揽收->转运->派送->签收)
- 退款单号: RF + YYYYMMDD + 3 位序号
- 商品: 真实电商商品名 + 合理价格
- 用户: 3 个 mock 用户 (userA/userB/userC)，覆盖 normal/silver/gold VIP 等级

覆盖场景:
- 各订单状态 (pending_payment/pending_ship/shipping/delivered/cancelled/refunded)
- 跨用户订单 (AC-4 多租户隔离验证)
- 物流轨迹完整 (AC-2 多工具组合验证)
- 退款历史 (AC-3 修改类闭环验证)
"""
from datetime import datetime, timedelta
from typing import List
from sqlmodel import SQLModel, select
from sqlalchemy.ext.asyncio import create_async_engine, AsyncSession
from sqlalchemy.orm import sessionmaker

from app.business.models import User, Order, Logistics, Refund, Product, SKU, MembershipBenefit, Coupon


# ============ Mock 数据 ============

MOCK_USERS = [
    {"user_id": "userA", "name": "张伟", "phone": "13800000001", "vip_level": "gold", "points": 1200},
    {"user_id": "userB", "name": "李娜", "phone": "13800000002", "vip_level": "silver", "points": 500},
    {"user_id": "userC", "name": "王芳", "phone": "13800000003", "vip_level": "normal", "points": 0},
]

# 订单覆盖各状态 + 跨用户分布
# items.product_id/name 与 MOCK_PRODUCTS (P001-P005) 对齐（售前售后数据一致性）
MOCK_ORDERS = [
    # userA 订单
    {
        "order_id": "SF20250801001", "user_id": "userA", "status": "shipping",
        "items": [{"product_id": "P001", "name": "索尼 WH-1000XM5 头戴式降噪耳机", "qty": 1, "price": 2299}],
        "amount": 2299,
    },
    {
        "order_id": "SF20250801002", "user_id": "userA", "status": "delivered",
        "items": [{"product_id": "P002", "name": "小米 13 Ultra 手机", "qty": 1, "price": 5999}],
        "amount": 5999,
    },
    {
        "order_id": "SF20250801003", "user_id": "userA", "status": "pending_ship",
        "items": [{"product_id": "P003", "name": "优衣库 撞色针织连帽卫衣", "qty": 1, "price": 199}],
        "amount": 199,
    },
    # userB 订单（用于 AC-4 跨用户隔离验证）
    {
        "order_id": "SF20250801004", "user_id": "userB", "status": "shipping",
        "items": [{"product_id": "P004", "name": "三只松鼠每日坚果混合礼盒", "qty": 1, "price": 89}],
        "amount": 89,
    },
    {
        "order_id": "SF20250801005", "user_id": "userB", "status": "refunded",
        "items": [{"product_id": "P005", "name": "兰蔻小黑瓶精华肌底液 50ml", "qty": 1, "price": 1080}],
        "amount": 1080,
    },
    # userC 订单（复用 P001-P002，模拟多订单场景）
    {
        "order_id": "SF20250801006", "user_id": "userC", "status": "pending_payment",
        "items": [{"product_id": "P001", "name": "索尼 WH-1000XM5 头戴式降噪耳机", "qty": 1, "price": 2299}],
        "amount": 2299,
    },
    {
        "order_id": "SF20250801007", "user_id": "userC", "status": "cancelled",
        "items": [{"product_id": "P002", "name": "小米 13 Ultra 手机", "qty": 2, "price": 5999}],
        "amount": 11998,
    },
]

# 物流轨迹（顺丰真实流程：揽收 -> 转运 -> 派送 -> 签收）
MOCK_LOGISTICS = [
    {
        "tracking_id": "SF1234567890", "order_id": "SF20250801001",
        "carrier": "顺丰速运", "current_location": "深圳福田转运中心",
        "status": "运输中", "eta": "2026-08-02 18:00",
        "timeline": [
            {"time": "2026-08-01 09:15", "location": "上海市浦东新区仓库", "event": "快件已揽收"},
            {"time": "2026-08-01 14:30", "location": "上海浦东转运中心", "event": "快件已到达转运中心"},
            {"time": "2026-08-01 22:00", "location": "上海浦东转运中心", "event": "快件已发出"},
            {"time": "2026-08-02 08:45", "location": "深圳福田转运中心", "event": "快件已到达转运中心"},
        ],
    },
    {
        "tracking_id": "SF1234567891", "order_id": "SF20250801002",
        "carrier": "顺丰速运", "current_location": "上海浦东新区派送点",
        "status": "已签收", "eta": "2026-08-01 18:00",
        "timeline": [
            {"time": "2026-07-31 10:00", "location": "上海市浦东新区仓库", "event": "快件已揽收"},
            {"time": "2026-07-31 16:00", "location": "上海浦东转运中心", "event": "快件已到达转运中心"},
            {"time": "2026-08-01 09:00", "location": "上海浦东新区派送点", "event": "快件已到达派送点"},
            {"time": "2026-08-01 14:20", "location": "上海浦东新区派送点", "event": "快件已签收，签收人：本人"},
        ],
    },
    {
        "tracking_id": "SF1234567892", "order_id": "SF20250801004",
        "carrier": "顺丰速运", "current_location": "北京顺义转运中心",
        "status": "运输中", "eta": "2026-08-02 12:00",
        "timeline": [
            {"time": "2026-08-01 11:00", "location": "广州市天河区仓库", "event": "快件已揽收"},
            {"time": "2026-08-01 18:00", "location": "广州白云转运中心", "event": "快件已到达转运中心"},
            {"time": "2026-08-02 06:30", "location": "北京顺义转运中心", "event": "快件已到达转运中心"},
        ],
    },
]

# 退款历史（对应已退款的订单 SF20250801005）
MOCK_REFUNDS = [
    {
        "refund_id": "RF20250801005", "order_id": "SF20250801005", "user_id": "userB",
        "reason": "商品与描述不符", "status": "approved", "amount": 1080,
    },
]


# ============ 商品 + SKU 数据 (plan/presale-kb step 2, AC-3) ============

# 5 个商品覆盖 5 品类：手机/耳机/服饰/食品/美妆
# P001-P005 与 MOCK_ORDERS 里 items.product_id 对齐（增强业务一致性）
MOCK_PRODUCTS = [
    {
        "product_id": "P001", "name": "索尼 WH-1000XM5 头戴式降噪耳机",
        "category": "耳机", "brand": "索尼",
        "description": "旗舰级主动降噪头戴式耳机，30 小时续航，支持 LDAC 高解析音频",
        "base_price": 2299.0,
    },
    {
        "product_id": "P002", "name": "小米 13 Ultra 手机",
        "category": "手机", "brand": "小米",
        "description": "徕卡光学全焦段四摄，骁龙 8 Gen 2，2K OLED 屏幕",
        "base_price": 5999.0,
    },
    {
        "product_id": "P003", "name": "优衣库 撞色针织连帽卫衣",
        "category": "服饰", "brand": "优衣库",
        "description": "棉混纺面料，连帽卫衣，男女同款，多色可选",
        "base_price": 199.0,
    },
    {
        "product_id": "P004", "name": "三只松鼠每日坚果混合礼盒",
        "category": "食品", "brand": "三只松鼠",
        "description": "750g 混合坚果零食礼盒，含夏威夷果/巴旦木/腰果等 30 袋独立小包装",
        "base_price": 89.0,
    },
    {
        "product_id": "P005", "name": "兰蔻小黑瓶精华肌底液 50ml",
        "category": "美妆", "brand": "兰蔻",
        "description": "二裂酵母发酵产物溶胞物，修护肌肤屏障，提升肌肤光泽",
        "base_price": 1080.0,
        "status": "active",
    },
]

# 13 个 SKU：每商品 2-3 个 SKU，覆盖不同规格/价格/库存
MOCK_SKUS = [
    # P001 索尼耳机 - 3 SKU（颜色差异）
    {"sku_id": "SKU001", "product_id": "P001", "spec": "黑色 标准版", "price": 2299.0, "stock": 50},
    {"sku_id": "SKU002", "product_id": "P001", "spec": "银色 标准版", "price": 2299.0, "stock": 30},
    {"sku_id": "SKU003", "product_id": "P001", "spec": "黑色 限定礼盒版", "price": 2499.0, "stock": 10},
    # P002 小米 13 Ultra - 3 SKU（存储差异）
    {"sku_id": "SKU004", "product_id": "P002", "spec": "12GB+256GB 黑色", "price": 5999.0, "stock": 100},
    {"sku_id": "SKU005", "product_id": "P002", "spec": "16GB+512GB 黑色", "price": 6499.0, "stock": 40},
    {"sku_id": "SKU006", "product_id": "P002", "spec": "16GB+1TB 白色", "price": 7299.0, "stock": 5},
    # P003 优衣库卫衣 - 3 SKU（尺码差异）
    {"sku_id": "SKU007", "product_id": "P003", "spec": "M 码 藏青色", "price": 199.0, "stock": 200},
    {"sku_id": "SKU008", "product_id": "P003", "spec": "L 码 藏青色", "price": 199.0, "stock": 150},
    {"sku_id": "SKU009", "product_id": "P003", "spec": "XL 码 米白色", "price": 219.0, "stock": 0, "sku_status": "out_of_stock"},
    # P004 三只松鼠坚果 - 2 SKU（规格差异）
    {"sku_id": "SKU010", "product_id": "P004", "spec": "750g 礼盒装 30小包", "price": 89.0, "stock": 300},
    {"sku_id": "SKU011", "product_id": "P004", "spec": "1.5kg 大礼包 60小包", "price": 159.0, "stock": 80},
    # P005 兰蔻精华 - 2 SKU（容量差异）
    {"sku_id": "SKU012", "product_id": "P005", "spec": "50ml 正装", "price": 1080.0, "stock": 60},
    {"sku_id": "SKU013", "product_id": "P005", "spec": "100ml 大容量装", "price": 1880.0, "stock": 20},
]


async def seed_mock_data(db_path: str = "sqlite+aiosqlite:///./data/business.db"):
    """建表 + 灌入 mock 数据。可重复执行（先删后建）。"""
    engine = create_async_engine(db_path, echo=False)
    async with engine.begin() as conn:
        await conn.run_sync(SQLModel.metadata.create_all)

    async_session = sessionmaker(engine, class_=AsyncSession, expire_on_commit=False)
    async with async_session() as session:
        # 清空旧数据（可重复执行）
        for model in [Coupon, MembershipBenefit, SKU, Product, Refund, Logistics, Order, User]:
            stmt = select(model)
            results = (await session.execute(stmt)).scalars().all()
            for r in results:
                await session.delete(r)

        # 灌入新数据
        for u in MOCK_USERS:
            session.add(User(**u))
        for o in MOCK_ORDERS:
            session.add(Order(**o, created_at=datetime.utcnow(), updated_at=datetime.utcnow()))
        for l in MOCK_LOGISTICS:
            session.add(Logistics(**l))
        for r in MOCK_REFUNDS:
            session.add(Refund(**r, created_at=datetime.utcnow()))
        for p in MOCK_PRODUCTS:
            session.add(Product(**p))
        for s in MOCK_SKUS:
            session.add(SKU(**s))
        for b in MOCK_BENEFITS:
            session.add(MembershipBenefit(**b))
        for c in MOCK_COUPONS:
            session.add(Coupon(**c))

        await session.commit()

    await engine.dispose()
    print(f"Mock 数据已灌入 {db_path}")
    print(f"  - {len(MOCK_USERS)} 用户")
    print(f"  - {len(MOCK_ORDERS)} 订单（覆盖 7 种状态）")
    print(f"  - {len(MOCK_LOGISTICS)} 物流轨迹")
    print(f"  - {len(MOCK_REFUNDS)} 退款记录")
    print(f"  - {len(MOCK_PRODUCTS)} 商品（5 品类）")
    print(f"  - {len(MOCK_SKUS)} SKU（多规格/价格/库存）")
    print(f"  - {len(MOCK_BENEFITS)} 会员权益（3 等级）")
    print(f"  - {len(MOCK_COUPONS)} 优惠券（含 active/used/expired）")


if __name__ == "__main__":
    import asyncio
    asyncio.run(seed_mock_data())

MOCK_BENEFITS = [
    {"vip_level": "normal", "discount_rate": 1.0, "priority_support": False, "free_shipping": False, "description": "普通会员,无特殊权益"},
    {"vip_level": "silver", "discount_rate": 0.95, "priority_support": False, "free_shipping": True, "description": "银卡会员,95折+免邮"},
    {"vip_level": "gold", "discount_rate": 0.9, "priority_support": True, "free_shipping": True, "description": "金卡会员,9折+优先客服+免邮"},
]

MOCK_COUPONS = [
    # userA (gold) 2张: active + used
    {"coupon_id": "CPN001", "user_id": "userA", "amount": 50.0, "status": "active", "expires_at": datetime(2026, 12, 31), "min_spend": 200.0},
    {"coupon_id": "CPN002", "user_id": "userA", "amount": 30.0, "status": "used", "expires_at": datetime(2026, 12, 31), "min_spend": 100.0},
    # userB (silver) 2张: active + expired
    {"coupon_id": "CPN003", "user_id": "userB", "amount": 20.0, "status": "active", "expires_at": datetime(2026, 12, 31), "min_spend": 0.0},
    {"coupon_id": "CPN004", "user_id": "userB", "amount": 15.0, "status": "expired", "expires_at": datetime(2026, 1, 1), "min_spend": 0.0},
    # userC (normal) 2张: active + used
    {"coupon_id": "CPN005", "user_id": "userC", "amount": 10.0, "status": "active", "expires_at": datetime(2026, 12, 31), "min_spend": 0.0},
    {"coupon_id": "CPN006", "user_id": "userC", "amount": 5.0, "status": "used", "expires_at": datetime(2026, 12, 31), "min_spend": 0.0},
]
