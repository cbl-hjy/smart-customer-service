"""test_product_model — Product / SKU 数据模型测试。

Source: plan/presale-kb step 1
AC-1: Product 表创建，含 product_id/name/category/brand/description/base_price/status 字段
AC-2: SKU 表创建，含 sku_id/product_id/spec/price/stock/sku_status 字段，product_id 外键关联
"""
import pytest
from sqlmodel import SQLModel, Session
from sqlalchemy import create_engine, inspect

from app.business.models import Product, SKU


@pytest.fixture
def engine():
    """内存 SQLite 引擎。"""
    eng = create_engine("sqlite:///:memory:", echo=False)
    SQLModel.metadata.create_all(eng)
    return eng


class TestProductModel:
    """AC-1: Product 模型字段完整性。"""

    def test_product_table_exists(self, engine):
        """Product 表可创建。"""
        inspector = inspect(engine)
        assert "product" in inspector.get_table_names()

    def test_create_product_with_required_fields(self, engine):
        """必填字段：product_id/name/category/brand/description/base_price。"""
        with Session(engine) as session:
            product = Product(
                product_id="P001",
                name="索尼 WH-1000XM5 头戴式降噪耳机",
                category="耳机",
                brand="索尼",
                description="旗舰降噪头戴式耳机，30 小时续航",
                base_price=2299.0,
            )
            session.add(product)
            session.commit()
            session.refresh(product)

            assert product.product_id == "P001"
            assert product.name == "索尼 WH-1000XM5 头戴式降噪耳机"
            assert product.category == "耳机"
            assert product.brand == "索尼"
            assert product.base_price == 2299.0

    def test_product_default_status_active(self, engine):
        """status 默认 active。"""
        with Session(engine) as session:
            product = Product(
                product_id="P002",
                name="测试商品",
                category="测试",
                brand="测试品牌",
                description="测试",
                base_price=100.0,
            )
            session.add(product)
            session.commit()
            session.refresh(product)
            assert product.status == "active"

    def test_product_status_can_be_discontinued(self, engine):
        """status 可标记为 discontinued（下架）。"""
        with Session(engine) as session:
            product = Product(
                product_id="P003",
                name="下架商品",
                category="测试",
                brand="测试",
                description="已下架",
                base_price=50.0,
                status="discontinued",
            )
            session.add(product)
            session.commit()
            session.refresh(product)
            assert product.status == "discontinued"

    def test_product_name_and_category_indexed(self, engine):
        """name / category 字段有索引（spec 数据模型定义 index=True）。"""
        from app.business.models import Product as P
        # SQLModel Field(index=True) 在 SQLAlchemy 中应生成 index
        # 通过检查 __table__ columns 的 indexes 属性验证
        table = P.__table__
        indexed_cols = set()
        for idx in table.indexes:
            for col in idx.columns:
                indexed_cols.add(col.name)
        assert "name" in indexed_cols, "Product.name 应有索引"
        assert "category" in indexed_cols, "Product.category 应有索引"


class TestSKUModel:
    """AC-2: SKU 模型字段完整性 + 外键关联。"""

    def test_sku_table_exists(self, engine):
        """SKU 表可创建。"""
        inspector = inspect(engine)
        assert "sku" in inspector.get_table_names()

    def test_create_sku_with_required_fields(self, engine):
        """必填字段：sku_id/product_id/spec/price/stock。"""
        with Session(engine) as session:
            # 先建 Product（外键关联）
            product = Product(
                product_id="P001",
                name="测试耳机",
                category="耳机",
                brand="索尼",
                description="测试",
                base_price=2299.0,
            )
            session.add(product)
            session.flush()

            sku = SKU(
                sku_id="SKU001",
                product_id="P001",
                spec="黑色 标准版",
                price=2299.0,
                stock=100,
            )
            session.add(sku)
            session.commit()
            session.refresh(sku)

            assert sku.sku_id == "SKU001"
            assert sku.product_id == "P001"
            assert sku.spec == "黑色 标准版"
            assert sku.price == 2299.0
            assert sku.stock == 100

    def test_sku_default_status_active(self, engine):
        """sku_status 默认 active。"""
        with Session(engine) as session:
            product = Product(
                product_id="P002",
                name="测试",
                category="测试",
                brand="测试",
                description="测试",
                base_price=100.0,
            )
            session.add(product)
            session.flush()

            sku = SKU(
                sku_id="SKU002",
                product_id="P002",
                spec="规格",
                price=100.0,
                stock=10,
            )
            session.add(sku)
            session.commit()
            session.refresh(sku)
            assert sku.sku_status == "active"

    def test_sku_status_can_be_out_of_stock(self, engine):
        """sku_status 可标记为 out_of_stock。"""
        with Session(engine) as session:
            product = Product(
                product_id="P003",
                name="测试",
                category="测试",
                brand="测试",
                description="测试",
                base_price=100.0,
            )
            session.add(product)
            session.flush()

            sku = SKU(
                sku_id="SKU003",
                product_id="P003",
                spec="缺货规格",
                price=100.0,
                stock=0,
                sku_status="out_of_stock",
            )
            session.add(sku)
            session.commit()
            session.refresh(sku)
            assert sku.sku_status == "out_of_stock"

    def test_sku_product_id_indexed(self, engine):
        """product_id 字段有索引（spec 数据模型定义 index=True，用于按商品查 SKU）。"""
        from app.business.models import SKU as S
        table = S.__table__
        indexed_cols = set()
        for idx in table.indexes:
            for col in idx.columns:
                indexed_cols.add(col.name)
        assert "product_id" in indexed_cols, "SKU.product_id 应有索引"

    def test_one_product_multiple_skus(self, engine):
        """一个 Product 可对应多个 SKU（1:N 关系）。"""
        with Session(engine) as session:
            product = Product(
                product_id="P004",
                name="多规格商品",
                category="手机",
                brand="小米",
                description="多规格测试",
                base_price=4999.0,
            )
            session.add(product)
            session.flush()

            for i, (spec, price, stock) in enumerate([
                ("128GB 黑色", 4999.0, 50),
                ("256GB 黑色", 5499.0, 30),
                ("512GB 白色", 5999.0, 10),
            ]):
                sku = SKU(
                    sku_id=f"SKU00{i+4}",
                    product_id="P004",
                    spec=spec,
                    price=price,
                    stock=stock,
                )
                session.add(sku)

            session.commit()

            # 查询验证 1:N
            from sqlmodel import select
            stmt = select(SKU).where(SKU.product_id == "P004")
            skus = session.exec(stmt).all()
            assert len(skus) == 3
            assert {s.spec for s in skus} == {"128GB 黑色", "256GB 黑色", "512GB 白色"}
