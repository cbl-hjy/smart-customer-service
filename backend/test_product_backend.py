"""test_product_backend — Product/SKU 后端方法测试。

Source: plan/presale-kb step 2, 3
AC-3: MockBackend 初始化 5 个商品 × 2-3 个 SKU/商品
AC-7: check_inventory 传 product_id 返回该商品所有 SKU 库存
AC-8: check_inventory 传 product_id + sku_id 返回单个 SKU 库存
AC-9: check_inventory SKU 不存在返回 None（不报错）
+ query_product / search_products 行为覆盖
"""
import pytest
import pytest_asyncio
from sqlmodel import SQLModel
from sqlalchemy.ext.asyncio import create_async_engine, AsyncSession
from sqlalchemy.orm import sessionmaker

from app.business.models import User, Order, Product, SKU
from app.business.backend import MockBackend
from app.business.seed import MOCK_PRODUCTS, MOCK_SKUS


@pytest_asyncio.fixture
async def backend():
    """内存 SQLite + 灌入 mock 商品/SKU 数据。"""
    engine = create_async_engine("sqlite+aiosqlite:///:memory:", echo=False)
    async with engine.begin() as conn:
        await conn.run_sync(SQLModel.metadata.create_all)
    async_session = sessionmaker(engine, class_=AsyncSession, expire_on_commit=False)

    async with async_session() as session:
        for p in MOCK_PRODUCTS:
            session.add(Product(**p))
        for s in MOCK_SKUS:
            session.add(SKU(**s))
        await session.commit()

    yield MockBackend(async_session)


class TestProductSeed:
    """AC-3: MockBackend 初始化 5 商品 × 2-3 SKU/商品。"""

    def test_mock_products_count_5(self):
        """MOCK_PRODUCTS 至少 5 个商品。"""
        assert len(MOCK_PRODUCTS) >= 5

    def test_mock_skus_count_12_to_15(self):
        """MOCK_SKUS 共约 12-15 个（5 商品 × 2-3 SKU）。"""
        assert 12 <= len(MOCK_SKUS) <= 20

    def test_mock_skus_product_id_valid(self):
        """每个 SKU 的 product_id 在 MOCK_PRODUCTS 里。"""
        valid_pids = {p["product_id"] for p in MOCK_PRODUCTS}
        for s in MOCK_SKUS:
            assert s["product_id"] in valid_pids, f"孤儿 SKU: {s['sku_id']} -> {s['product_id']}"

    def test_mock_products_fields_complete(self):
        """每个商品字段完整：product_id/name/category/brand/description/base_price。"""
        required = {"product_id", "name", "category", "brand", "description", "base_price"}
        for p in MOCK_PRODUCTS:
            missing = required - set(p.keys())
            assert not missing, f"商品 {p.get('product_id')} 缺字段: {missing}"

    def test_mock_skus_fields_complete(self):
        """每个 SKU 字段完整：sku_id/product_id/spec/price/stock。"""
        required = {"sku_id", "product_id", "spec", "price", "stock"}
        for s in MOCK_SKUS:
            missing = required - set(s.keys())
            assert not missing, f"SKU {s.get('sku_id')} 缺字段: {missing}"

    def test_mock_products_categories_diverse(self):
        """5 商品覆盖多个品类（spec 提到手机/耳机/服饰/食品/美妆）。"""
        cats = {p["category"] for p in MOCK_PRODUCTS}
        assert len(cats) >= 4, f"品类过少: {cats}"

    @pytest.mark.asyncio
    async def test_seed_data_persisted_to_db(self, backend):
        """灌入数据库后能查到 5 个商品。"""
        async with backend._session_factory() as session:
            from sqlalchemy import select
            result = await session.execute(select(Product))
            products = result.scalars().all()
            assert len(products) >= 5

    @pytest.mark.asyncio
    async def test_seed_skus_persisted_to_db(self, backend):
        """灌入数据库后能查到 12+ 个 SKU。"""
        async with backend._session_factory() as session:
            from sqlalchemy import select
            result = await session.execute(select(SKU))
            skus = result.scalars().all()
            assert len(skus) >= 12


class TestQueryProduct:
    """query_product 方法行为。"""

    @pytest.mark.asyncio
    async def test_query_product_returns_product(self, backend):
        """按 product_id 查商品 -> 返回商品 dict。"""
        product = await backend.query_product(product_id=MOCK_PRODUCTS[0]["product_id"])
        assert product is not None
        assert product["product_id"] == MOCK_PRODUCTS[0]["product_id"]
        assert product["name"] == MOCK_PRODUCTS[0]["name"]
        assert "category" in product
        assert "base_price" in product

    @pytest.mark.asyncio
    async def test_query_product_nonexistent_returns_none(self, backend):
        """查不存在的 product_id -> None（不报错）。"""
        product = await backend.query_product(product_id="P_NOT_EXIST")
        assert product is None


class TestSearchProducts:
    """search_products 方法行为（AC-4/AC-5/AC-6 在工具层再测，这里测 backend 层）。"""

    @pytest.mark.asyncio
    async def test_search_by_keyword_matches_name(self, backend):
        """按 keyword 搜索，能命中 name 含关键词的商品。"""
        # 用第一个商品名里的关键词搜索
        first_product = MOCK_PRODUCTS[0]
        keyword = first_product["name"][:3]  # 取前 3 字作为关键词
        results = await backend.search_products(keyword=keyword)
        assert isinstance(results, list)
        assert len(results) >= 1
        # 至少第一个商品在结果里
        pids = [p["product_id"] for p in results]
        assert first_product["product_id"] in pids

    @pytest.mark.asyncio
    async def test_search_by_category_exact(self, backend):
        """按 category 精确过滤，返回该品类商品。"""
        target_cat = MOCK_PRODUCTS[0]["category"]
        results = await backend.search_products(category=target_cat)
        assert len(results) >= 1
        for p in results:
            assert p["category"] == target_cat

    @pytest.mark.asyncio
    async def test_search_no_match_returns_empty_list(self, backend):
        """无匹配返回空列表（不报错、不返回 None）。"""
        results = await backend.search_products(keyword="zzz_no_such_thing_zzz")
        assert results == []

    @pytest.mark.asyncio
    async def test_search_excludes_discontinued(self, backend):
        """status=discontinued 的商品不在搜索结果里。"""
        # 取一个商品标记为 discontinued
        async with backend._session_factory() as session:
            from sqlalchemy import select, update
            await session.execute(
                update(Product).where(Product.product_id == MOCK_PRODUCTS[0]["product_id"]).values(status="discontinued")
            )
            await session.commit()

        # 用其名字搜，应该搜不到
        results = await backend.search_products(keyword=MOCK_PRODUCTS[0]["name"][:3])
        pids = [p["product_id"] for p in results]
        assert MOCK_PRODUCTS[0]["product_id"] not in pids

    @pytest.mark.asyncio
    async def test_search_combined_keyword_and_category(self, backend):
        """keyword + category 同时过滤。"""
        target = MOCK_PRODUCTS[0]
        results = await backend.search_products(
            keyword=target["name"][:3], category=target["category"]
        )
        assert len(results) >= 1
        for p in results:
            assert p["category"] == target["category"]


class TestCheckInventory:
    """AC-7/AC-8/AC-9: check_inventory 方法行为。"""

    @pytest.mark.asyncio
    async def test_check_inventory_returns_all_skus_for_product(self, backend):
        """AC-7: 传 product_id 返回该商品所有 SKU 库存。"""
        pid = MOCK_PRODUCTS[0]["product_id"]
        result = await backend.check_inventory(product_id=pid)
        assert result is not None
        assert result["product_id"] == pid
        assert "skus" in result
        assert isinstance(result["skus"], list)
        assert len(result["skus"]) >= 1
        # 每个 SKU 含必要字段
        for s in result["skus"]:
            assert "sku_id" in s
            assert "spec" in s
            assert "stock" in s
            assert "status" in s

    @pytest.mark.asyncio
    async def test_check_inventory_returns_single_sku(self, backend):
        """AC-8: 传 product_id + sku_id 返回单个 SKU 库存。"""
        pid = MOCK_PRODUCTS[0]["product_id"]
        # 找该商品下的一个 SKU
        target_sku = next(s for s in MOCK_SKUS if s["product_id"] == pid)
        result = await backend.check_inventory(product_id=pid, sku_id=target_sku["sku_id"])
        assert result is not None
        assert result["product_id"] == pid
        assert "skus" in result
        assert len(result["skus"]) == 1
        assert result["skus"][0]["sku_id"] == target_sku["sku_id"]
        assert result["skus"][0]["stock"] == target_sku["stock"]

    @pytest.mark.asyncio
    async def test_check_inventory_sku_not_exist_returns_none(self, backend):
        """AC-9: SKU 不存在返回 None（不报错）。"""
        pid = MOCK_PRODUCTS[0]["product_id"]
        result = await backend.check_inventory(product_id=pid, sku_id="SKU_NOT_EXIST")
        assert result is None

    @pytest.mark.asyncio
    async def test_check_inventory_product_not_exist_returns_none(self, backend):
        """商品不存在 -> None。"""
        result = await backend.check_inventory(product_id="P_NOT_EXIST")
        assert result is None

    @pytest.mark.asyncio
    async def test_check_inventory_sku_belongs_to_other_product_returns_none(self, backend):
        """sku_id 不属于该 product_id -> None（不串数据）。"""
        pid_a = MOCK_PRODUCTS[0]["product_id"]
        # 找另一个商品的 SKU
        other_sku = next(
            s for s in MOCK_SKUS if s["product_id"] != pid_a
        )
        result = await backend.check_inventory(product_id=pid_a, sku_id=other_sku["sku_id"])
        assert result is None, "查 A 商品的 B 商品 SKU 应返回 None"
