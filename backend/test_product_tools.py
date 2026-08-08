"""test_product_tools — search_product 工具 + check_inventory 工具改造测试。

Source: plan/presale-kb step 4, 5
AC-4: search_product 工具按 keyword 搜索返回匹配商品（name/description 模糊匹配）
AC-5: search_product 工具按 category 精确过滤返回该品类商品
AC-6: search_product 工具无匹配时返回空列表（不报错）
+ check_inventory 工具改造为查真实 SKU 数据（替代 mock）
"""
import pytest
import pytest_asyncio
from sqlmodel import SQLModel
from sqlalchemy.ext.asyncio import create_async_engine, AsyncSession
from sqlalchemy.orm import sessionmaker

from app.business.models import Product, SKU
from app.business.backend import MockBackend
from app.business.seed import MOCK_PRODUCTS, MOCK_SKUS
from app.agent.tools import ToolDispatcher, TOOLS


@pytest_asyncio.fixture
async def dispatcher():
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

    backend = MockBackend(async_session)
    yield ToolDispatcher(backend)


# ============ TOOLS schema 验证 ============

class TestSearchProductSchema:
    """search_product 工具 schema 注册。"""

    def test_search_product_in_tools_list(self):
        """TOOLS 列表含 search_product。"""
        names = [t["function"]["name"] for t in TOOLS]
        assert "search_product" in names, "TOOLS 应包含 search_product"

    def test_search_product_schema_has_keyword_and_category(self):
        """search_product schema 含 keyword + category 参数（均可选）。"""
        search_tool = next(t for t in TOOLS if t["function"]["name"] == "search_product")
        props = search_tool["function"]["parameters"]["properties"]
        assert "keyword" in props
        assert "category" in props
        # required 应为空（两个都可选）
        assert search_tool["function"]["parameters"].get("required", []) == []

    def test_check_inventory_schema_has_optional_sku_id(self):
        """check_inventory schema 应含 sku_id（可选）。"""
        check_tool = next(t for t in TOOLS if t["function"]["name"] == "check_inventory")
        props = check_tool["function"]["parameters"]["properties"]
        assert "product_id" in props
        assert "sku_id" in props, "check_inventory 应支持 sku_id（plan step 4 改造）"
        # 只 product_id 必填
        assert "product_id" in check_tool["function"]["parameters"].get("required", [])
        assert "sku_id" not in check_tool["function"]["parameters"].get("required", [])


# ============ search_product 工具行为 (AC-4/AC-5/AC-6) ============

class TestSearchProductTool:
    """AC-4/AC-5/AC-6: search_product 工具行为。"""

    @pytest.mark.asyncio
    async def test_ac4_search_by_keyword_returns_matching_products(self, dispatcher):
        """AC-4: 按 keyword 搜索返回匹配商品（name 模糊匹配）。"""
        target = MOCK_PRODUCTS[0]
        keyword = target["name"][:3]
        result = await dispatcher.execute(
            tool_name="search_product",
            arguments={"keyword": keyword},
            user_id="userA",  # 售前工具不依赖 user_id，但接口要求传
        )
        assert result is not None
        assert "products" in result
        assert isinstance(result["products"], list)
        assert len(result["products"]) >= 1
        # 至少包含目标商品
        pids = [p["product_id"] for p in result["products"]]
        assert target["product_id"] in pids

    @pytest.mark.asyncio
    async def test_ac4_search_by_keyword_matches_description(self, dispatcher):
        """AC-4: keyword 也能匹配 description。"""
        # 取一个商品描述里的关键词
        target = MOCK_PRODUCTS[1]  # 小米 13 Ultra
        desc_keyword = target["description"][:3]  # "徕卡光"
        result = await dispatcher.execute(
            tool_name="search_product",
            arguments={"keyword": desc_keyword},
            user_id="userA",
        )
        assert result is not None
        pids = [p["product_id"] for p in result["products"]]
        assert target["product_id"] in pids

    @pytest.mark.asyncio
    async def test_ac5_search_by_category_returns_exact_category(self, dispatcher):
        """AC-5: 按 category 精确过滤返回该品类商品。"""
        target_cat = MOCK_PRODUCTS[0]["category"]  # "耳机"
        result = await dispatcher.execute(
            tool_name="search_product",
            arguments={"category": target_cat},
            user_id="userA",
        )
        assert result is not None
        assert len(result["products"]) >= 1
        for p in result["products"]:
            assert p["category"] == target_cat

    @pytest.mark.asyncio
    async def test_ac6_search_no_match_returns_empty_list(self, dispatcher):
        """AC-6: 无匹配返回空列表（不报错、不返回 None）。"""
        result = await dispatcher.execute(
            tool_name="search_product",
            arguments={"keyword": "zzz_no_such_product_zzz"},
            user_id="userA",
        )
        assert result is not None
        assert result["products"] == []

    @pytest.mark.asyncio
    async def test_ac6_search_with_invalid_category_returns_empty(self, dispatcher):
        """AC-6: 不存在的品类也返回空列表。"""
        result = await dispatcher.execute(
            tool_name="search_product",
            arguments={"category": "不存在的品类"},
            user_id="userA",
        )
        assert result is not None
        assert result["products"] == []

    @pytest.mark.asyncio
    async def test_search_combined_keyword_and_category(self, dispatcher):
        """keyword + category 同时过滤。"""
        target = MOCK_PRODUCTS[0]
        result = await dispatcher.execute(
            tool_name="search_product",
            arguments={
                "keyword": target["name"][:3],
                "category": target["category"],
            },
            user_id="userA",
        )
        assert result is not None
        assert len(result["products"]) >= 1
        for p in result["products"]:
            assert p["category"] == target["category"]

    @pytest.mark.asyncio
    async def test_search_no_args_returns_all_active_products(self, dispatcher):
        """无参数返回所有 active 商品。"""
        result = await dispatcher.execute(
            tool_name="search_product",
            arguments={},
            user_id="userA",
        )
        assert result is not None
        # MOCK_PRODUCTS 全是 active（5 个）
        assert len(result["products"]) == 5

    @pytest.mark.asyncio
    async def test_search_result_fields_complete(self, dispatcher):
        """search_product 返回的每个商品字段完整。"""
        result = await dispatcher.execute(
            tool_name="search_product",
            arguments={"keyword": MOCK_PRODUCTS[0]["name"][:3]},
            user_id="userA",
        )
        for p in result["products"]:
            assert "product_id" in p
            assert "name" in p
            assert "category" in p
            assert "brand" in p
            assert "base_price" in p
            assert "status" in p


# ============ check_inventory 工具改造 ============

class TestCheckInventoryTool:
    """check_inventory 工具从 mock 改为查真实 SKU 数据。"""

    @pytest.mark.asyncio
    async def test_check_inventory_returns_real_skus(self, dispatcher):
        """改造后：返回真实 SKU 列表，不再是硬编码 stock=100。"""
        pid = MOCK_PRODUCTS[0]["product_id"]
        result = await dispatcher.execute(
            tool_name="check_inventory",
            arguments={"product_id": pid},
            user_id="userA",
        )
        assert result is not None
        assert result["product_id"] == pid
        assert "skus" in result
        assert len(result["skus"]) >= 1
        # 验证不是 mock 的 stock=100
        # 取该商品真实 SKU 总数，对照返回的 skus 数量
        real_sku_count = sum(1 for s in MOCK_SKUS if s["product_id"] == pid)
        assert len(result["skus"]) == real_sku_count

    @pytest.mark.asyncio
    async def test_check_inventory_with_sku_id(self, dispatcher):
        """改造后：传 product_id + sku_id 返回单个 SKU。"""
        pid = MOCK_PRODUCTS[0]["product_id"]
        target_sku = next(s for s in MOCK_SKUS if s["product_id"] == pid)
        result = await dispatcher.execute(
            tool_name="check_inventory",
            arguments={"product_id": pid, "sku_id": target_sku["sku_id"]},
            user_id="userA",
        )
        assert result is not None
        assert len(result["skus"]) == 1
        assert result["skus"][0]["sku_id"] == target_sku["sku_id"]
        assert result["skus"][0]["stock"] == target_sku["stock"]

    @pytest.mark.asyncio
    async def test_check_inventory_no_longer_returns_mock_stock_100(self, dispatcher):
        """关键回归：不再返回 mock 的 stock=100 / in_stock=True。"""
        pid = MOCK_PRODUCTS[0]["product_id"]
        result = await dispatcher.execute(
            tool_name="check_inventory",
            arguments={"product_id": pid},
            user_id="userA",
        )
        # 旧 mock 返回 {product_id, in_stock, stock: 100}
        # 新实现应返回 {product_id, skus: [...]}
        assert "in_stock" not in result, "不应再有 in_stock 字段（mock 残留）"
        assert result.get("stock") != 100, "不应再返回硬编码 stock=100"
        assert "skus" in result, "应返回 skus 列表"

    @pytest.mark.asyncio
    async def test_check_inventory_sku_not_exist_returns_none(self, dispatcher):
        """AC-9: SKU 不存在 -> None。"""
        pid = MOCK_PRODUCTS[0]["product_id"]
        result = await dispatcher.execute(
            tool_name="check_inventory",
            arguments={"product_id": pid, "sku_id": "SKU_NOT_EXIST"},
            user_id="userA",
        )
        assert result is None

    @pytest.mark.asyncio
    async def test_check_inventory_product_not_exist_returns_none(self, dispatcher):
        """商品不存在 -> None。"""
        result = await dispatcher.execute(
            tool_name="check_inventory",
            arguments={"product_id": "P_NOT_EXIST"},
            user_id="userA",
        )
        assert result is None
