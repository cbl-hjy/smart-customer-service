"""GraphRAG 知识图谱测试。

覆盖:
- KnowledgeGraph 基础操作（add_entity / add_relation / add_constraint / save / load）
- 实体抽取（extract_entities_constraints）— mock LLM
- 抽取质量校验（validate_entity_consistency / validate_constraint_closure）
- 指纹缓存（ExtractionCache）
- entity-linking（规则+向量）
- 图遍历（graph_traverse）— max_hops / top_k / fail-open

Source: plan/graphrag-multi-hop step 4-9
"""
import os
import json
import pytest
import tempfile
from unittest.mock import patch, MagicMock

# 设置 HF 镜像（必须在 app import 之前）
os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
os.environ.setdefault("HF_HUB_DOWNLOAD_TIMEOUT", "60")

import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


# ── Behavior 1: KnowledgeGraph 基础操作 ──
# Source: plan/graphrag-multi-hop step 4

def test_knowledge_graph_basic_ops():
    """KnowledgeGraph 能添加实体/关系/约束，并持久化到 JSON 再加载。"""
    from app.rag.graph import KnowledgeGraph

    kg = KnowledgeGraph()

    kg.add_entity("钻石会员", entity_type="member_level", source_chunks=["chunk_1"])
    kg.add_entity("TechPro", entity_type="brand", source_chunks=["chunk_2"])
    kg.add_entity("30天退换货", entity_type="policy", source_chunks=["chunk_1"])

    kg.add_relation("钻石会员", "享有", "30天退换货", source_chunk="chunk_1")

    kg.add_constraint("钻石会员", attr="退换货期限", value="30天",
                      operator=">=", priority="high",
                      source_text="钻石会员退换货期限延长至30天")

    entities = kg.get_entities()
    assert "钻石会员" in entities
    assert "TechPro" in entities
    assert len(entities) == 3

    relations = kg.get_relations("钻石会员")
    assert any(r["target"] == "30天退换货" and r["relation"] == "享有" for r in relations)

    constraints = kg.get_constraints("钻石会员")
    assert len(constraints) == 1
    assert constraints[0]["attr"] == "退换货期限"
    assert constraints[0]["value"] == "30天"

    with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False) as f:
        tmp_path = f.name

    try:
        kg.save(tmp_path)
        assert os.path.exists(tmp_path)

        kg2 = KnowledgeGraph.load(tmp_path)
        entities2 = kg2.get_entities()
        assert "钻石会员" in entities2
        assert "TechPro" in entities2

        relations2 = kg2.get_relations("钻石会员")
        assert any(r["target"] == "30天退换货" for r in relations2)

        constraints2 = kg2.get_constraints("钻石会员")
        assert len(constraints2) == 1
        assert constraints2[0]["value"] == "30天"
    finally:
        os.unlink(tmp_path)


# ── Behavior 2: ExtractionCache 指纹缓存 ──
# Source: plan/graphrag-multi-hop step 4

def test_extraction_cache_hit_miss():
    """ExtractionCache 能按 chunk_hash 缓存抽取结果，命中返回数据，未命中返回 None。"""
    from app.rag.graph import ExtractionCache

    with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False) as f:
        tmp_path = f.name

    try:
        cache = ExtractionCache(tmp_path)

        result = cache.get("hash_123")
        assert result is None

        extraction = {
            "entities": [{"name": "钻石会员", "type": "member_level"}],
            "constraints": [{"entity": "钻石会员", "attr": "退换货期限", "value": "30天"}],
            "relations": [],
        }
        cache.set("hash_123", extraction)

        result = cache.get("hash_123")
        assert result is not None
        assert len(result["entities"]) == 1
        assert result["entities"][0]["name"] == "钻石会员"

        cache2 = ExtractionCache(tmp_path)
        result2 = cache2.get("hash_123")
        assert result2 is not None
        assert result2["entities"][0]["name"] == "钻石会员"
    finally:
        os.unlink(tmp_path)


def test_extraction_cache_different_hash():
    """不同 chunk_hash 对应不同抽取结果。"""
    from app.rag.graph import ExtractionCache

    with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False) as f:
        tmp_path = f.name

    try:
        cache = ExtractionCache(tmp_path)
        cache.set("hash_A", {"entities": [{"name": "A"}], "constraints": [], "relations": []})
        cache.set("hash_B", {"entities": [{"name": "B"}], "constraints": [], "relations": []})

        assert cache.get("hash_A")["entities"][0]["name"] == "A"
        assert cache.get("hash_B")["entities"][0]["name"] == "B"
    finally:
        os.unlink(tmp_path)


# ── Behavior 3: 实体抽取（mock LLM）──
# Source: plan/graphrag-multi-hop step 4

def test_extract_entities_constraints_success():
    """extract_entities_constraints 调用 LLM 返回 JSON，正确解析为 entities/constraints/relations。"""
    from app.rag.graph import extract_entities_constraints

    # Mock LLM 返回的 JSON
    mock_response = {
        "entities": [
            {"name": "钻石会员", "type": "member_level", "source_text": "钻石会员退换货期限延长至30天"},
            {"name": "30天退换货", "type": "policy", "source_text": "钻石会员退换货期限延长至30天"},
        ],
        "constraints": [
            {"entity": "钻石会员", "attr": "退换货期限", "value": "30天",
             "operator": ">=", "priority": "high", "source_text": "钻石会员退换货期限延长至30天"},
        ],
        "relations": [
            {"head": "钻石会员", "relation": "享有", "tail": "30天退换货",
             "source_text": "钻石会员退换货期限延长至30天"},
        ],
    }

    with patch("app.rag.graph._call_llm_for_extraction", return_value=mock_response):
        result = extract_entities_constraints("钻石会员退换货期限延长至30天", "chunk_1")

    assert "entities" in result
    assert "constraints" in result
    assert "relations" in result
    assert len(result["entities"]) == 2
    assert result["entities"][0]["name"] == "钻石会员"
    assert len(result["constraints"]) == 1
    assert result["constraints"][0]["value"] == "30天"
    assert len(result["relations"]) == 1
    assert result["relations"][0]["head"] == "钻石会员"


def test_extract_entities_constraints_llm_failure_fail_open():
    """LLM 返回非 JSON 或异常时，fail-open 返回空抽取结果（不阻塞 ingest）。"""
    from app.rag.graph import extract_entities_constraints

    # Mock LLM 抛异常
    with patch("app.rag.graph._call_llm_for_extraction", side_effect=Exception("API 限流")):
        result = extract_entities_constraints("任意文本", "chunk_1")

    assert result is not None
    assert result["entities"] == []
    assert result["constraints"] == []
    assert result["relations"] == []


def test_apply_extraction_to_graph():
    """抽取结果能正确填充到 KnowledgeGraph。"""
    from app.rag.graph import KnowledgeGraph, apply_extraction_to_graph

    extraction = {
        "entities": [
            {"name": "钻石会员", "type": "member_level", "source_text": "..."},
            {"name": "TechPro", "type": "brand", "source_text": "..."},
        ],
        "constraints": [
            {"entity": "钻石会员", "attr": "退换货期限", "value": "30天",
             "operator": ">=", "priority": "high", "source_text": "..."},
        ],
        "relations": [
            {"head": "钻石会员", "relation": "享有", "tail": "30天退换", "source_text": "..."},
        ],
    }

    kg = KnowledgeGraph()
    apply_extraction_to_graph(kg, extraction, chunk_id="chunk_1")

    assert "钻石会员" in kg.get_entities()
    assert "TechPro" in kg.get_entities()

    constraints = kg.get_constraints("钻石会员")
    assert len(constraints) == 1
    assert constraints[0]["value"] == "30天"

    relations = kg.get_relations("钻石会员")
    assert any(r["target"] == "30天退换" for r in relations)

    # source_chunks 应记录 chunk_1
    assert "chunk_1" in kg.get_source_chunks("钻石会员")


# ── Behavior 4: 抽取质量校验 ──
# Source: plan/graphrag-multi-hop step 5

def test_validate_entity_consistency():
    """实体一致性：抽出的实体名在 source_text 里能找到。"""
    from app.rag.graph import validate_entity_consistency

    extraction = {
        "entities": [
            {"name": "钻石会员", "type": "member_level", "source_text": "钻石会员退换货期限延长至30天"},
            {"name": "不存在的实体", "type": "unknown", "source_text": "完全无关的文本"},
        ],
        "constraints": [],
        "relations": [],
    }
    result = validate_entity_consistency(extraction)
    # "钻石会员" 在 source_text 里 → True
    # "不存在的实体" 不在 source_text 里 → False
    assert result["total"] == 2
    assert result["passed"] == 1
    assert result["rate"] == 0.5


def test_validate_constraint_closure():
    """约束闭合性：constraint.entity 必须在 entities 列表里。"""
    from app.rag.graph import validate_constraint_closure

    extraction = {
        "entities": [
            {"name": "钻石会员", "type": "member_level"},
        ],
        "constraints": [
            {"entity": "钻石会员", "attr": "退换货期限", "value": "30天"},  # 闭合
            {"entity": "金卡会员", "attr": "退换货期限", "value": "15天"},   # 不闭合
        ],
        "relations": [],
    }
    result = validate_constraint_closure(extraction)
    assert result["total"] == 2
    assert result["passed"] == 1
    assert result["rate"] == 0.5
    assert result["closure_rate"] == 0.5


def test_validate_extraction_full():
    """综合校验：返回实体一致性 + 约束闭合性 + 冲突检测。"""
    from app.rag.graph import validate_extraction

    extraction = {
        "entities": [
            {"name": "钻石会员", "type": "member_level", "source_text": "钻石会员退换货期限延长至30天"},
        ],
        "constraints": [
            {"entity": "钻石会员", "attr": "退换货期限", "value": "30天", "priority": "high", "source_text": "..."},
        ],
        "relations": [],
    }
    report = validate_extraction(extraction)
    assert "entity_consistency" in report
    assert "constraint_closure" in report
    assert "conflicts" in report
    assert report["entity_consistency"]["rate"] == 1.0
    assert report["constraint_closure"]["closure_rate"] == 1.0
    assert len(report["conflicts"]) == 0


# ── Behavior 5: entity-linking + 图遍历 ──
# Source: plan/graphrag-multi-hop step 8

def test_entity_linking_rule_match():
    """entity_linking 用规则匹配已知实体（会员等级/品牌/问题类型）。"""
    from app.rag.graph import KnowledgeGraph, entity_linking

    kg = KnowledgeGraph()
    kg.add_entity("钻石会员", entity_type="member_level", source_chunks=["c1"])
    kg.add_entity("TechPro", entity_type="brand", source_chunks=["c2"])
    kg.add_entity("质量问题", entity_type="issue_type", source_chunks=["c3"])

    # query 含"钻石会员" → 命中
    hits = entity_linking("我是钻石会员买了TechPro耳机有质量问题", kg)
    assert "钻石会员" in hits
    assert "TechPro" in hits
    assert "质量问题" in hits


def test_entity_linking_no_match_single_hop():
    """单跳问题（不含已知实体）→ entity_linking 返回空集（零退化保证）。"""
    from app.rag.graph import KnowledgeGraph, entity_linking

    kg = KnowledgeGraph()
    kg.add_entity("钻石会员", entity_type="member_level", source_chunks=["c1"])

    # "退款多久到账" 不含任何已知实体 → 空集
    hits = entity_linking("退款多久到账", kg)
    assert len(hits) == 0


def test_graph_traverse_basic():
    """graph_traverse 从命中实体出发，BFS 遍历返回关联 chunk_id 列表 + 约束。"""
    from app.rag.graph import KnowledgeGraph, graph_traverse

    kg = KnowledgeGraph()
    kg.add_entity("钻石会员", entity_type="member_level", source_chunks=["c1"])
    kg.add_entity("30天退换货", entity_type="policy", source_chunks=["c1"])
    kg.add_entity("TechPro", entity_type="brand", source_chunks=["c2"])
    kg.add_relation("钻石会员", "享有", "30天退换货", source_chunk="c1")
    kg.add_constraint("钻石会员", attr="退换货期限", value="30天",
                      operator=">=", priority="high", source_text="...")

    result = graph_traverse(["钻石会员"], kg, max_hops=2, top_k=5)

    # 返回关联的 chunk_id 列表
    assert "c1" in result["chunk_ids"]

    # 返回关联的约束清单
    assert len(result["constraints"]) >= 1
    assert result["constraints"][0]["value"] == "30天"


def test_graph_traverse_fail_open():
    """graph_traverse 异常时返回空结果，绝不抛异常（Critic reservation 要求）。"""
    from app.rag.graph import graph_traverse

    # 传 None 作为 graph → 必须返回空，不抛异常
    result = graph_traverse(["钻石会员"], None, max_hops=2, top_k=5)
    assert result["chunk_ids"] == []
    assert result["constraints"] == []


def test_graph_traverse_empty_entities():
    """空实体列表 → 返回空结果。"""
    from app.rag.graph import KnowledgeGraph, graph_traverse

    kg = KnowledgeGraph()
    result = graph_traverse([], kg, max_hops=2, top_k=5)
    assert result["chunk_ids"] == []
    assert result["constraints"] == []
