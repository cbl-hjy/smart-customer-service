"""GraphRAG 知识图谱 — 实体关系图 + 结构化约束。

为什么用 networkx 而非 neo4j：
  - 知识库规模小（百级 chunk），内存图遍历性能足够
  - JSON 持久化可读可改（支持人工修正抽取结果）
  - 无需引入外部图数据库依赖

核心数据结构：
  - 节点 = 实体（name, type, source_chunks, constraints）
  - 边 = 关系（head → tail, relation_type, source_chunk）
  - 约束 = 挂载在实体节点上的属性（attr/value/operator/priority/source_text）

Source: plan/graphrag-multi-hop step 4-9
"""
import os
import json
import hashlib
import logging
from typing import List, Dict, Any, Optional, Set

import networkx as nx

logger = logging.getLogger(__name__)


class KnowledgeGraph:
    """实体关系图 + 结构化约束，基于 networkx。

    节点 = 实体（name 作为 id），属性：
      - entity_type: member_level / brand / issue_type / policy ...
      - source_chunks: [chunk_id, ...] 该实体出现在哪些 chunk 中
      - constraints: [{attr, value, operator, priority, source_text}, ...]

    边 = 关系（head → tail），属性：
      - relation: 关系类型（如"享有"、"提供专属"）
      - source_chunk: 该关系来自哪个 chunk
    """

    def __init__(self):
        self._graph = nx.Graph()

    def add_entity(self, name: str, entity_type: str = "unknown",
                   source_chunks: Optional[List[str]] = None):
        """添加实体节点。已存在则合并 source_chunks。"""
        if name in self._graph:
            # 合并 source_chunks
            existing = self._graph.nodes[name].get("source_chunks", [])
            if source_chunks:
                merged = list(set(existing) | set(source_chunks))
                self._graph.nodes[name]["source_chunks"] = merged
        else:
            self._graph.add_node(
                name,
                entity_type=entity_type,
                source_chunks=source_chunks or [],
                constraints=[],
            )

    def add_relation(self, head: str, relation: str, tail: str,
                     source_chunk: str = ""):
        """添加关系边。head/tail 必须已存在（否则自动创建为 unknown 类型）。"""
        if head not in self._graph:
            self.add_entity(head)
        if tail not in self._graph:
            self.add_entity(tail)
        self._graph.add_edge(head, tail, relation=relation, source_chunk=source_chunk)

    def add_constraint(self, entity: str, attr: str, value: str,
                       operator: str = ">=", priority: str = "normal",
                       source_text: str = ""):
        """给实体添加结构化约束。"""
        if entity not in self._graph:
            self.add_entity(entity)
        constraints = self._graph.nodes[entity].get("constraints", [])
        constraints.append({
            "attr": attr,
            "value": value,
            "operator": operator,
            "priority": priority,
            "source_text": source_text,
        })
        self._graph.nodes[entity]["constraints"] = constraints

    def get_entities(self) -> List[str]:
        """返回所有实体名。"""
        return list(self._graph.nodes())

    def get_relations(self, entity: str) -> List[Dict[str, Any]]:
        """返回与 entity 相连的关系列表。"""
        if entity not in self._graph:
            return []
        result = []
        for neighbor in self._graph.neighbors(entity):
            edge_data = self._graph.edges[entity, neighbor]
            result.append({
                "target": neighbor,
                "relation": edge_data.get("relation", ""),
                "source_chunk": edge_data.get("source_chunk", ""),
            })
        return result

    def get_constraints(self, entity: str) -> List[Dict[str, Any]]:
        """返回 entity 的约束列表。"""
        if entity not in self._graph:
            return []
        return self._graph.nodes[entity].get("constraints", [])

    def get_entity_type(self, entity: str) -> str:
        """返回实体类型。"""
        if entity not in self._graph:
            return "unknown"
        return self._graph.nodes[entity].get("entity_type", "unknown")

    def get_source_chunks(self, entity: str) -> List[str]:
        """返回实体关联的 chunk_id 列表。"""
        if entity not in self._graph:
            return []
        return self._graph.nodes[entity].get("source_chunks", [])

    def save(self, path: str):
        """持久化到 JSON 文件（networkx node_link_data 格式）。"""
        data = nx.node_link_data(self._graph)
        os.makedirs(os.path.dirname(path) if os.path.dirname(path) else ".", exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)

    @classmethod
    def load(cls, path: str) -> "KnowledgeGraph":
        """从 JSON 文件加载图。文件损坏时抛异常，由调用方决定是否重建。"""
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        kg = cls()
        kg._graph = nx.node_link_graph(data)
        return kg

    @property
    def node_count(self) -> int:
        return self._graph.number_of_nodes()

    @property
    def edge_count(self) -> int:
        return self._graph.number_of_edges()


class ExtractionCache:
    """chunk_hash → 抽取结果缓存，支持增量抽取（只重抽变更的 chunk）。

    持久化为 JSON 文件：{hash: {entities, constraints, relations}}。
    """

    def __init__(self, path: str):
        self._path = path
        self._cache: Dict[str, Any] = {}
        self._load()

    def _load(self):
        """从文件加载缓存。文件不存在或损坏时返回空字典（fail-open）。"""
        if os.path.exists(self._path):
            try:
                with open(self._path, "r", encoding="utf-8") as f:
                    self._cache = json.load(f)
            except (json.JSONDecodeError, OSError) as e:
                logger.warning(f"ExtractionCache 加载失败（降级为空缓存）: {e}")
                self._cache = {}

    def get(self, chunk_hash: str) -> Optional[Dict[str, Any]]:
        """返回缓存的抽取结果，未命中返回 None。"""
        return self._cache.get(chunk_hash)

    def set(self, chunk_hash: str, extraction: Dict[str, Any]):
        """存入抽取结果并持久化。"""
        self._cache[chunk_hash] = extraction
        self._save()

    def _save(self):
        """持久化到 JSON 文件。"""
        os.makedirs(os.path.dirname(self._path) if os.path.dirname(self._path) else ".", exist_ok=True)
        with open(self._path, "w", encoding="utf-8") as f:
            json.dump(self._cache, f, ensure_ascii=False, indent=2)

    def __len__(self):
        return len(self._cache)

    def clear(self):
        self._cache = {}
        self._save()


def compute_chunk_hash(text: str) -> str:
    """计算 chunk 文本的内容指纹（MD5），用于增量抽取去重。"""
    return hashlib.md5(text.encode("utf-8")).hexdigest()


# ── 实体抽取 ──

# spec/rag-closure Task 2: 扩展 entity_type + few-shot 提升节点密度（目标 ≥100 节点）
_EXTRACTION_PROMPT = """你是一个信息抽取专家。从以下电商客服知识库文本中抽取实体、结构化约束和关系。

文本：
{chunk_text}

请以 JSON 格式返回，schema 如下：
{{
  "entities": [
    {{"name": "实体名", "type": "member_level|brand|issue_type|policy|product|service|fee_type|time_limit|document|channel", "source_text": "该实体出现的原文片段"}}
  ],
  "constraints": [
    {{"entity": "实体名", "attr": "属性名（如退换货期限/运费/质保期/手续费/时效）", "value": "属性值", "operator": ">=|<=|=|!=|>", "priority": "high|normal|low", "source_text": "约束出现的原文片段"}}
  ],
  "relations": [
    {{"head": "实体名", "relation": "关系类型（如享有/提供专属/适用/承担/需提供/限时）", "tail": "目标实体名", "source_text": "关系出现的原文片段"}}
  ]
}}

entity_type 说明：
- member_level: 会员等级（如普通会员/银卡/金卡/钻石会员）
- brand: 品牌（如 TechPro/EcoMax）
- issue_type: 问题类型（如质量问题/退款问题/物流破损）
- policy: 政策条款（如七天无理由/假一赔十/价格保护）
- product: 产品品类（如电子产品/服装/食品）
- service: 客服服务（如上门取件/换货服务/售后维修/客服热线）
- fee_type: 费用类型（如运费/手续费/退款金额/邮费/保价费）
- time_limit: 时限（如7天/15天/48小时/3个工作日）
- document: 凭证单据（如发票/订单号/快递单号/退款凭证/保修卡）
- channel: 办理渠道（如官方APP/客服热线/线下门店/在线客服）

抽取要求：
1. 只抽取文本中明确出现的实体/约束/关系，不要编造
2. source_text 必须是原文中的连续片段
3. 每个包含规则/政策/流程的 chunk 尽量抽取 1-3 个实体（除非纯描述性文本无实体）
4. 同一实体在不同 chunk 出现可重复抽取（后续合并去重）
5. 时限、金额、费用类实体优先抽取为对应类型（time_limit/fee_type），不要归到 policy
6. 没有实体/约束/关系时返回空数组
7. 返回纯 JSON，不要有其他文字

示例1（refund 领域）：
文本：七天无理由退货需在签收后7天内申请，退款金额按实付价格退还，运费由买家承担。
输出：
{{
  "entities": [
    {{"name": "七天无理由退货", "type": "policy", "source_text": "七天无理由退货"}},
    {{"name": "7天", "type": "time_limit", "source_text": "签收后7天内"}},
    {{"name": "退款金额", "type": "fee_type", "source_text": "退款金额按实付价格"}},
    {{"name": "运费", "type": "fee_type", "source_text": "运费由买家承担"}}
  ],
  "constraints": [
    {{"entity": "七天无理由退货", "attr": "申请期限", "value": "7天", "operator": "<=", "priority": "high", "source_text": "签收后7天内申请"}},
    {{"entity": "退款金额", "attr": "计算方式", "value": "实付价格", "operator": "=", "priority": "high", "source_text": "退款金额按实付价格退还"}},
    {{"entity": "运费", "attr": "承担方", "value": "买家", "operator": "=", "priority": "normal", "source_text": "运费由买家承担"}}
  ],
  "relations": [
    {{"head": "七天无理由退货", "relation": "需提供", "tail": "退款金额", "source_text": "七天无理由退货需在签收后7天内申请"}}
  ]
}}

示例2（logistics 领域）：
文本：顺丰快递发货后48小时内送达，支持官方APP查询物流，破损件需提供快递单号申请售后。
输出：
{{
  "entities": [
    {{"name": "顺丰快递", "type": "channel", "source_text": "顺丰快递"}},
    {{"name": "48小时", "type": "time_limit", "source_text": "48小时内送达"}},
    {{"name": "官方APP", "type": "channel", "source_text": "官方APP查询物流"}},
    {{"name": "快递单号", "type": "document", "source_text": "快递单号"}},
    {{"name": "破损件", "type": "issue_type", "source_text": "破损件"}}
  ],
  "constraints": [
    {{"entity": "顺丰快递", "attr": "送达时效", "value": "48小时", "operator": "<=", "priority": "high", "source_text": "48小时内送达"}}
  ],
  "relations": [
    {{"head": "破损件", "relation": "需提供", "tail": "快递单号", "source_text": "破损件需提供快递单号"}}
  ]
}}"""

_EMPTY_EXTRACTION = {"entities": [], "constraints": [], "relations": []}


def _call_llm_for_extraction(chunk_text: str) -> Dict[str, Any]:
    """调用 DeepSeek 抽取实体/约束/关系，返回 JSON dict。

    被设计为可独立 mock（测试里 patch 这个函数）。
    生产实现用 DeepSeek response_format=json_object。
    """
    from app.rag.generation import get_client
    from app.config import DEEPSEEK_MODEL

    client = get_client()
    response = client.chat.completions.create(
        model=DEEPSEEK_MODEL,
        messages=[
            {"role": "system", "content": "你是一个信息抽取专家，只返回JSON。"},
            {"role": "user", "content": _EXTRACTION_PROMPT.format(chunk_text=chunk_text)},
        ],
        temperature=0.0,
        response_format={"type": "json_object"},
    )
    return json.loads(response.choices[0].message.content)


def extract_entities_constraints(chunk_text: str, chunk_id: str = "") -> Dict[str, Any]:
    """从 chunk 文本抽取实体/约束/关系。

    fail-open：LLM 异常/返回非 JSON 时返回空抽取结果，不阻塞 ingest。
    """
    try:
        result = _call_llm_for_extraction(chunk_text)
        # 校验返回结构
        if not isinstance(result, dict):
            return dict(_EMPTY_EXTRACTION)
        return {
            "entities": result.get("entities", []),
            "constraints": result.get("constraints", []),
            "relations": result.get("relations", []),
        }
    except Exception as e:
        logger.warning(f"实体抽取失败（fail-open，chunk_id={chunk_id}）: {e}")
        return dict(_EMPTY_EXTRACTION)


def apply_extraction_to_graph(kg: KnowledgeGraph, extraction: Dict[str, Any], chunk_id: str = ""):
    """把抽取结果填充到 KnowledgeGraph。"""
    # 实体
    for ent in extraction.get("entities", []):
        name = ent.get("name", "").strip()
        if name:
            kg.add_entity(
                name,
                entity_type=ent.get("type", "unknown"),
                source_chunks=[chunk_id] if chunk_id else [],
            )

    # 约束
    for con in extraction.get("constraints", []):
        entity = con.get("entity", "").strip()
        if entity:
            kg.add_constraint(
                entity,
                attr=con.get("attr", ""),
                value=con.get("value", ""),
                operator=con.get("operator", ">="),
                priority=con.get("priority", "normal"),
                source_text=con.get("source_text", ""),
            )

    # 关系
    for rel in extraction.get("relations", []):
        head = rel.get("head", "").strip()
        tail = rel.get("tail", "").strip()
        if head and tail:
            kg.add_relation(
                head,
                rel.get("relation", ""),
                tail,
                source_chunk=chunk_id,
            )


# ── 抽取质量校验 ──

def validate_entity_consistency(extraction: Dict[str, Any]) -> Dict[str, Any]:
    """实体一致性：抽出的实体名在 source_text 里能找到。

    Returns: {total, passed, rate}
    """
    entities = extraction.get("entities", [])
    total = len(entities)
    passed = 0
    for ent in entities:
        name = ent.get("name", "")
        source = ent.get("source_text", "")
        if name and source and name in source:
            passed += 1
    return {
        "total": total,
        "passed": passed,
        "rate": passed / total if total > 0 else 1.0,
    }


def validate_constraint_closure(extraction: Dict[str, Any]) -> Dict[str, Any]:
    """约束闭合性：constraint.entity 必须在 entities 列表里。

    Returns: {total, passed, rate, closure_rate}
    """
    entities = extraction.get("entities", [])
    entity_names = {e.get("name", "") for e in entities}
    constraints = extraction.get("constraints", [])
    total = len(constraints)
    passed = 0
    for con in constraints:
        if con.get("entity", "") in entity_names:
            passed += 1
    rate = passed / total if total > 0 else 1.0
    return {
        "total": total,
        "passed": passed,
        "rate": rate,
        "closure_rate": rate,
    }


def detect_conflicts(extraction: Dict[str, Any]) -> List[Dict[str, Any]]:
    """冲突检测：同 entity 同 attr 多 value 时标记冲突。

    Returns: [{entity, attr, values: [...]}, ...]
    """
    constraints = extraction.get("constraints", [])
    # 按 (entity, attr) 分组
    groups: Dict[tuple, List[str]] = {}
    for con in constraints:
        key = (con.get("entity", ""), con.get("attr", ""))
        groups.setdefault(key, []).append(con.get("value", ""))

    conflicts = []
    for (entity, attr), values in groups.items():
        unique_values = list(set(values))
        if len(unique_values) > 1:
            conflicts.append({
                "entity": entity,
                "attr": attr,
                "values": unique_values,
            })
    return conflicts


def validate_extraction(extraction: Dict[str, Any]) -> Dict[str, Any]:
    """综合校验：返回实体一致性 + 约束闭合性 + 冲突检测报告。"""
    return {
        "entity_consistency": validate_entity_consistency(extraction),
        "constraint_closure": validate_constraint_closure(extraction),
        "conflicts": detect_conflicts(extraction),
    }


# ── entity-linking + 图遍历（查询链路）──

def entity_linking(query: str, kg: KnowledgeGraph) -> List[str]:
    """查询时识别 query 里的实体（规则匹配）。

    策略：遍历图中所有实体名，检查是否出现在 query 里。
    单跳问题（不含任何已知实体）→ 返回空集（零退化保证）。

    未来可扩展向量相似度匹配（BGE 实体名向量 vs query 向量），但当前
    规则匹配对会员等级/品牌名等专有名词已经足够准。
    """
    if not query or not kg:
        return []
    hits = []
    for entity_name in kg.get_entities():
        if entity_name in query:
            hits.append(entity_name)
    return hits


def graph_traverse(
    entities: List[str],
    kg: Optional[KnowledgeGraph],
    max_hops: int = 2,
    top_k: int = 5,
) -> Dict[str, Any]:
    """从命中实体出发，BFS 遍历图，返回关联 chunk_id 列表 + 关联约束清单。

    fail-open 原则（Critic reservation 要求）：
      - kg 为 None / 异常 → 返回空结果，绝不抛异常
      - 空实体列表 → 返回空结果
      - 图遍历爆炸 → max_hops + top_k 截断

    Returns: {chunk_ids: [...], constraints: [...]}
    """
    try:
        if not entities or not kg:
            return {"chunk_ids": [], "constraints": []}

        visited: Set[str] = set()
        frontier: List[str] = list(entities)
        chunk_ids: List[str] = []
        constraints: List[Dict[str, Any]] = []

        for hop in range(max_hops):
            if not frontier:
                break
            next_frontier: List[str] = []
            for node in frontier:
                if node in visited:
                    continue
                visited.add(node)

                # 收集该实体关联的 chunk_id
                for cid in kg.get_source_chunks(node):
                    if cid and cid not in chunk_ids:
                        chunk_ids.append(cid)

                # 收集该实体的约束
                for con in kg.get_constraints(node):
                    if con not in constraints:
                        constraints.append(con)

                # 收集邻居作为下一跳
                for rel in kg.get_relations(node):
                    target = rel.get("target", "")
                    if target and target not in visited:
                        next_frontier.append(target)

            frontier = next_frontier

        # top_k 截断
        chunk_ids = chunk_ids[:top_k]

        return {"chunk_ids": chunk_ids, "constraints": constraints}
    except Exception as e:
        logger.warning(f"graph_traverse 异常（fail-open 返回空）: {e}")
        return {"chunk_ids": [], "constraints": []}


# ── 图单例（懒加载，查询链路用）──

_graph_instance: Optional[KnowledgeGraph] = None
_graph_loaded = False


def get_graph_instance() -> Optional[KnowledgeGraph]:
    """懒加载图单例：首次访问时从 JSON 加载，加载失败返回 None（fail-open）。

    图文件不存在时返回 None（首次 ingest 前的空状态）。
    图文件损坏时尝试重建（但重建需要 ChromaDB + LLM，这里只告警返回 None）。
    """
    global _graph_instance, _graph_loaded
    if _graph_loaded:
        return _graph_instance
    _graph_loaded = True

    # 延迟导入避免循环依赖
    import sys
    backend_dir = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    # 沙箱环境用 GRAPH_DIR 指向可写目录（参见 ingest.py 的 GRAPH_DIR 说明）
    graph_dir = os.getenv("GRAPH_DIR", os.path.join(backend_dir, "data", "graph"))
    graph_path = os.path.join(graph_dir, "knowledge_graph.json")

    if not os.path.exists(graph_path):
        logger.info("图文件不存在（首次 ingest 前的正常状态），图召回返回空")
        return None

    try:
        _graph_instance = KnowledgeGraph.load(graph_path)
        logger.info(f"图加载完成: {_graph_instance.node_count} 实体, {_graph_instance.edge_count} 关系")
    except Exception as e:
        logger.warning(f"图加载失败（fail-open，图召回返回空）: {e}")
        _graph_instance = None

    return _graph_instance


def reset_graph_instance():
    """重置图单例（测试用）。"""
    global _graph_instance, _graph_loaded
    _graph_instance = None
    _graph_loaded = False
