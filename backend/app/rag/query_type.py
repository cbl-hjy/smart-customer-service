"""query_type 分类器 — 规则启发式，零 LLM 调用。

Source: plan/rag-query-rewrite-adaptive Phase 1 step 1
AC-3: 自适应检索对 4 种 query_type 路由准确率 100%

分类规则（优先级从高到低）:
  1. short: len(query) <= 12（复用 hyde.py:46 的 HYDE_ROUTE_CHAR_THRESHOLD）
  2. complex: 含"和/与/还有/以及"或多个问号(>=2)/逗号分隔子问题(>=2)
  3. multi_hop: 命中 GraphRAG entity_linking
  4. simple: 其余
"""
import logging
from enum import Enum
from typing import Optional

# 顶层 import 使其可被 patch（测试 mock 路径 app.rag.query_type.entity_linking）
try:
    from app.rag.graph import entity_linking
except ImportError:
    entity_linking = None  # graph 模块未就绪时降级

logger = logging.getLogger(__name__)


class QueryType(str, Enum):
    """查询类型枚举。"""
    SHORT = "short"
    COMPLEX = "complex"
    MULTI_HOP = "multi_hop"
    SIMPLE = "simple"


# 复用 hyde.py:46 的阈值
_SHORT_THRESHOLD = 12

# complex 连接词
_COMPLEX_CONJUNCTIONS = ("和", "与", "还有", "以及")

# complex 问号阈值
_COMPLEX_QUESTION_MARK_THRESHOLD = 2

# complex 逗号分隔子问题阈值
_COMPLEX_COMMA_THRESHOLD = 2


def _has_complex_markers(query: str) -> bool:
    """检测查询是否含 complex 标记：连接词 / 多问号 / 逗号分隔子问题。"""
    # 1. 连接词
    if any(conj in query for conj in _COMPLEX_CONJUNCTIONS):
        return True
    # 2. 多问号（中英文）
    question_marks = query.count("？") + query.count("?")
    if question_marks >= _COMPLEX_QUESTION_MARK_THRESHOLD:
        return True
    # 3. 逗号分隔子问题 >=2 个
    # 用中英文逗号分割，过滤空段
    parts = [p.strip() for p in query.replace(",", "，").split("，") if p.strip()]
    if len(parts) >= _COMPLEX_COMMA_THRESHOLD:
        return True
    return False


def classify_query_type(query: str, kg=None) -> QueryType:
    """规则启发式分类查询类型，零 LLM 调用。

    Args:
        query: 用户查询文本
        kg: 可选的 KnowledgeGraph 实例，用于 multi_hop 判断

    Returns:
        QueryType 枚举值

    优先级: short > complex > multi_hop > simple
    """
    if not query:
        return QueryType.SIMPLE

    # 1. short: 长度 <= 12
    if len(query) <= _SHORT_THRESHOLD:
        return QueryType.SHORT

    # 2. complex: 含连接词/多问号/逗号分隔子问题
    if _has_complex_markers(query):
        return QueryType.COMPLEX

    # 3. multi_hop: 命中 GraphRAG entity_linking 且 >=2 个实体
    # Phase 3 强化：单实体走 simple/rerank 即可，图遍历开销不值得（需多实体才需图扩展）
    if kg is not None and entity_linking is not None:
        try:
            linked = entity_linking(query, kg)
            if len(linked) >= 2:
                return QueryType.MULTI_HOP
        except Exception as e:
            logger.warning(f"entity_linking 失败（fail-open 降级 simple）: {e}")

    # 4. simple: 其余
    return QueryType.SIMPLE

