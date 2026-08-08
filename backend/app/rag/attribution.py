"""归因分析（Phase 4 E）— 召回/精排/生成三环节瓶颈定位。

为什么做归因：
  - RAGAS 只告诉你"分数低"，不告诉你"哪个环节出问题"
  - 改 RAG 需要知道瓶颈在召回（扩候选池）、精排（换 reranker）、还是生成（调 prompt）
  - 归因脚本对失败用例自动定位瓶颈，指导针对性优化

归因规则：
  1. 召回环节：gold_rank(retrieved, reference) > 5 → bottleneck="recall"
     （相关 chunk 没进 top-5，召回层漏召）
  2. 精排环节：gold_rank <= 5 但 > 3 → bottleneck="rerank"
     （相关 chunk 进了候选池但 rerank 没排到 top-3）
  3. 生成环节：gold_rank <= 3 但 faithfulness < 0.7 → bottleneck="generation"
     （相关 chunk 在 top-3 但 LLM 没忠实生成）
  4. 无瓶颈：gold_rank <= 3 且 faithfulness >= 0.7 → bottleneck="none"
  5. fail-open：异常返回 bottleneck="unknown"

Source: plan/rag-eval-compression-rerank-attribution Phase 4 step 7
"""
import logging
from typing import List, Dict, Any, Optional

logger = logging.getLogger(__name__)


def _fourgram_overlap(a: str, b: str) -> int:
    """4-gram 重合数，判断 candidate 块与 reference 的相关度。

    复用 eval_ragas.py 的 gold_rank 逻辑。
    """
    def grams(s):
        s = s or ""
        return {s[i:i + 4] for i in range(len(s) - 3)}
    ga, gb = grams(a), grams(b)
    return len(ga & gb)


def _gold_rank(retrieved: List[Dict[str, Any]], reference: str) -> int:
    """在 retrieved 里找到与 reference 最相关的块，返回 1-based 排名。

    复用 eval_ragas.py 的 gold_rank 逻辑。
    best_s == 0 表示完全无 4-gram 重合 → reference 未命中，返回 len+1 触发 recall 归因。
    """
    best_i, best_s = -1, -1
    for i, c in enumerate(retrieved):
        s = _fourgram_overlap(c.get("content", ""), reference)
        if s > best_s:
            best_s, best_i = s, i
    # best_s == 0 → 完全无重合，reference 不在 retrieved 里 → 排名越界（触发 recall 归因）
    if best_s == 0 or best_i < 0:
        return len(retrieved) + 1
    return best_i + 1


def attribute_failure(
    query: Optional[str],
    reference: Optional[str],
    retrieved_chunks: Optional[List[Dict[str, Any]]],
    answer: Optional[str],
    faithfulness: Optional[float],
) -> Dict[str, Any]:
    """归因分析：定位失败用例的瓶颈环节。

    Args:
        query: 用户查询
        reference: 标准答案
        retrieved_chunks: 检索到的 chunk 列表
        answer: 生成的答案
        faithfulness: RAGAS faithfulness 分数（0-1）

    Returns:
        {
            "bottleneck": "recall" | "rerank" | "generation" | "none" | "unknown",
            "gold_rank": int,  # reference 在 retrieved 中的排名
            "faithfulness": float,
            "details": str,  # 归因说明
        }
    """
    try:
        # fail-open：参数异常
        if query is None or reference is None or retrieved_chunks is None:
            return {"bottleneck": "unknown", "gold_rank": -1,
                    "faithfulness": faithfulness or 0, "details": "参数异常"}

        # 空 retrieved → 召回完全失败
        if len(retrieved_chunks) == 0:
            return {"bottleneck": "recall", "gold_rank": -1,
                    "faithfulness": faithfulness or 0,
                    "details": "召回完全失败：retrieved_chunks 为空"}

        # 计算 gold_rank
        rank = _gold_rank(retrieved_chunks, reference)
        f = faithfulness if faithfulness is not None else 0.0

        # 归因规则
        if rank > 5:
            return {"bottleneck": "recall", "gold_rank": rank,
                    "faithfulness": f,
                    "details": f"召回失败：gold_rank={rank} > 5，相关 chunk 未进 top-5"}
        elif rank > 3:
            return {"bottleneck": "rerank", "gold_rank": rank,
                    "faithfulness": f,
                    "details": f"精排失败：gold_rank={rank}，相关 chunk 进了候选但未排到 top-3"}
        elif f < 0.7:
            return {"bottleneck": "generation", "gold_rank": rank,
                    "faithfulness": f,
                    "details": f"生成失败：gold_rank={rank} <= 3 但 faithfulness={f:.2f} < 0.7"}
        else:
            return {"bottleneck": "none", "gold_rank": rank,
                    "faithfulness": f,
                    "details": f"无瓶颈：gold_rank={rank} <= 3, faithfulness={f:.2f} >= 0.7"}
    except Exception as e:
        logger.warning(f"归因分析失败（fail-open 返回 unknown）: {e}")
        return {"bottleneck": "unknown", "gold_rank": -1,
                "faithfulness": faithfulness or 0, "details": f"异常: {e}"}
