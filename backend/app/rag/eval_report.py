"""评测报告辅助（Phase 1 D + Phase 4 E step 8）— Top-5 失败用例报告 + 归因集成。

为什么独立成模块：
  - eval_ragas.py 已 465 行，再加失败报告+归因会超 550 行难维护
  - 独立纯函数可单元测试（TDD 要求），不依赖脚本级的锁/argv 副作用
  - 复用 attribution.attribute_failure 填充 bottleneck

核心逻辑：
  1. 按 faithfulness 升序排（最低分 = 最严重失败在前）
  2. 取前 5 条
  3. 每条调用 attribute_failure 填充 bottleneck/gold_rank/details
  4. fail-open：metric 缺失用 0 兜底，不崩溃

Source: plan/rag-eval-compression-rerank-attribution Phase 1 step 1 + Phase 4 step 8
"""
from typing import List, Dict, Any

from app.rag.attribution import attribute_failure


def build_top5_failures(
    ragas_samples: List[Dict[str, Any]],
    scores: List[Dict[str, Any]],
    rag_items: List[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    """构建 Top-5 失败用例报告（按 faithfulness 升序）+ 归因分析。

    Args:
        ragas_samples: RAGAS 评测样本，每项含
            {user_input, response, retrieved_contexts, reference}
            retrieved_contexts 是 list[str]（content 列表）。
        scores: RAGAS 指标分数，与 ragas_samples 同序，每项含
            {faithfulness, context_recall, ...}（可能缺字段）。
        rag_items: 原始 golden set 项，与 ragas_samples 同序，每项含
            {id, question, ...}。

    Returns:
        Top-5 失败用例列表（faithfulness 升序），每项：
        {id, question, faithfulness, context_recall, answer_preview,
         bottleneck, gold_rank, details}
    """
    if not ragas_samples or not scores:
        return []

    n = min(len(ragas_samples), len(scores), len(rag_items))
    if n == 0:
        return []

    failures: List[Dict[str, Any]] = []
    for i in range(n):
        sample = ragas_samples[i]
        score = scores[i]
        item = rag_items[i]

        # fail-open：metric 缺失用 0 兜底
        faith = score.get("faithfulness", 0.0)
        if faith is None:
            faith = 0.0
        ctx_recall = score.get("context_recall", 0.0)
        if ctx_recall is None:
            ctx_recall = 0.0

        # 把 retrieved_contexts (list[str]) 转成 attribute_failure 期望的 List[Dict]
        retrieved_chunks = [
            {"content": ctx} for ctx in (sample.get("retrieved_contexts") or [])
        ]

        # 调用归因分析
        attr = attribute_failure(
            query=sample.get("user_input"),
            reference=sample.get("reference"),
            retrieved_chunks=retrieved_chunks,
            answer=sample.get("response"),
            faithfulness=faith,
        )

        failures.append({
            "id": item.get("id", ""),
            "question": item.get("question", sample.get("user_input", "")),
            "faithfulness": round(faith, 4),
            "context_recall": round(ctx_recall, 4),
            "answer_preview": sample.get("response", "")[:80],
            "bottleneck": attr.get("bottleneck", "unknown"),
            "gold_rank": attr.get("gold_rank", -1),
            "details": attr.get("details", ""),
        })

    # 按 faithfulness 升序（最低分 = 最严重失败在前）
    failures.sort(key=lambda x: x["faithfulness"])

    # 取前 5 条
    return failures[:5]
