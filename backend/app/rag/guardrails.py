"""忠实度校验（Phase 3-C）— 检查回答是否真的基于给定上下文，没有编造。

为什么需要？
  - 即便检索对了，LLM 仍可能"自由发挥"写出知识库没有的具体数字/政策/承诺（幻觉）。
  - 客服场景里，一句"7天无理由退货"被说成"30天"就是实质性的错，必须拦。

设计要点（与用户决策一致：仅高风险触发）：
  - 平时零额外延迟，直接流式（见 pipeline 高风险判定）。
  - 只在「检索置信度低」或「query 含金额/时限等数字声明」时才调用本函数预校验。
  - 校验不通过 → pipeline 会重检索(换无 rerank 的 hybrid) + 重生成 + 再校验（最多 1 次）。
  - 任何异常 fail-open 放行：宁可让用户看到可能不完美的回答，也不能因校验挂了卡死对话。

返回：{faithful: bool, reason: str, unsupported: List[str]}
"""
import json
import logging
from typing import Dict, Any, List, Optional

from app.rag.generation import get_client
from app.config import DEEPSEEK_MODEL

logger = logging.getLogger(__name__)

FAITHFULNESS_PROMPT = """你是严谨的事实核验员。给定【用户问题】【知识库上下文】【AI回答】，判断回答是否完全基于上下文、没有编造。

判定规则：
1. 回答里的每一个事实声明（具体数字、比例、政策、流程、时限、金额）都必须在【知识库上下文】中有明确依据。
2. 若回答出现了上下文未提及的具体数字/政策/承诺，判为不忠实。
3. 若回答做了上下文未明确支持的推断或延伸，判为不忠实（采取保守口径）。
4. 若回答明确说"知识库未提及 / 建议联系人工客服"等，判为忠实。
5. 纯礼貌性/引导性话术（如"请问还有其他可以帮您吗"）不影响忠实性。

只返回一个 JSON 对象，不要任何额外文字：
{{"faithful": true, "reason": "...", "unsupported": []}}

【用户问题】
{query}

【知识库上下文】
{context}

【AI回答】
{answer}"""


def faithfulness_check(
    query: str,
    answer: str,
    context: str,
) -> Dict[str, Any]:
    """逐句核对回答的事实声明是否都能在 context 中找到依据。

    Args:
        query: 用户问题（提供语境）。
        answer: 待校验的回答全文。
        context: 实际喂给 LLM 的检索上下文（即 _build_context 的结果）。

    Returns:
        {"faithful": bool, "reason": str, "unsupported": List[str]}
        异常时返回 faithful=True（fail-open 放行）。
    """
    client = get_client()
    prompt = FAITHFULNESS_PROMPT.format(query=query, context=context, answer=answer)
    try:
        resp = client.chat.completions.create(
            model=DEEPSEEK_MODEL,
            messages=[{"role": "user", "content": prompt}],
            temperature=0,
            max_tokens=500,
            response_format={"type": "json_object"},
        )
        txt = (resp.choices[0].message.content or "").strip()
        data = json.loads(txt)
        return {
            "faithful": bool(data.get("faithful", True)),
            "reason": str(data.get("reason", "")),
            "unsupported": [str(x) for x in (data.get("unsupported") or [])],
        }
    except Exception as e:
        logger.error(f"忠实度校验异常，fail-open 放行: {e}")
        return {"faithful": True, "reason": "校验异常，默认放行", "unsupported": []}
