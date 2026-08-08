"""意图分类（Phase 3-B）— 识别用户意图，决定是否转人工。

为什么单独一个模块？
  - 意图分类是「进 RAG 之前」的一道闸门，和检索/生成解耦
  - 转人工场景（投诉/退款纠纷/辱骂）根本不该进 RAG 生成，直接给标准话术
  - 分类失败要 fail-safe：默认走 consult（让 RAG 答），不能因分类挂了就卡住用户

意图枚举（电商客服场景）：
  - consult:        普通商品/订单/售后咨询（走 RAG）
  - refund_dispute: 退款纠纷、对退款处理不满、要求维权
  - complaint:      投诉（服务/商品质量问题）
  - escalation:     明确要求转人工、威胁投诉到监管、情绪激动要上级
  - abuse:          辱骂、人身攻击
  - greeting:       寒暄（你好/在吗）
  - out_of_scope:   与电商售后无关的话题

转人工规则（escalated=true）：refund_dispute / complaint / escalation / abuse
  —— 这四类在客服场景优先人工介入，RAG 硬答容易激化矛盾或给错承诺。
"""
import json
import logging
from typing import Dict, Any, List, Optional

from app.rag.generation import get_client
from app.config import DEEPSEEK_MODEL

logger = logging.getLogger(__name__)

# 触发转人工的意图（与用户决策一致：纠纷/投诉/要求人工/辱骂）
_ESCALATE_INTENTS = {"refund_dispute", "complaint", "escalation", "abuse"}

INTENT_PROMPT = """你是电商客服系统的意图分类器。根据用户消息（及可选对话历史），判断意图并决定是否转人工。

意图枚举与含义：
- consult: 普通商品/订单/售后咨询（如"怎么退款""运费谁出"）
- refund_dispute: 退款纠纷、对退款/赔偿处理不满、要求维权
- complaint: 投诉（商品质量/服务问题投诉）
- escalation: 明确要求转人工、威胁投诉到监管、情绪激动要求上级
- abuse: 辱骂、人身攻击
- greeting: 寒暄（你好/在吗/在忙吗）
- out_of_scope: 与电商售后完全无关的话题

转人工规则：refund_dispute / complaint / escalation / abuse 必须 escalated=true；其余 escalated=false。

只返回一个 JSON 对象，不要任何额外文字：
{{"intent": "consult", "escalated": false, "reason": "普通咨询"}}

用户消息：
{query}

{history_block}"""


def classify_intent(
    query: str,
    history: Optional[List[Dict[str, str]]] = None,
) -> Dict[str, Any]:
    """分类用户意图，返回 {intent, escalated, reason}。

    Args:
        query: 用户当前消息。
        history: 最近对话历史（用于消歧，如多轮后突然说"你这不行"）。

    Returns:
        {"intent": str, "escalated": bool, "reason": str}
        任何异常都 fail-safe 回落到 consult（不转人工），保证链路不中断。
    """
    client = get_client()
    history_block = ""
    if history:
        recent = history[-4:]  # 最近 2 轮
        history_block = "对话历史：\n" + "\n".join(
            f"{m.get('role', 'user')}: {m.get('content', '')}" for m in recent
        )

    prompt = INTENT_PROMPT.format(query=query, history_block=history_block)
    try:
        resp = client.chat.completions.create(
            model=DEEPSEEK_MODEL,
            messages=[{"role": "user", "content": prompt}],
            temperature=0,
            max_tokens=200,
            response_format={"type": "json_object"},
        )
        txt = (resp.choices[0].message.content or "").strip()
        data = json.loads(txt)
        intent = str(data.get("intent", "consult")).strip()
        escalated = bool(data.get("escalated", False))
        reason = str(data.get("reason", ""))

        # 兜底强制：四类意图无论模型怎么标，都转人工
        if intent in _ESCALATE_INTENTS:
            escalated = True
        # 非法意图回落
        if intent not in (
            "consult",
            "refund_dispute",
            "complaint",
            "escalation",
            "abuse",
            "greeting",
            "out_of_scope",
        ):
            intent = "consult"
            escalated = False

        return {"intent": intent, "escalated": escalated, "reason": reason}
    except Exception as e:
        logger.error(f"意图分类失败，回落 consult: {e}")
        return {"intent": "consult", "escalated": False, "reason": "分类异常，默认咨询"}
