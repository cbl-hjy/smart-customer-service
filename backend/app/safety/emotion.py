"""情绪识别 + 紧急度评估模块。

在 orchestrator 前置评估用户情绪和紧急度,触发规则:
- emotion=angry 或 urgency=high → escalate_now=true(硬触发 transfer_to_human)
- 其余 → escalate_now=false(正常进 function calling 循环)

fail-open: 异常返回 neutral/low/false,不阻塞业务(与 input_guard.llm_verify_injection 对齐)。
"""
import json
import logging
from typing import Any, Dict, List, Optional

from app.config import DEEPSEEK_MODEL
from app.rag.generation import get_client

logger = logging.getLogger(__name__)

# 合法枚举值(非法值回落 neutral/low)
_VALID_EMOTIONS = {"positive", "neutral", "frustrated", "angry"}
_VALID_URGENCIES = {"low", "medium", "high"}

# 触发转人工的 emotion/urgency 组合(硬触发规则)
_EMOTION_ESCALATE = {"angry"}  # angry 任何 urgency 都转


def _escalate_now(emotion: str, urgency: str) -> bool:
    """硬触发规则:emotion=angry 或 urgency=high → True。"""
    return emotion in _EMOTION_ESCALATE or urgency == "high"


EMOTION_PROMPT = """你是电商客服系统的情绪分析器。根据用户消息判断情绪和紧急度。

情绪枚举与含义:
- positive: 积极、满意、友好(如"谢谢""很好")
- neutral: 中性、平静、客观询问(如"怎么退款""运费多少")
- frustrated: 沮丧、不满、焦虑但未失控(如"怎么还没发货""已经等了好几天")
- angry: 愤怒、激动、辱骂、威胁投诉(如"你们这破系统""我要投诉")

紧急度枚举与含义:
- low: 无时间压力(普通咨询、闲聊)
- medium: 有时间压力但可接受(等了几天、希望尽快)
- high: 强时间约束或紧急(明天就要、今天必须、耽误大事)

只返回一个 JSON 对象,不要任何额外文字:
{{"emotion": "neutral", "urgency": "low", "reason": "普通咨询"}}

用户消息:
{query}

{history_block}"""


def assess_emotion(
    query: str,
    history: Optional[List[Dict[str, str]]] = None,
) -> Dict[str, Any]:
    """评估用户情绪和紧急度,返回 {emotion, urgency, escalate_now, reason}。

    Args:
        query: 用户当前消息。
        history: 最近对话历史(用于多轮情绪判断)。

    Returns:
        {"emotion": str, "urgency": str, "escalate_now": bool, "reason": str}
        任何异常都 fail-open 回落到 {neutral, low, false},保证链路不中断。
    """
    history_block = ""
    if history:
        recent = history[-4:]  # 最近 2 轮
        history_block = "对话历史:\n" + "\n".join(
            f"{m.get('role', 'user')}: {m.get('content', '')}" for m in recent
        )

    prompt = EMOTION_PROMPT.format(query=query, history_block=history_block)
    try:
        client = get_client()
        resp = client.chat.completions.create(
            model=DEEPSEEK_MODEL,
            messages=[{"role": "user", "content": prompt}],
            temperature=0,
            max_tokens=200,
            response_format={"type": "json_object"},
        )
        txt = (resp.choices[0].message.content or "").strip()
        data = json.loads(txt)
        emotion = str(data.get("emotion", "neutral")).strip()
        urgency = str(data.get("urgency", "low")).strip()
        reason = str(data.get("reason", ""))

        # 非法枚举值回落
        if emotion not in _VALID_EMOTIONS:
            emotion = "neutral"
        if urgency not in _VALID_URGENCIES:
            urgency = "low"

        escalate = _escalate_now(emotion, urgency)
        return {
            "emotion": emotion,
            "urgency": urgency,
            "escalate_now": escalate,
            "reason": reason,
        }
    except Exception as e:
        logger.error(f"情绪评估失败,fail-open 返回 neutral/low: {e}")
        return {
            "emotion": "neutral",
            "urgency": "low",
            "escalate_now": False,
            "reason": "评估异常",
        }
