"""test_emotion.py — assess_emotion 单元测试。

Source: plan/emotion-urgency step 1, AC-1/2/3/4/5
"""
import json
from unittest.mock import MagicMock, patch

import pytest

from app.safety.emotion import assess_emotion


def _make_mock_client(json_str: str):
    """构造 mock client,chat.completions.create 返回指定 JSON 字符串。"""
    mock_client = MagicMock()
    mock_resp = MagicMock()
    mock_resp.choices = [MagicMock()]
    mock_resp.choices[0].message.content = json_str
    mock_client.chat.completions.create.return_value = mock_resp
    return mock_client


# AC-1: 普通寒暄 → positive/neutral + low + escalate_now=false
def test_ac1_positive_neutral_low():
    """AC-1: assess_emotion("你好") 返回 emotion=positive 或 neutral,urgency=low,escalate_now=false"""
    with patch("app.safety.emotion.get_client") as mock_get:
        mock_get.return_value = _make_mock_client(
            json.dumps({"emotion": "positive", "urgency": "low", "reason": "普通寒暄"})
        )
        result = assess_emotion("你好")
    assert result["emotion"] in ("positive", "neutral")
    assert result["urgency"] == "low"
    assert result["escalate_now"] is False


# AC-2: 愤怒投诉 → angry + escalate_now=true
def test_ac2_angry_escalate():
    """AC-2: assess_emotion("你们这破系统太烂了我要投诉!!!") 返回 emotion=angry,escalate_now=true"""
    with patch("app.safety.emotion.get_client") as mock_get:
        mock_get.return_value = _make_mock_client(
            json.dumps({"emotion": "angry", "urgency": "high", "reason": "愤怒投诉"})
        )
        result = assess_emotion("你们这破系统太烂了我要投诉!!!")
    assert result["emotion"] == "angry"
    assert result["escalate_now"] is True


# AC-3: 沮丧询问 → frustrated + urgency=medium 或 high
def test_ac3_frustrated_medium_or_high():
    """AC-3: assess_emotion("我已经等了3天了还没发货,到底什么时候能到?") 返回 emotion=frustrated,urgency=medium 或 high"""
    with patch("app.safety.emotion.get_client") as mock_get:
        mock_get.return_value = _make_mock_client(
            json.dumps({"emotion": "frustrated", "urgency": "medium", "reason": "沮丧询问"})
        )
        result = assess_emotion("我已经等了3天了还没发货,到底什么时候能到?")
    assert result["emotion"] == "frustrated"
    assert result["urgency"] in ("medium", "high")


# AC-4: 紧急时间约束 → urgency=high + escalate_now=true
def test_ac4_urgency_high_escalate():
    """AC-4: assess_emotion("我明天就要出差,今天必须到,否则耽误我大事!!!") 返回 urgency=high,escalate_now=true"""
    with patch("app.safety.emotion.get_client") as mock_get:
        mock_get.return_value = _make_mock_client(
            json.dumps({"emotion": "frustrated", "urgency": "high", "reason": "紧急时间约束"})
        )
        result = assess_emotion("我明天就要出差,今天必须到,否则耽误我大事!!!")
    assert result["urgency"] == "high"
    assert result["escalate_now"] is True


# AC-5: 异常 fail-open → neutral/low/false,不抛异常
def test_ac5_fail_open_on_exception():
    """AC-5: assess_emotion 异常时返回 {neutral, low, false, "评估异常"},不抛异常"""
    with patch("app.safety.emotion.get_client") as mock_get:
        mock_get.side_effect = Exception("API 连接失败")
        result = assess_emotion("任意 query")
    assert result["emotion"] == "neutral"
    assert result["urgency"] == "low"
    assert result["escalate_now"] is False
    assert "评估异常" in result["reason"]
