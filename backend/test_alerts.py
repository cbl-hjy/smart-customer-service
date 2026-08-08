"""test_alerts.py — 告警评估器测试。

Source: plan/monitoring-alerting step 4, AC-5/6/7/9
"""
import asyncio
import json
import os
import tempfile
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from app.observability.alerts import AlertEvaluator, AlertRule


# ============ AC-5: 错误率告警 ============

@pytest.mark.asyncio
async def test_ac5_error_rate_alert(tmp_path):
    """AC-5: 注入 6% 错误率后，告警评估器写 alerts.log 一条 ERROR 告警"""
    log_path = str(tmp_path / "alerts.log")

    # 构造 evaluator: 6% 错误率 > 5% 阈值
    evaluator = AlertEvaluator(
        log_path=log_path,
        webhook_url="",
        eval_interval=0.1,  # 快速评估
    )

    # mock 指标读取: 100 请求中 6 个错误 = 6%
    evaluator._read_error_rate = MagicMock(return_value=0.06)

    await evaluator._evaluate_once()

    # 检查 alerts.log
    assert os.path.exists(log_path)
    with open(log_path, "r", encoding="utf-8") as f:
        lines = f.readlines()
    assert len(lines) >= 1
    entry = json.loads(lines[-1])
    assert entry["rule"] == "error_rate"
    assert entry["value"] >= 0.06
    assert entry["threshold"] == 0.05
    assert entry["severity"] == "ERROR"


# ============ AC-6: webhook 禁用时不 POST ============

@pytest.mark.asyncio
async def test_ac6_webhook_disabled(tmp_path):
    """AC-6: ALERT_WEBHOOK_URL 为空时，告警触发仅写 alerts.log，不尝试 webhook POST"""
    log_path = str(tmp_path / "alerts.log")

    evaluator = AlertEvaluator(
        log_path=log_path,
        webhook_url="",  # 空 = 禁用
        eval_interval=0.1,
    )
    evaluator._read_error_rate = MagicMock(return_value=0.10)  # 10% > 5%

    # mock httpx.AsyncClient.post 确保不被调用
    with patch("app.observability.alerts.httpx.AsyncClient") as mock_client:
        await evaluator._evaluate_once()
        # 确认 post 没被调用
        mock_client.return_value.__aenter__.return_value.post.assert_not_called()

    # alerts.log 仍然写入
    assert os.path.exists(log_path)


# ============ AC-7: webhook 启用时 POST ============

@pytest.mark.asyncio
async def test_ac7_webhook_enabled(tmp_path):
    """AC-7: ALERT_WEBHOOK_URL 设置后，告警触发时 POST 到该 URL"""
    log_path = str(tmp_path / "alerts.log")
    webhook_url = "http://mock-server/alert"

    evaluator = AlertEvaluator(
        log_path=log_path,
        webhook_url=webhook_url,
        eval_interval=0.1,
    )
    evaluator._read_error_rate = MagicMock(return_value=0.10)

    with patch("app.observability.alerts.httpx.AsyncClient") as mock_client:
        mock_post = AsyncMock()
        mock_client.return_value.__aenter__.return_value.post = mock_post

        await evaluator._evaluate_once()

        # 确认 post 被调用，且 URL 正确
        mock_post.assert_called_once()
        call_kwargs = mock_post.call_args
        assert webhook_url in str(call_kwargs)


# ============ AC-9: 延迟告警 ============

@pytest.mark.asyncio
async def test_ac9_latency_alert(tmp_path):
    """AC-9: P95 延迟注入后，告警评估器写 alerts.log 一条延迟告警"""
    log_path = str(tmp_path / "alerts.log")

    evaluator = AlertEvaluator(
        log_path=log_path,
        webhook_url="",
        eval_interval=0.1,
    )

    # mock: P95 延迟 = 3.5s > 2s 阈值
    evaluator._read_p95_latency = MagicMock(return_value=3.5)

    await evaluator._evaluate_once()

    assert os.path.exists(log_path)
    with open(log_path, "r", encoding="utf-8") as f:
        lines = f.readlines()
    assert len(lines) >= 1
    entry = json.loads(lines[-1])
    assert entry["rule"] == "p95_latency"
    assert entry["value"] >= 2.0
    assert entry["severity"] == "ERROR"


# ============ 辅助: AlertRule 数据类验证 ============

def test_alert_rule_dataclass():
    """AlertRule dataclass 字段完整"""
    rule = AlertRule(
        name="error_rate",
        threshold=0.05,
        window_seconds=300,
        description="错误率超过 5%",
    )
    assert rule.name == "error_rate"
    assert rule.threshold == 0.05
    assert rule.window_seconds == 300


# ============ 辅助: 不触发告警时不写日志 ============

@pytest.mark.asyncio
async def test_no_alert_when_within_threshold(tmp_path):
    """指标在阈值内时不写 alerts.log"""
    log_path = str(tmp_path / "alerts.log")

    evaluator = AlertEvaluator(
        log_path=log_path,
        webhook_url="",
        eval_interval=0.1,
    )
    evaluator._read_error_rate = MagicMock(return_value=0.03)  # 3% < 5%

    await evaluator._evaluate_once()

    # 不应该写日志（或文件为空）
    if os.path.exists(log_path):
        with open(log_path, "r", encoding="utf-8") as f:
            content = f.read()
        assert "error_rate" not in content
