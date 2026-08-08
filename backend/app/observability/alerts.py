"""告警评估器 — SLO 规则定期评估 + 双通道告警。

Source: plan/monitoring-alerting step 4
- alerts.log: JSON 格式日志（默认开，零打扰）
- webhook: 可选（ALERT_WEBHOOK_URL 非空时 POST）
- AlertEvaluator 直接读 prometheus_client REGISTRY（非 HTTP 自调用）
- fail-open: 评估异常不退出，logger.warning
"""
import asyncio
import json
import logging
import os
from dataclasses import dataclass
from datetime import datetime

import httpx
from prometheus_client import REGISTRY

logger = logging.getLogger(__name__)


@dataclass
class AlertRule:
    """SLO 告警规则。"""
    name: str
    threshold: float
    window_seconds: int = 300
    description: str = ""


# 5 条 SLO 规则（spec In scope）
DEFAULT_RULES = [
    AlertRule("error_rate", 0.05, 300, "错误率超过 5%"),
    AlertRule("p95_latency", 2.0, 300, "P95 延迟超过 2s"),
    AlertRule("ttft_p95", 3.0, 300, "TTFT P95 超过 3s"),
    AlertRule("token_per_session", 10000, 300, "单 session token 超过 10k"),
    AlertRule("tool_failure_rate", 0.10, 300, "工具调用失败率超过 10%"),
]


class AlertEvaluator:
    """告警评估器 — 后台 asyncio task 定期评估 SLO 规则。

    直接读 prometheus_client REGISTRY（内存），避免 HTTP 自调用。
    """

    def __init__(
        self,
        log_path: str = "./logs/alerts.log",
        webhook_url: str = "",
        eval_interval: int = 30,
        rules=None,
    ):
        self.log_path = log_path
        self.webhook_url = webhook_url
        self.eval_interval = eval_interval
        self.rules = rules if rules is not None else DEFAULT_RULES
        self._task = None

    async def start(self):
        """启动后台评估 task。"""
        os.makedirs(os.path.dirname(self.log_path) or ".", exist_ok=True)
        self._task = asyncio.create_task(self._run_loop())
        logger.info(f"AlertEvaluator 启动 (interval={self.eval_interval}s, log={self.log_path})")

    async def stop(self):
        """停止后台 task。"""
        if self._task:
            self._task.cancel()
            try:
                await self._task
            except asyncio.CancelledError:
                pass
            self._task = None
            logger.info("AlertEvaluator 已停止")

    async def _run_loop(self):
        """评估循环 — fail-open。"""
        while True:
            try:
                await self._evaluate_once()
            except Exception as e:
                logger.warning(f"AlertEvaluator 评估异常（fail-open）: {e}")
            await asyncio.sleep(self.eval_interval)

    async def _evaluate_once(self):
        """评估所有规则一次。"""
        for rule in self.rules:
            try:
                value = await self._read_metric(rule.name)
                if value is not None and value > rule.threshold:
                    await self._fire_alert(rule, value)
            except Exception as e:
                logger.warning(f"规则 {rule.name} 评估失败（fail-open）: {e}")

    async def _read_metric(self, rule_name: str):
        """从 prometheus_client REGISTRY 读指标值。

        mock 注入点: 测试中可覆盖此方法返回固定值。
        """
        if rule_name == "error_rate":
            return self._read_error_rate()
        elif rule_name == "p95_latency":
            return self._read_p95_latency()
        elif rule_name == "ttft_p95":
            return self._read_ttft_p95()
        elif rule_name == "token_per_session":
            return self._read_token_per_session()
        elif rule_name == "tool_failure_rate":
            return self._read_tool_failure_rate()
        return None

    def _read_error_rate(self) -> float:
        """从 REGISTRY 读错误率 = http_errors_total / http_requests_total。"""
        errors = self._get_metric_total("http_errors_total")
        total = self._get_metric_total("http_requests_total")
        if total == 0:
            return 0.0
        return errors / total

    def _read_p95_latency(self) -> float:
        """从 REGISTRY 读 http_request_duration_seconds P95。"""
        return self._get_histogram_quantile("http_request_duration_seconds", 0.95)

    def _read_ttft_p95(self) -> float:
        """从 REGISTRY 读 llm_ttft_seconds P95。"""
        return self._get_histogram_quantile("llm_ttft_seconds", 0.95)

    def _read_token_per_session(self) -> float:
        """从 REGISTRY 读 llm_tokens_total 总值。"""
        return self._get_metric_total("llm_tokens_total")

    def _read_tool_failure_rate(self) -> float:
        """工具失败率（简化: 暂返回 0，未来从 tool_calls_total 衍生）。"""
        return 0.0

    def _get_metric_total(self, metric_name: str) -> float:
        """从 REGISTRY 读 counter 总值。"""
        total = 0.0
        for collector in REGISTRY.collect():
            for sample in collector.samples:
                if sample.name == metric_name:
                    total += sample.value
        return total

    def _get_histogram_quantile(self, metric_name: str, quantile: float) -> float:
        """从 REGISTRY 读 histogram 分位数。"""
        for collector in REGISTRY.collect():
            for sample in collector.samples:
                if sample.name == metric_name and sample.labels.get("quantile") == str(quantile):
                    return sample.value
        return 0.0

    async def _fire_alert(self, rule: AlertRule, value: float):
        """触发告警: 写 alerts.log + 可选 webhook。"""
        entry = {
            "timestamp": datetime.utcnow().isoformat(),
            "rule": rule.name,
            "value": value,
            "threshold": rule.threshold,
            "severity": "ERROR",
            "description": rule.description,
        }

        # 写 alerts.log
        try:
            with open(self.log_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(entry, ensure_ascii=False) + "\n")
        except Exception as e:
            logger.warning(f"写 alerts.log 失败: {e}")

        # 可选 webhook
        if self.webhook_url:
            try:
                async with httpx.AsyncClient() as client:
                    await client.post(self.webhook_url, json=entry)
            except Exception as e:
                logger.warning(f"webhook POST 失败: {e}")

        logger.warning(f"告警触发: {rule.name}={value} > {rule.threshold}")
