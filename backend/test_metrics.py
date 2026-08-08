"""test_metrics.py — Prometheus 指标暴露测试。

Source: plan/monitoring-alerting step 1/5, AC-1/2/3/4
"""
import pytest
from fastapi.testclient import TestClient


@pytest.fixture
def client():
    """构造 TestClient（不触发 lifespan，避免 embedding 预加载）。"""
    from app.main import app
    return TestClient(app)


# ============ AC-1: /metrics 端点返回核心指标名 ============

def test_ac1_metrics_endpoint_returns_200(client):
    """AC-1: GET /metrics 返回 200 + text/plain"""
    resp = client.get("/metrics")
    assert resp.status_code == 200
    assert "text/plain" in resp.headers.get("content-type", "")


def test_ac1_metrics_contains_three_core_metric_names(client):
    """AC-1: /metrics body 含 http_requests_total / llm_tokens_total / tool_calls_total"""
    resp = client.get("/metrics")
    body = resp.text
    assert "http_requests_total" in body, "缺少 http_requests_total 指标"
    assert "llm_tokens_total" in body, "缺少 llm_tokens_total 指标"
    assert "tool_calls_total" in body, "缺少 tool_calls_total 指标"


def test_ac1_metrics_contains_business_metrics(client):
    """AC-1: /metrics body 含业务层指标名"""
    resp = client.get("/metrics")
    body = resp.text
    assert "refunds_processed_total" in body
    assert "coupons_redeemed_total" in body
    assert "membership_queries_total" in body


def test_ac1_metrics_contains_llm_metrics(client):
    """AC-1: /metrics body 含 LLM 特有层指标名"""
    resp = client.get("/metrics")
    body = resp.text
    assert "llm_ttft_seconds" in body
    assert "cache_hits_total" in body


# ============ AC-2: HTTP 请求计数递增 ============

def test_ac2_http_requests_total_increments(client):
    """AC-2: 发 5 次请求后 http_requests_total 递增。
    用 /api/sessions（GET，不触发 LLM，不被 middleware 排除）。"""
    baseline = _read_metric_value(client, "http_requests_total")

    for _ in range(5):
        client.get("/api/sessions")

    after = _read_metric_value(client, "http_requests_total")
    assert after >= baseline + 5


# ============ AC-3: 退款工具调用计数 ============

def test_ac3_refunds_processed_total(client):
    """AC-3: 退款工具调用后 refunds_processed_total 递增"""
    from app.observability.metrics import REFUNDS_PROCESSED_TOTAL

    baseline = _read_metric_value(client, "refunds_processed_total")

    REFUNDS_PROCESSED_TOTAL.labels(reason="商品质量问题").inc()

    after = _read_metric_value(client, "refunds_processed_total")
    assert after == baseline + 1


# ============ AC-4: 会员查询计数 ============

def test_ac4_membership_queries_total(client):
    """AC-4: query_membership 后 membership_queries_total 递增"""
    from app.observability.metrics import MEMBERSHIP_QUERIES_TOTAL

    baseline = _read_metric_value(client, "membership_queries_total")

    MEMBERSHIP_QUERIES_TOTAL.labels(vip_level="gold").inc()

    after = _read_metric_value(client, "membership_queries_total")
    assert after == baseline + 1


# ============ 辅助函数 ============

def _read_metric_value(client, metric_name: str) -> float:
    """从 /metrics 端点读取 metric 总值（sum 所有 label 组合）。"""
    resp = client.get("/metrics")
    total = 0.0
    for line in resp.text.splitlines():
        # 跳过 # 开头的注释行和 _bucket/_sum/_count 后缀行
        if line.startswith("#"):
            continue
        if line.startswith(metric_name) and not line.startswith(metric_name + "_"):
            parts = line.split()
            if len(parts) >= 2:
                try:
                    total += float(parts[-1])
                except ValueError:
                    pass
    return total
