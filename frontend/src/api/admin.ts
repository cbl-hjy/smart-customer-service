// 管理后台 API client —— 成本观测 / 缓存管理 / Prometheus 指标
//
// 后端端点:
//   GET  /api/cost/summary?group_by=model&since=2026-01-01   成本聚合统计
//   GET  /api/cache/stats        缓存条目数 + 累计命中数
//   POST /api/cache/clear        清空语义缓存
//   GET  /metrics/               Prometheus 文本格式指标（注意 trailing slash）

import type {
  CacheClearResponse,
  CacheStatsResponse,
  CostGroupBy,
  CostSummaryResponse,
  MetricEntry,
  MetricSample,
} from '../types/admin'

const API_BASE: string = import.meta.env.VITE_API_BASE ?? 'http://127.0.0.1:8000'

/** 成本汇总统计 */
export async function getCostSummary(
  groupBy: CostGroupBy = 'model',
  since?: string,
): Promise<CostSummaryResponse> {
  const params = new URLSearchParams({ group_by: groupBy })
  if (since) params.set('since', since)
  const res = await fetch(`${API_BASE}/api/cost/summary?${params.toString()}`)
  if (!res.ok) {
    throw new Error(`获取成本统计失败：HTTP ${res.status}`)
  }
  return (await res.json()) as CostSummaryResponse
}

/** 缓存统计 */
export async function getCacheStats(): Promise<CacheStatsResponse> {
  const res = await fetch(`${API_BASE}/api/cache/stats`)
  if (!res.ok) {
    throw new Error(`获取缓存统计失败：HTTP ${res.status}`)
  }
  return (await res.json()) as CacheStatsResponse
}

/** 清空缓存 */
export async function clearCache(): Promise<CacheClearResponse> {
  const res = await fetch(`${API_BASE}/api/cache/clear`, { method: 'POST' })
  if (!res.ok) {
    throw new Error(`清空缓存失败：HTTP ${res.status}`)
  }
  return (await res.json()) as CacheClearResponse
}

/**
 * 抓取并解析 Prometheus 文本格式指标。
 *
 * 后端 /metrics 返回 Prometheus exposition format，例：
 *   http_requests_total{method="POST",status="200"} 42
 *   http_requests_total{method="GET",status="200"} 100
 *   # HELP http_requests_total ...
 *
 * 解析策略：按行扫描，跳过 # 注释行，解析 `name{labels} value`，
 * 同 name 的所有 sample 聚合求和（label 维度拍平）。
 */
export async function getMetrics(): Promise<MetricEntry[]> {
  // trailing slash：后端 make_asgi_app 挂在 /metrics，FastAPI 重定向到 /metrics/
  const res = await fetch(`${API_BASE}/metrics/`)
  if (!res.ok) {
    throw new Error(`获取指标失败：HTTP ${res.status}`)
  }
  const text = await res.text()
  return parsePrometheusText(text)
}

/** 解析 Prometheus exposition format 文本为聚合 metric 列表 */
function parsePrometheusText(text: string): MetricEntry[] {
  const buckets = new Map<string, MetricEntry>()

  for (const line of text.split('\n')) {
    const trimmed = line.trim()
    if (!trimmed || trimmed.startsWith('#')) continue

    // 格式：metric_name{labels} value  或  metric_name value
    const lastSpace = trimmed.lastIndexOf(' ')
    if (lastSpace === -1) continue

    const rawName = trimmed.slice(0, lastSpace)
    const valueStr = trimmed.slice(lastSpace + 1)
    const value = Number.parseFloat(valueStr)
    if (Number.isNaN(value)) continue

    // 提取 metric 名（去掉 {labels}）
    const braceIdx = rawName.indexOf('{')
    const name = braceIdx === -1 ? rawName : rawName.slice(0, braceIdx)

    // 跳过 _bucket / _sum / _count 的 histogram 分量，只保留聚合值更直观的 counter/gauge
    // （histogram 太啰嗦，管理后台用 count/sum 已够）
    if (name.endsWith('_bucket') || name.endsWith('_sum') || name.endsWith('_count')) {
      // 保留 _count（histogram 的样本数，有观测价值），跳过 _bucket/_sum
      if (name.endsWith('_bucket') || name.endsWith('_sum')) continue
    }

    const sample: MetricSample = { rawName, value }
    const existing = buckets.get(name)
    if (existing) {
      existing.value += value
      existing.samples.push(sample)
    } else {
      buckets.set(name, { name, value, samples: [sample] })
    }
  }

  return Array.from(buckets.values()).sort((a, b) => b.value - a.value)
}
