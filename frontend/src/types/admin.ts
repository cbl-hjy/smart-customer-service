// 管理后台类型定义 —— 成本观测 / 缓存管理 / Prometheus 指标

/** 成本聚合维度 */
export type CostGroupBy = 'session' | 'model' | 'intent' | 'route' | 'user'

/** 单个聚合分组统计 */
export interface CostGroup {
  group_key: string
  request_count: number
  total_tokens: number
  prompt_tokens: number
  completion_tokens: number
  cached_count: number
  avg_ttft_ms: number
}

/** 成本汇总响应（GET /api/cost/summary） */
export interface CostSummaryResponse {
  group_by: CostGroupBy
  groups: CostGroup[]
  /** 后端在非法 group_by 时返回 error 字段 */
  error?: string
}

/** 缓存统计响应（GET /api/cache/stats） */
export interface CacheStatsResponse {
  size: number
  total_hits: number
}

/** 缓存清空响应（POST /api/cache/clear） */
export interface CacheClearResponse {
  cleared: boolean
}

/** Prometheus 指标解析后的单个 metric 聚合值 */
export interface MetricEntry {
  name: string
  /** 聚合后的总值（同 name 的所有 label 求和） */
  value: number
  /** 该 metric 的所有 label 组合（原始行） */
  samples: MetricSample[]
}

/** Prometheus 文本格式的一行 sample */
export interface MetricSample {
  /** 含 label 的完整名，如 http_requests_total{method="POST",status="200"} */
  rawName: string
  value: number
}
