// Prometheus 指标面板 —— 抓取 /metrics 并解析展示关键指标

import { useCallback, useEffect, useState } from 'react'
import { getMetrics } from '../../api/admin'
import type { MetricEntry } from '../../types/admin'

/** 需要重点展示的指标（其他指标折叠展示） */
const HIGHLIGHT_METRICS = [
  'http_requests_total',
  'http_errors_total',
  'tool_calls_total',
  'refunds_processed_total',
  'membership_queries_total',
  'coupons_redeemed_total',
  'llm_tokens_total',
  'cache_hits_total',
]

export function MetricsPanel() {
  const [metrics, setMetrics] = useState<MetricEntry[]>([])
  const [isLoading, setIsLoading] = useState(false)
  const [error, setError] = useState<string | null>(null)
  const [showAll, setShowAll] = useState(false)

  const load = useCallback(async () => {
    setIsLoading(true)
    setError(null)
    try {
      const m = await getMetrics()
      setMetrics(m)
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e))
    } finally {
      setIsLoading(false)
    }
  }, [])

  useEffect(() => {
    void load()
    // 每 15 秒自动刷新
    const timer = setInterval(() => void load(), 15000)
    return () => clearInterval(timer)
  }, [load])

  const highlighted = metrics.filter((m) => HIGHLIGHT_METRICS.includes(m.name))
  const others = metrics.filter((m) => !HIGHLIGHT_METRICS.includes(m.name))

  return (
    <div className="space-y-4">
      <div className="flex items-center justify-between">
        <p className="text-xs text-ink-muted">每 15 秒自动刷新</p>
        <button
          type="button"
          onClick={() => void load()}
          disabled={isLoading}
          className="btn-ghost h-8 w-8 p-0"
          aria-label="手动刷新"
          title="手动刷新"
        >
          <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round" className={`h-4 w-4 ${isLoading ? 'animate-spin' : ''}`}>
            <path d="M23 4v6h-6M1 20v-6h6" />
            <path d="M3.51 9a9 9 0 0 1 14.85-3.36L23 10M1 14l4.64 4.36A9 9 0 0 0 20.49 15" />
          </svg>
        </button>
      </div>

      {error && (
        <div className="rounded-2xl border border-rose-500/30 bg-rose-500/5 px-4 py-3 text-sm text-rose-300">
          ⚠️ {error}
        </div>
      )}

      {/* 关键指标网格 */}
      <div className="grid grid-cols-2 gap-3 lg:grid-cols-4">
        {HIGHLIGHT_METRICS.map((name) => {
          const entry = highlighted.find((m) => m.name === name)
          const value = entry?.value ?? 0
          return (
            <MetricCard key={name} name={name} value={value} samples={entry?.samples.length ?? 0} />
          )
        })}
      </div>

      {/* 全部指标（折叠） */}
      <div className="rounded-2xl border border-hairline bg-white/[0.02]">
        <button
          type="button"
          onClick={() => setShowAll((v) => !v)}
          className="flex w-full items-center justify-between px-4 py-3 text-sm font-semibold text-ink"
        >
          <span>全部指标（{metrics.length}）</span>
          <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round" className={`h-4 w-4 transition-transform ${showAll ? 'rotate-180' : ''}`}>
            <path d="M6 9l6 6 6-6" />
          </svg>
        </button>
        {showAll && (
          <div className="max-h-80 overflow-y-auto border-t border-hairline">
            <table className="w-full text-xs">
              <tbody>
                {others.map((m) => (
                  <tr key={m.name} className="border-b border-hairline last:border-0">
                    <td className="px-4 py-2 font-mono text-ink-muted">{m.name}</td>
                    <td className="px-4 py-2 text-right text-ink">{m.value.toLocaleString()}</td>
                    <td className="px-4 py-2 text-right text-ink-muted">{m.samples.length} samples</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </div>
    </div>
  )
}

const METRIC_LABELS: Record<string, { label: string; color: string }> = {
  http_requests_total: { label: 'HTTP 请求', color: 'text-sky-300' },
  http_errors_total: { label: 'HTTP 错误', color: 'text-rose-300' },
  tool_calls_total: { label: '工具调用', color: 'text-brand-bright' },
  refunds_processed_total: { label: '退款处理', color: 'text-amber-300' },
  membership_queries_total: { label: '会员查询', color: 'text-violet-300' },
  coupons_redeemed_total: { label: '优惠券核销', color: 'text-emerald-300' },
  llm_tokens_total: { label: 'LLM Tokens', color: 'text-indigo-300' },
  cache_hits_total: { label: '缓存命中', color: 'text-emerald-300' },
}

function MetricCard({ name, value, samples }: { name: string; value: number; samples: number }) {
  const cfg = METRIC_LABELS[name]
  return (
    <div className="rounded-2xl border border-hairline bg-white/[0.02] px-4 py-3">
      <p className="text-xs text-ink-muted">{cfg?.label ?? name}</p>
      <p className={`mt-1 font-display text-xl font-semibold ${cfg?.color ?? 'text-ink'}`}>
        {value.toLocaleString()}
      </p>
      <p className="mt-0.5 text-[10px] text-ink-muted/60">{samples} 维度</p>
    </div>
  )
}
