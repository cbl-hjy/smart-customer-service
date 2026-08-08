// 成本观测面板 —— 按 session/model/intent/route/user 聚合 LLM 调用成本

import { useEffect, useState } from 'react'
import { getCostSummary } from '../../api/admin'
import type { CostGroupBy, CostSummaryResponse } from '../../types/admin'

const GROUP_OPTIONS: { key: CostGroupBy; label: string }[] = [
  { key: 'model', label: '按模型' },
  { key: 'session', label: '按会话' },
  { key: 'user', label: '按用户' },
  { key: 'intent', label: '按意图' },
  { key: 'route', label: '按路由' },
]

export function CostPanel() {
  const [groupBy, setGroupBy] = useState<CostGroupBy>('model')
  const [data, setData] = useState<CostSummaryResponse | null>(null)
  const [isLoading, setIsLoading] = useState(false)
  const [error, setError] = useState<string | null>(null)

  useEffect(() => {
    setIsLoading(true)
    setError(null)
    getCostSummary(groupBy)
      .then(setData)
      .catch((e) => setError(e instanceof Error ? e.message : String(e)))
      .finally(() => setIsLoading(false))
  }, [groupBy])

  const totalTokens = data?.groups.reduce((s, g) => s + g.total_tokens, 0) ?? 0
  const totalRequests = data?.groups.reduce((s, g) => s + g.request_count, 0) ?? 0
  const totalCached = data?.groups.reduce((s, g) => s + g.cached_count, 0) ?? 0
  const cacheHitRate = totalRequests > 0 ? ((totalCached / totalRequests) * 100).toFixed(1) : '0.0'

  return (
    <div className="space-y-4">
      {/* 维度切换 */}
      <div className="flex items-center gap-1 rounded-2xl border border-hairline bg-white/5 p-1">
        {GROUP_OPTIONS.map((opt) => (
          <button
            key={opt.key}
            type="button"
            onClick={() => setGroupBy(opt.key)}
            className={`rounded-xl px-3 py-1.5 text-xs font-medium transition-all ${
              opt.key === groupBy
                ? 'bg-brand-bright text-[#04140f]'
                : 'text-ink-muted hover:text-ink'
            }`}
          >
            {opt.label}
          </button>
        ))}
      </div>

      {/* 汇总卡片 */}
      <div className="grid grid-cols-2 gap-3 lg:grid-cols-4">
        <StatCard label="总请求数" value={totalRequests.toString()} />
        <StatCard label="总 Tokens" value={totalTokens.toLocaleString()} />
        <StatCard label="缓存命中" value={totalCached.toString()} />
        <StatCard label="命中率" value={`${cacheHitRate}%`} highlight={Number(cacheHitRate) > 20} />
      </div>

      {/* 分组表格 */}
      <div className="rounded-2xl border border-hairline bg-white/[0.02]">
        <div className="border-b border-hairline px-4 py-3">
          <h3 className="text-sm font-semibold text-ink">分组明细（{groupBy}）</h3>
        </div>
        {isLoading && (
          <div className="px-4 py-8 text-center text-sm text-ink-muted">加载中…</div>
        )}
        {error && (
          <div className="px-4 py-8 text-center text-sm text-rose-300">⚠️ {error}</div>
        )}
        {data && !isLoading && data.groups.length === 0 && (
          <div className="px-4 py-8 text-center text-sm text-ink-muted">暂无成本数据</div>
        )}
        {data && data.groups.length > 0 && (
          <div className="overflow-x-auto">
            <table className="w-full text-sm">
              <thead>
                <tr className="text-left text-xs text-ink-muted">
                  <th className="px-4 py-2 font-medium">分组</th>
                  <th className="px-4 py-2 text-right font-medium">请求数</th>
                  <th className="px-4 py-2 text-right font-medium">Tokens</th>
                  <th className="px-4 py-2 text-right font-medium">缓存命中</th>
                  <th className="px-4 py-2 text-right font-medium">平均 TTFT</th>
                </tr>
              </thead>
              <tbody>
                {data.groups.map((g) => (
                  <tr key={g.group_key} className="border-t border-hairline">
                    <td className="px-4 py-2.5 font-mono text-ink">{g.group_key ?? '—'}</td>
                    <td className="px-4 py-2.5 text-right text-ink-muted">{g.request_count}</td>
                    <td className="px-4 py-2.5 text-right text-ink">{g.total_tokens.toLocaleString()}</td>
                    <td className="px-4 py-2.5 text-right text-emerald-300">{g.cached_count}</td>
                    <td className="px-4 py-2.5 text-right text-ink-muted">{g.avg_ttft_ms}ms</td>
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

function StatCard({ label, value, highlight }: { label: string; value: string; highlight?: boolean }) {
  return (
    <div className={`rounded-2xl border px-4 py-3 ${
      highlight
        ? 'border-emerald-500/30 bg-emerald-500/5'
        : 'border-hairline bg-white/[0.02]'
    }`}>
      <p className="text-xs text-ink-muted">{label}</p>
      <p className={`mt-1 font-display text-xl font-semibold ${highlight ? 'text-emerald-300' : 'text-ink'}`}>
        {value}
      </p>
    </div>
  )
}
