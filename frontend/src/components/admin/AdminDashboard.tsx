// 管理后台主面板 —— 内部 tab 切换：成本观测 / 缓存管理 / Prometheus 指标

import { useState } from 'react'
import { CostPanel } from './CostPanel'
import { CachePanel } from './CachePanel'
import { MetricsPanel } from './MetricsPanel'

type AdminTab = 'cost' | 'cache' | 'metrics'

const TABS: { key: AdminTab; label: string; icon: React.ReactNode }[] = [
  {
    key: 'cost',
    label: '成本观测',
    icon: (
      <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round" className="h-4 w-4">
        <path d="M12 2v20M17 5H9.5a3.5 3.5 0 0 0 0 7h5a3.5 3.5 0 0 1 0 7H6" />
      </svg>
    ),
  },
  {
    key: 'cache',
    label: '缓存管理',
    icon: (
      <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round" className="h-4 w-4">
        <path d="M22 12h-4l-3 9L9 3l-3 9H2" />
      </svg>
    ),
  },
  {
    key: 'metrics',
    label: '实时指标',
    icon: (
      <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round" className="h-4 w-4">
        <path d="M3 3v18h18" />
        <path d="M18 17V9M13 17V5M8 17v-3" />
      </svg>
    ),
  },
]

export function AdminDashboard() {
  const [tab, setTab] = useState<AdminTab>('cost')

  return (
    <div className="h-full overflow-y-auto px-4 py-4 lg:px-6">
      <div className="mx-auto max-w-5xl">
        {/* 标题 */}
        <div className="mb-4">
          <h2 className="font-display text-lg font-semibold text-ink">管理后台</h2>
          <p className="mt-0.5 text-xs text-ink-muted">
            成本观测 · 缓存管理 · 实时指标监控
          </p>
        </div>

        {/* 内部 tab */}
        <div className="mb-5 flex items-center gap-1 rounded-2xl border border-hairline bg-white/5 p-1 sm:w-fit">
          {TABS.map((t) => (
            <button
              key={t.key}
              type="button"
              onClick={() => setTab(t.key)}
              aria-pressed={t.key === tab}
              className={`inline-flex flex-1 items-center justify-center gap-1.5 rounded-xl px-4 py-2 text-sm font-medium transition-all sm:flex-none ${
                t.key === tab
                  ? 'bg-brand-bright text-[#04140f] shadow-glow'
                  : 'text-ink-muted hover:text-ink hover:bg-white/5'
              }`}
            >
              {t.icon}
              {t.label}
            </button>
          ))}
        </div>

        {/* 内容区 */}
        {tab === 'cost' && <CostPanel />}
        {tab === 'cache' && <CachePanel />}
        {tab === 'metrics' && <MetricsPanel />}
      </div>
    </div>
  )
}
