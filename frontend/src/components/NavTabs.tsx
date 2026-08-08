// 顶部视图切换 Tab —— 聊天 / 我的工单 / 客服台 / 管理后台
// 胶囊式 segmented control，放在 Header 下方。桌面端居中，移动端可横向滚动。

import type { ViewKey } from '../views'

interface NavTabsProps {
  current: ViewKey
  onChange: (view: ViewKey) => void
  ticketBadge?: number
}

const TABS: { key: ViewKey; label: string; icon: React.ReactNode }[] = [
  {
    key: 'chat',
    label: '智能客服',
    icon: (
      <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round" className="h-4 w-4">
        <path d="M21 11.5a8.38 8.38 0 0 1-.9 3.8 8.5 8.5 0 0 1-7.6 4.7 8.38 8.38 0 0 1-3.8-.9L3 21l1.9-5.7a8.38 8.38 0 0 1-.9-3.8 8.5 8.5 0 0 1 4.7-7.6 8.38 8.38 0 0 1 3.8-.9h.5a8.48 8.48 0 0 1 8 8v.5z" />
      </svg>
    ),
  },
  {
    key: 'tickets',
    label: '我的工单',
    icon: (
      <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round" className="h-4 w-4">
        <path d="M21 16V8a2 2 0 0 0-1-1.73l-7-4a2 2 0 0 0-2 0l-7 4A2 2 0 0 0 3 8v8a2 2 0 0 0 1 1.73l7 4a2 2 0 0 0 2 0l7-4A2 2 0 0 0 21 16z" />
        <path d="M3.27 6.96 12 12.01l8.73-5.05M12 22.08V12" />
      </svg>
    ),
  },
  {
    key: 'agent',
    label: '客服台',
    icon: (
      <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round" className="h-4 w-4">
        <path d="M16 21v-2a4 4 0 0 0-4-4H6a4 4 0 0 0-4 4v2" />
        <circle cx="9" cy="7" r="4" />
        <path d="M22 21v-2a4 4 0 0 0-3-3.87M16 3.13a4 4 0 0 1 0 7.75" />
      </svg>
    ),
  },
  {
    key: 'admin',
    label: '管理后台',
    icon: (
      <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round" className="h-4 w-4">
        <path d="M3 3v18h18" />
        <path d="M18 17V9M13 17V5M8 17v-3" />
      </svg>
    ),
  },
]

export function NavTabs({ current, onChange, ticketBadge }: NavTabsProps) {
  return (
    <nav
      aria-label="视图切换"
      className="flex items-center gap-1 overflow-x-auto border-b border-hairline glass-panel px-3 py-2"
    >
      <div className="mx-auto flex items-center gap-1 rounded-2xl border border-hairline bg-white/5 p-1">
        {TABS.map((tab) => {
          const active = tab.key === current
          return (
            <button
              key={tab.key}
              type="button"
              onClick={() => onChange(tab.key)}
              aria-pressed={active}
              className={`relative inline-flex items-center gap-1.5 rounded-xl px-3 py-1.5 text-xs font-medium transition-all ${
                active
                  ? 'bg-brand-bright text-[#04140f] shadow-glow'
                  : 'text-ink-muted hover:text-ink hover:bg-white/5'
              }`}
            >
              {tab.icon}
              <span className="whitespace-nowrap">{tab.label}</span>
              {tab.key === 'tickets' && ticketBadge && ticketBadge > 0 ? (
                <span className="absolute -right-1 -top-1 flex h-4 min-w-4 items-center justify-center rounded-full bg-rose-500 px-1 text-[10px] font-bold text-white">
                  {ticketBadge > 99 ? '99+' : ticketBadge}
                </span>
              ) : null}
            </button>
          )
        })}
      </div>
    </nav>
  )
}
