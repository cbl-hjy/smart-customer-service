// 工单列表 —— 左侧列表，复用 SessionList 的玻璃面板风格

import type { Ticket } from '../../types/ticket'
import { StatusBadge, PriorityBadge } from './TicketBadges'

interface TicketListProps {
  tickets: Ticket[]
  currentTicketId: string | null
  isLoading: boolean
  onSelect: (id: string) => void
  onRefresh: () => void
  /** 空状态文案 */
  emptyHint?: string
  /** 标题 */
  title?: string
}

function formatTime(iso: string | null): string {
  if (!iso) return ''
  const d = new Date(iso)
  if (Number.isNaN(d.getTime())) return ''
  return d.toLocaleString('zh-CN', {
    month: '2-digit',
    day: '2-digit',
    hour: '2-digit',
    minute: '2-digit',
  })
}

export function TicketList({
  tickets,
  currentTicketId,
  isLoading,
  onSelect,
  onRefresh,
  emptyHint = '暂无工单',
  title = '工单列表',
}: TicketListProps) {
  return (
    <aside className="flex h-full w-full flex-col">
      <div className="flex items-center justify-between px-4 py-3">
        <span className="text-sm font-semibold text-ink">{title}</span>
        <button
          type="button"
          onClick={onRefresh}
          className="btn-ghost h-8 w-8 p-0"
          aria-label="刷新工单列表"
          title="刷新"
        >
          <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round" className="h-4 w-4">
            <path d="M23 4v6h-6M1 20v-6h6" />
            <path d="M3.51 9a9 9 0 0 1 14.85-3.36L23 10M1 14l4.64 4.36A9 9 0 0 0 20.49 15" />
          </svg>
        </button>
      </div>

      <nav className="flex-1 overflow-y-auto px-2 pb-3">
        {isLoading && tickets.length === 0 && (
          <p className="px-2 py-6 text-center text-sm text-ink-muted">加载中…</p>
        )}
        {!isLoading && tickets.length === 0 && (
          <div className="px-4 py-10 text-center">
            <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.5" strokeLinecap="round" strokeLinejoin="round" className="mx-auto mb-2 h-8 w-8 text-ink-muted/40">
              <path d="M21 16V8a2 2 0 0 0-1-1.73l-7-4a2 2 0 0 0-2 0l-7 4A2 2 0 0 0 3 8v8a2 2 0 0 0 1 1.73l7 4a2 2 0 0 0 2 0l7-4A2 2 0 0 0 21 16z" />
            </svg>
            <p className="text-sm text-ink-muted">{emptyHint}</p>
          </div>
        )}

        <ul className="space-y-1">
          {tickets.map((t) => {
            const active = t.ticket_id === currentTicketId
            return (
              <li key={t.ticket_id}>
                <div
                  role="button"
                  tabIndex={0}
                  aria-current={active ? 'true' : undefined}
                  onClick={() => onSelect(t.ticket_id)}
                  onKeyDown={(e) => {
                    if (e.key === 'Enter' || e.key === ' ') {
                      e.preventDefault()
                      onSelect(t.ticket_id)
                    }
                  }}
                  className={`group cursor-pointer rounded-xl border px-3 py-2.5 transition-all ${
                    active
                      ? 'border-brand-bright/40 bg-brand-bright/10 shadow-glow'
                      : 'border-hairline bg-white/[0.02] hover:bg-white/5 hover:border-hairline'
                  }`}
                >
                  <div className="mb-1.5 flex items-center justify-between gap-2">
                    <span className={`truncate text-xs font-mono ${active ? 'text-brand-bright' : 'text-ink-muted'}`}>
                      {t.ticket_id}
                    </span>
                    <StatusBadge status={t.status} />
                  </div>
                  <p className={`mb-2 truncate text-sm ${active ? 'text-ink' : 'text-ink/90'}`}>
                    {t.reason}
                  </p>
                  <div className="flex items-center justify-between gap-2 text-xs text-ink-muted">
                    <PriorityBadge priority={t.effective_priority ?? t.priority} />
                    <span>{formatTime(t.created_at)}</span>
                  </div>
                </div>
              </li>
            )
          })}
        </ul>
      </nav>
    </aside>
  )
}
