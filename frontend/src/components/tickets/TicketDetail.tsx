// 工单详情 —— 右侧详情面板，含 SLA 时间线 + 客服侧操作按钮

import type { Ticket, TicketAction } from '../../types/ticket'
import { StatusBadge, PriorityBadge, EscalationFlag } from './TicketBadges'

interface TicketDetailProps {
  ticket: Ticket | null
  isLoading: boolean
  /** 客服模式：显示状态流转按钮 */
  agentMode?: boolean
  isTransitioning?: boolean
  onAction?: (ticketId: string, action: TicketAction) => void
}

function formatTime(iso: string | null): string {
  if (!iso) return '—'
  const d = new Date(iso)
  if (Number.isNaN(d.getTime())) return '—'
  return d.toLocaleString('zh-CN', {
    year: 'numeric',
    month: '2-digit',
    day: '2-digit',
    hour: '2-digit',
    minute: '2-digit',
  })
}

/** 根据当前状态返回可执行的动作 */
function nextAction(status: Ticket['status']): { action: TicketAction; label: string } | null {
  switch (status) {
    case 'open':
      return { action: 'progress', label: '接单处理' }
    case 'in_progress':
      return { action: 'resolve', label: '标记已解决' }
    case 'resolved':
      return { action: 'close', label: '关闭工单' }
    default:
      return null
  }
}

export function TicketDetail({
  ticket,
  isLoading,
  agentMode = false,
  isTransitioning = false,
  onAction,
}: TicketDetailProps) {
  if (isLoading) {
    return (
      <div className="flex h-full items-center justify-center">
        <div className="flex items-center gap-2 text-sm text-ink-muted">
          <span className="dot h-2 w-2 rounded-full bg-brand-bright" />
          <span className="dot h-2 w-2 rounded-full bg-brand-bright" />
          <span className="dot h-2 w-2 rounded-full bg-brand-bright" />
          <span className="ml-2">加载工单详情…</span>
        </div>
      </div>
    )
  }

  if (!ticket) {
    return (
      <div className="flex h-full flex-col items-center justify-center px-6 text-center">
        <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.5" strokeLinecap="round" strokeLinejoin="round" className="mb-3 h-12 w-12 text-ink-muted/30">
          <path d="M21 16V8a2 2 0 0 0-1-1.73l-7-4a2 2 0 0 0-2 0l-7 4A2 2 0 0 0 3 8v8a2 2 0 0 0 1 1.73l7 4a2 2 0 0 0 2 0l7-4A2 2 0 0 0 21 16z" />
          <path d="M3.27 6.96 12 12.01l8.73-5.05M12 22.08V12" />
        </svg>
        <p className="text-sm text-ink-muted">从左侧选择工单查看详情</p>
      </div>
    )
  }

  const next = nextAction(ticket.status)
  const isClosed = ticket.status === 'closed'

  return (
    <div className="h-full overflow-y-auto px-6 py-5">
      {/* 头部：工单号 + 状态 */}
      <div className="mb-5 flex items-start justify-between gap-4">
        <div className="min-w-0">
          <h2 className="font-display text-lg font-semibold text-ink">
            {ticket.ticket_id}
          </h2>
          <p className="mt-0.5 text-xs text-ink-muted">
            创建于 {formatTime(ticket.created_at)}
          </p>
        </div>
        <StatusBadge status={ticket.status} />
      </div>

      {/* 优先级 + SLA 升级标识 */}
      <div className="mb-5 flex flex-wrap items-center gap-2">
        <span className="text-xs text-ink-muted">基础优先级</span>
        <PriorityBadge priority={ticket.priority} />
        {ticket.effective_priority && ticket.effective_priority !== ticket.priority && (
          <>
            <span className="text-xs text-ink-muted">→</span>
            <PriorityBadge priority={ticket.effective_priority} />
            <EscalationFlag priority={ticket.priority} effectivePriority={ticket.effective_priority} />
          </>
        )}
      </div>

      {/* 工单内容 */}
      <div className="mb-5 rounded-2xl border border-hairline bg-white/[0.02] p-4">
        <h3 className="mb-2 text-xs font-semibold uppercase tracking-wide text-ink-muted">
          问题描述
        </h3>
        <p className="text-sm leading-relaxed text-ink">{ticket.reason}</p>
      </div>

      {/* 关联信息 */}
      <div className="mb-5 grid grid-cols-2 gap-3">
        <InfoCard label="关联用户" value={ticket.user_id} mono />
        <InfoCard label="关联订单" value={ticket.order_id ?? '无'} mono />
      </div>

      {/* SLA 时间线 */}
      <div className="mb-5 rounded-2xl border border-hairline bg-white/[0.02] p-4">
        <h3 className="mb-3 text-xs font-semibold uppercase tracking-wide text-ink-muted">
          SLA 时间线
        </h3>
        <Timeline ticket={ticket} />
      </div>

      {/* 客服侧操作 */}
      {agentMode && next && (
        <div className="sticky bottom-0 -mx-6 -mb-5 border-t border-hairline bg-[var(--bg-1)]/80 px-6 py-4 backdrop-blur">
          <button
            type="button"
            disabled={isTransitioning}
            onClick={() => onAction?.(ticket.ticket_id, next.action)}
            className="btn-primary h-10 w-full text-sm disabled:cursor-not-allowed disabled:opacity-50"
          >
            {isTransitioning ? (
              <>
                <span className="dot h-1.5 w-1.5 rounded-full bg-[#04140f]" />
                <span className="dot h-1.5 w-1.5 rounded-full bg-[#04140f]" />
                <span className="dot h-1.5 w-1.5 rounded-full bg-[#04140f]" />
                <span className="ml-2">处理中…</span>
              </>
            ) : (
              <>
                <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.2" strokeLinecap="round" strokeLinejoin="round" className="h-4 w-4">
                  <path d="M5 12h14M12 5l7 7-7 7" />
                </svg>
                {next.label}
              </>
            )}
          </button>
        </div>
      )}

      {agentMode && isClosed && (
        <div className="rounded-xl border border-hairline bg-white/[0.02] px-4 py-3 text-center text-sm text-ink-muted">
          工单已关闭，无需进一步操作
        </div>
      )}
    </div>
  )
}

function InfoCard({ label, value, mono }: { label: string; value: string; mono?: boolean }) {
  return (
    <div className="rounded-xl border border-hairline bg-white/[0.02] px-3 py-2.5">
      <p className="mb-0.5 text-xs text-ink-muted">{label}</p>
      <p className={`truncate text-sm text-ink ${mono ? 'font-mono' : ''}`}>{value}</p>
    </div>
  )
}

function Timeline({ ticket }: { ticket: Ticket }) {
  const steps = [
    { label: '创建', time: ticket.created_at, done: true },
    { label: '响应截止', time: ticket.sla_response_deadline, done: ticket.status !== 'open' },
    { label: '解决截止', time: ticket.sla_resolve_deadline, done: ['resolved', 'closed'].includes(ticket.status) },
    { label: '已解决', time: ticket.resolved_at, done: !!ticket.resolved_at },
    { label: '已关闭', time: ticket.closed_at, done: !!ticket.closed_at },
  ]

  return (
    <ol className="relative space-y-3 border-l border-hairline pl-4">
      {steps.map((step, i) => (
        <li key={i} className="relative">
          <span
            className={`absolute -left-[1.3rem] top-1 h-2.5 w-2.5 rounded-full border-2 ${
              step.done
                ? 'border-brand-bright bg-brand-bright'
                : 'border-hairline bg-[var(--bg-1)]'
            }`}
            aria-hidden="true"
          />
          <div className="flex items-center justify-between gap-2">
            <span className={`text-sm ${step.done ? 'text-ink' : 'text-ink-muted'}`}>
              {step.label}
            </span>
            <span className="text-xs text-ink-muted">{formatTime(step.time)}</span>
          </div>
        </li>
      ))}
    </ol>
  )
}
