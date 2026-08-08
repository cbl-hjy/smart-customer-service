// 工单状态/优先级徽标 —— 复用暗色 Aurora 主题配色

import type { TicketPriority, TicketStatus } from '../../types/ticket'

const STATUS_CONFIG: Record<TicketStatus, { label: string; cls: string; dot: string }> = {
  open: { label: '待处理', cls: 'bg-amber-500/15 text-amber-300 border-amber-500/30', dot: 'bg-amber-400' },
  in_progress: { label: '处理中', cls: 'bg-sky-500/15 text-sky-300 border-sky-500/30', dot: 'bg-sky-400' },
  resolved: { label: '已解决', cls: 'bg-emerald-500/15 text-emerald-300 border-emerald-500/30', dot: 'bg-emerald-400' },
  closed: { label: '已关闭', cls: 'bg-slate-500/15 text-slate-400 border-slate-500/30', dot: 'bg-slate-500' },
}

const PRIORITY_CONFIG: Record<TicketPriority, { label: string; cls: string }> = {
  normal: { label: '普通', cls: 'bg-slate-500/15 text-slate-400 border-slate-500/30' },
  high: { label: '高优', cls: 'bg-amber-500/15 text-amber-300 border-amber-500/30' },
  urgent: { label: '紧急', cls: 'bg-rose-500/15 text-rose-300 border-rose-500/30' },
}

export function StatusBadge({ status }: { status: TicketStatus }) {
  const cfg = STATUS_CONFIG[status] ?? STATUS_CONFIG.open
  return (
    <span className={`inline-flex items-center gap-1.5 rounded-full border px-2.5 py-0.5 text-xs font-medium ${cfg.cls}`}>
      <span className={`h-1.5 w-1.5 rounded-full ${cfg.dot}`} aria-hidden="true" />
      {cfg.label}
    </span>
  )
}

export function PriorityBadge({ priority }: { priority: TicketPriority }) {
  const cfg = PRIORITY_CONFIG[priority] ?? PRIORITY_CONFIG.normal
  return (
    <span className={`inline-flex items-center rounded-full border px-2.5 py-0.5 text-xs font-medium ${cfg.cls}`}>
      {cfg.label}
    </span>
  )
}

/** SLA 升级标识：effective_priority 高于 base priority 时显示 */
export function EscalationFlag({
  priority,
  effectivePriority,
}: {
  priority: TicketPriority
  effectivePriority?: TicketPriority
}) {
  if (!effectivePriority || effectivePriority === priority) return null
  const order: TicketPriority[] = ['normal', 'high', 'urgent']
  if (order.indexOf(effectivePriority) <= order.indexOf(priority)) return null
  return (
    <span
      className="inline-flex items-center gap-1 rounded-full border border-rose-500/40 bg-rose-500/10 px-2 py-0.5 text-[10px] font-semibold text-rose-300"
      title="SLA 超时已自动升级优先级"
    >
      <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.5" strokeLinecap="round" strokeLinejoin="round" className="h-3 w-3">
        <path d="M12 2L2 22h20L12 2zM12 9v4M12 17h.01" />
      </svg>
      SLA 升级
    </span>
  )
}
