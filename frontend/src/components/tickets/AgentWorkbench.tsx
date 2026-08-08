// 客服工作台 —— 客服侧工单处理台
// 左侧工单列表（按当前选中用户查看）+ 右侧详情（带接单/解决/关闭按钮）
// 客服侧操作（progress/resolve/close）不需要 user_id，后端 demo 阶段无鉴权

import { useEffect } from 'react'
import { useTickets } from '../../hooks/useTickets'
import { TicketList } from './TicketList'
import { TicketDetail } from './TicketDetail'

interface AgentWorkbenchProps {
  /** 当前查看的用户 ID（客服选择查看哪个用户的工单） */
  userId: string
  /** 可切换的用户列表 */
  availableUsers: string[]
  onSwitchUser: (uid: string) => void
}

export function AgentWorkbench({ userId, availableUsers, onSwitchUser }: AgentWorkbenchProps) {
  const {
    tickets,
    currentTicket,
    isLoadingList,
    isLoadingDetail,
    isTransitioning,
    error,
    loadTickets,
    selectTicket,
    doAction,
    refresh,
    clearError,
  } = useTickets(userId)

  useEffect(() => {
    void loadTickets(userId)
  }, [userId, loadTickets])

  // 统计待处理工单
  const pendingCount = tickets.filter((t) => t.status === 'open').length
  const processingCount = tickets.filter((t) => t.status === 'in_progress').length

  return (
    <div className="flex h-full min-h-0 flex-col">
      {/* 客服台顶栏：用户切换 + 统计 */}
      <div className="flex items-center justify-between gap-3 border-b border-hairline glass-panel px-4 py-3">
        <div className="flex items-center gap-2">
          <span className="text-sm font-semibold text-ink">客服工作台</span>
          <span className="rounded-full bg-amber-500/15 px-2 py-0.5 text-xs text-amber-300">
            待处理 {pendingCount}
          </span>
          {processingCount > 0 && (
            <span className="rounded-full bg-sky-500/15 px-2 py-0.5 text-xs text-sky-300">
              处理中 {processingCount}
            </span>
          )}
        </div>

        {/* 客服切换查看的用户视角 */}
        <div className="flex items-center gap-1.5">
          <span className="hidden text-xs text-ink-muted sm:inline">查看用户</span>
          <div className="flex items-center rounded-full border border-hairline bg-white/5 p-0.5">
            {availableUsers.map((uid) => (
              <button
                key={uid}
                type="button"
                onClick={() => onSwitchUser(uid)}
                className={`rounded-full px-2.5 py-1 text-xs font-medium transition-colors ${
                  uid === userId
                    ? 'bg-brand-bright text-[#04140f]'
                    : 'text-ink-muted hover:text-ink'
                }`}
                aria-pressed={uid === userId}
              >
                {uid}
              </button>
            ))}
          </div>
        </div>
      </div>

      {error && (
        <div className="flex items-center justify-between gap-2 bg-rose-500/10 px-4 py-2 text-sm text-rose-300">
          <span>⚠️ {error}</span>
          <button type="button" onClick={clearError} className="rounded px-2 py-0.5 hover:bg-rose-500/20">
            关闭
          </button>
        </div>
      )}

      <div className="flex min-h-0 flex-1">
        {/* 左侧：工单列表 */}
        <div className="hidden w-[300px] shrink-0 border-r border-hairline glass-panel md:block">
          <TicketList
            tickets={tickets}
            currentTicketId={currentTicket?.ticket_id ?? null}
            isLoading={isLoadingList}
            onSelect={(id) => void selectTicket(id, userId)}
            onRefresh={() => void refresh()}
            emptyHint={`用户 ${userId} 暂无工单`}
            title={`${userId} 的工单`}
          />
        </div>

        {/* 右侧：详情 + 操作按钮 */}
        <div className="relative z-10 flex min-w-0 flex-1 flex-col">
          <div className="min-h-0 flex-1">
            <TicketDetail
              ticket={currentTicket}
              isLoading={isLoadingDetail}
              agentMode
              isTransitioning={isTransitioning}
              onAction={(id, action) => void doAction(id, action)}
            />
          </div>
        </div>
      </div>
    </div>
  )
}
