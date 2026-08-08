// 用户侧工单视图 —— 左侧列表 + 右侧详情（只读，无操作按钮）
// 用户只能看自己的工单（user_id 隔离红线）

import { useEffect } from 'react'
import { useTickets } from '../../hooks/useTickets'
import { TicketList } from './TicketList'
import { TicketDetail } from './TicketDetail'

interface TicketsViewProps {
  userId: string
}

export function TicketsView({ userId }: TicketsViewProps) {
  const {
    tickets,
    currentTicket,
    isLoadingList,
    isLoadingDetail,
    error,
    loadTickets,
    selectTicket,
    refresh,
    clearError,
  } = useTickets(userId)

  // userId 变化时重新拉取
  useEffect(() => {
    void loadTickets(userId)
  }, [userId, loadTickets])

  return (
    <div className="flex h-full min-h-0">
      {/* 左侧：工单列表 */}
      <div className="hidden w-[300px] shrink-0 border-r border-hairline glass-panel md:block">
        <TicketList
          tickets={tickets}
          currentTicketId={currentTicket?.ticket_id ?? null}
          isLoading={isLoadingList}
          onSelect={(id) => void selectTicket(id, userId)}
          onRefresh={() => void refresh()}
          emptyHint="您还没有工单，在客服对话中转人工后会自动创建"
          title="我的工单"
        />
      </div>

      {/* 右侧：详情 */}
      <div className="relative z-10 flex min-w-0 flex-1 flex-col">
        {error && (
          <div className="flex items-center justify-between gap-2 bg-rose-500/10 px-4 py-2 text-sm text-rose-300">
            <span>⚠️ {error}</span>
            <button type="button" onClick={clearError} className="rounded px-2 py-0.5 hover:bg-rose-500/20">
              关闭
            </button>
          </div>
        )}
        <div className="min-h-0 flex-1">
          <TicketDetail ticket={currentTicket} isLoading={isLoadingDetail} />
        </div>
      </div>
    </div>
  )
}
