// 工单系统 hook —— 列表拉取 / 详情查看 / 客服侧状态流转
//
// 设计：
// - loadTickets(userId): 拉取用户工单列表
// - selectTicket(id): 拉取详情（含 effective_priority）
// - doAction(action): 客服侧流转（progress/resolve/close），成功后刷新详情+列表
// - refresh(): 手动刷新当前用户的工单列表
//
// fail-open 策略：任何异常写入 error 状态，不抛出，UI 用 toast/banner 展示。

import { useCallback, useEffect, useRef, useState } from 'react'
import type { Ticket, TicketAction } from '../types/ticket'
import { getTicket, listTickets, transitionTicket } from '../api/tickets'

export interface UseTicketsResult {
  tickets: Ticket[]
  currentTicket: Ticket | null
  isLoadingList: boolean
  isLoadingDetail: boolean
  isTransitioning: boolean
  error: string | null
  loadTickets: (userId: string) => Promise<void>
  selectTicket: (ticketId: string, userId: string) => Promise<void>
  doAction: (ticketId: string, action: TicketAction) => Promise<void>
  refresh: () => Promise<void>
  clearError: () => void
}

export function useTickets(initialUserId?: string): UseTicketsResult {
  const [tickets, setTickets] = useState<Ticket[]>([])
  const [currentTicket, setCurrentTicket] = useState<Ticket | null>(null)
  const [isLoadingList, setIsLoadingList] = useState(false)
  const [isLoadingDetail, setIsLoadingDetail] = useState(false)
  const [isTransitioning, setIsTransitioning] = useState(false)
  const [error, setError] = useState<string | null>(null)

  const userIdRef = useRef<string | undefined>(initialUserId)
  useEffect(() => {
    userIdRef.current = initialUserId
  }, [initialUserId])

  const loadTickets = useCallback(async (userId: string) => {
    userIdRef.current = userId
    setIsLoadingList(true)
    setError(null)
    try {
      const list = await listTickets(userId)
      setTickets(list)
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e))
      setTickets([])
    } finally {
      setIsLoadingList(false)
    }
  }, [])

  const selectTicket = useCallback(async (ticketId: string, userId: string) => {
    setIsLoadingDetail(true)
    setError(null)
    try {
      const detail = await getTicket(ticketId, userId)
      setCurrentTicket(detail)
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e))
      setCurrentTicket(null)
    } finally {
      setIsLoadingDetail(false)
    }
  }, [])

  const doAction = useCallback(
    async (ticketId: string, action: TicketAction) => {
      setIsTransitioning(true)
      setError(null)
      try {
        const updated = await transitionTicket(ticketId, action)
        setCurrentTicket(updated)
        setTickets((prev) =>
          prev.map((t) => (t.ticket_id === ticketId ? { ...t, ...updated } : t)),
        )
      } catch (e) {
        setError(e instanceof Error ? e.message : String(e))
      } finally {
        setIsTransitioning(false)
      }
    },
    [],
  )

  const refresh = useCallback(async () => {
    if (userIdRef.current) {
      await loadTickets(userIdRef.current)
    }
  }, [loadTickets])

  const clearError = useCallback(() => setError(null), [])

  return {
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
  }
}
