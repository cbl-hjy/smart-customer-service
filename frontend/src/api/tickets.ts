// 工单系统 API client —— 用户侧查询 + 客服侧状态流转
//
// 后端端点（prefix /api/tickets）:
//   GET    /api/tickets?user_id=xxx          用户工单列表（user_id 隔离）
//   GET    /api/tickets/{id}?user_id=xxx      工单详情（含 effective_priority）
//   POST   /api/tickets/{id}/progress         客服接单 open→in_progress
//   POST   /api/tickets/{id}/resolve          客服解决 in_progress→resolved
//   POST   /api/tickets/{id}/close            关闭工单 resolved→closed

import type {
  Ticket,
  TicketAction,
  TicketListResponse,
} from '../types/ticket'

const API_BASE: string = import.meta.env.VITE_API_BASE ?? 'http://127.0.0.1:8000'

/** 拉取用户工单列表（按 user_id 隔离） */
export async function listTickets(userId: string): Promise<Ticket[]> {
  const res = await fetch(`${API_BASE}/api/tickets?user_id=${encodeURIComponent(userId)}`)
  if (!res.ok) {
    throw new Error(`获取工单列表失败：HTTP ${res.status}`)
  }
  const data = (await res.json()) as TicketListResponse
  return data.tickets
}

/** 拉取工单详情（含 effective_priority） */
export async function getTicket(
  ticketId: string,
  userId: string,
): Promise<Ticket> {
  const res = await fetch(
    `${API_BASE}/api/tickets/${encodeURIComponent(ticketId)}?user_id=${encodeURIComponent(userId)}`,
  )
  if (!res.ok) {
    throw new Error(`获取工单详情失败：HTTP ${res.status}`)
  }
  return (await res.json()) as Ticket
}

/** 客服侧状态流转（progress/resolve/close，无需 user_id） */
export async function transitionTicket(
  ticketId: string,
  action: TicketAction,
): Promise<Ticket> {
  const res = await fetch(
    `${API_BASE}/api/tickets/${encodeURIComponent(ticketId)}/${action}`,
    { method: 'POST' },
  )
  if (!res.ok) {
    // 400 = 非法状态转换，404 = 工单不存在
    let detail = `HTTP ${res.status}`
    try {
      const body = await res.json()
      if (body?.detail) detail = body.detail
    } catch {
      /* ignore */
    }
    throw new Error(`工单状态流转失败：${detail}`)
  }
  return (await res.json()) as Ticket
}
