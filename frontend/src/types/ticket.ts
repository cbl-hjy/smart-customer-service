// 工单系统类型定义 —— 与后端 backend.py._ticket_to_dict 字段对齐

/** 工单状态机：open → in_progress → resolved → closed（不可回退） */
export type TicketStatus = 'open' | 'in_progress' | 'resolved' | 'closed'

/** 工单优先级：normal < high < urgent（SLA 超时自动升级） */
export type TicketPriority = 'normal' | 'high' | 'urgent'

/** 单条工单（后端 _ticket_to_dict 返回结构） */
export interface Ticket {
  ticket_id: string
  user_id: string
  /** 关联订单号（可空，转人工时不一定有订单上下文） */
  order_id: string | null
  reason: string
  status: TicketStatus
  /** 持久化的基础优先级（不随 SLA 变化） */
  priority: TicketPriority
  /** 实时计算的生效优先级（SLA 超时可能升级，仅查询接口返回） */
  effective_priority?: TicketPriority
  /** SLA 响应截止时间（ISO，open 状态超时升一级） */
  sla_response_deadline: string | null
  /** SLA 解决截止时间（ISO，open/in_progress 状态超时升一级） */
  sla_resolve_deadline: string | null
  created_at: string
  updated_at: string
  resolved_at: string | null
  closed_at: string | null
}

/** 工单列表响应 */
export interface TicketListResponse {
  tickets: Ticket[]
}

/** 状态机动作（客服侧） */
export type TicketAction = 'progress' | 'resolve' | 'close'
