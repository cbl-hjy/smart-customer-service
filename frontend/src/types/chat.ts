// 智能客服 Agent —— 前后端共享类型定义
// 与后端 FastAPI 已验证的响应结构保持一致，禁止 any（使用具体类型 / unknown）。

/** RAG 检索到的知识库片段 */
export interface SourceInfo {
  source: string
  /** 纯向量相似度（0-1），rerank 前用 */
  score: number
  /** Cross-encoder rerank 归一化分（0-1），越大越相关。null=未走 rerank */
  rerank_score?: number | null
  preview: string
}

/** Agent 工具调用信息（tool_call 事件携带，LLM 决定调工具时即时上报） */
export interface ToolCallInfo {
  /** DeepSeek tool_call id，与 tool_result 配对用 */
  id: string
  /** 工具名：query_order / track_logistics / start_refund / cancel_order / search_knowledge_base / transfer_to_human / check_inventory */
  name: string
  /** LLM 解析出的参数（user_id 由后端注入，前端拿不到也不需要） */
  arguments: Record<string, unknown>
}

/** Agent 工具执行结果（tool_result 事件携带，工具执行完毕上报） */
export interface ToolResultInfo {
  /** 关联的 tool_call id */
  tool_call_id: string
  /** 工具名（与 ToolCallInfo.name 一致） */
  name: string
  /** 工具执行结果（结构因工具而异） */
  result: unknown
}

/** 单条消息上的工具调用条目（前端把 tool_call + 配对的 tool_result 合并展示） */
export interface ToolCallEntry {
  call: ToolCallInfo
  /** 配对的结果；流式中可能暂未到达（undefined = 进行中） */
  result?: ToolResultInfo | null
}

/** Self-RAG 自我校验信号（Phase 5，后端 done 事件携带）。
 *  fail-open：异常时 grounded 默认 true，前端据此展示「已自我校验」徽标。 */
export interface SelfRagInfo {
  /** 回答是否完全基于上下文（null=未做反思/异常兜底） */
  grounded: boolean | null
  /** grounded 置信度 0-1（可能为 null） */
  confidence: number | null
  /** 是否真的做了多跳补缺补充检索 */
  refined: boolean
  /** 模型判断缺失的信息点（补充检索所用，前端可忽略） */
  missing: string[]
}

/** SSE 流式事件（后端 /api/chat 返回，POST + text/event-stream） */
export type ChatEvent =
  | { type: 'session'; session_id: string }
  | { type: 'intent'; data: { intent: string; escalated: boolean; reason?: string } }
  | { type: 'sources'; data: SourceInfo[] }
  | { type: 'tool_call'; data: ToolCallInfo }
  | { type: 'tool_result'; data: ToolResultInfo }
  | { type: 'token'; data: string }
  | { type: 'done'; usage: Record<string, unknown>; answer_length: number; intent?: { intent: string; escalated: boolean; reason?: string } | null; escalated?: boolean; self_rag?: SelfRagInfo | null; message_id?: number | null; confidence?: number | null }
  | { type: 'error'; message: string }

/** 会话信息 */
export interface SessionResponse {
  session_id: string
  tenant_id: string
  status: string
  message_count: number
  created_at: string
  updated_at: string
}

/** 单条消息（含 RAG 来源与置信度） */
export interface MessageResponse {
  id: number
  session_id: string
  role: 'user' | 'assistant'
  content: string
  created_at: string
  sources?: SourceInfo[] | null
  confidence?: number | null
  intent?: string | null
  escalated?: boolean
  /** Self-RAG 自我校验信号（流式 done 事件携带；后端若未持久化则为 null，由流式事件兜底） */
  self_rag?: SelfRagInfo | null
  /** Agent 工具调用链（assistant 消息专属，流式期间逐步累积；user 消息为 undefined） */
  tool_calls?: ToolCallEntry[]
  /** 前端本地插入的特殊消息类型（后端不返回此字段）：
   *  'escalation' = 用户点击「转人工」后即时展示的「人工交接」卡片，纯客户端态、不参与后端存储。 */
  kind?: 'escalation'
}

/** 健康检查响应 */
export interface HealthResponse {
  status: string
  knowledge_base_count: number
  model_loaded: boolean
}

/** 反馈提交响应 */
export interface FeedbackResponse {
  id: number
  message_id: number
  rating: number
  comment?: string
}
