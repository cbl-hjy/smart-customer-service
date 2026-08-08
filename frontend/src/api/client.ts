// API 客户端：封装后端所有 HTTP 端点 + SSE 流式消费
//
// 关键约束：后端 /api/chat 是「POST + text/event-stream」，浏览器 EventSource
// 只支持 GET，因此必须用 fetch() + response.body.getReader() 手动消费流。
//
// SSE 每条事件格式：`data: {json}\n\n`，按空行切分，逐条 JSON.parse。

import type {
  ChatEvent,
  FeedbackResponse,
  HealthResponse,
  MessageResponse,
  SelfRagInfo,
  SessionResponse,
  SourceInfo,
  ToolCallInfo,
  ToolResultInfo,
} from '../types/chat'

const API_BASE: string = import.meta.env.VITE_API_BASE ?? 'http://127.0.0.1:8000'

// ---------------------------------------------------------------------------
// 普通 REST 端点
// ---------------------------------------------------------------------------

export async function healthCheck(): Promise<HealthResponse> {
  const res = await fetch(`${API_BASE}/health`)
  if (!res.ok) {
    throw new Error(`健康检查失败：HTTP ${res.status}`)
  }
  return (await res.json()) as HealthResponse
}

export async function listSessions(
  limit = 50,
  offset = 0,
): Promise<SessionResponse[]> {
  const res = await fetch(
    `${API_BASE}/api/sessions?limit=${limit}&offset=${offset}`,
  )
  if (!res.ok) {
    throw new Error(`获取会话列表失败：HTTP ${res.status}`)
  }
  const data = (await res.json()) as SessionResponse[]
  // 按最近更新时间倒序，最新会话排在最前
  return data.sort(
    (a, b) =>
      new Date(b.updated_at).getTime() - new Date(a.updated_at).getTime(),
  )
}

export async function createSession(tenantId = 'default'): Promise<SessionResponse> {
  const res = await fetch(`${API_BASE}/api/sessions`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ tenant_id: tenantId }),
  })
  if (!res.ok) {
    throw new Error(`创建会话失败：HTTP ${res.status}`)
  }
  return (await res.json()) as SessionResponse
}

export async function getSession(id: string): Promise<SessionResponse> {
  const res = await fetch(`${API_BASE}/api/sessions/${id}`)
  if (!res.ok) {
    throw new Error(`获取会话失败：HTTP ${res.status}`)
  }
  return (await res.json()) as SessionResponse
}

export async function getMessages(
  sessionId: string,
  limit = 100,
): Promise<MessageResponse[]> {
  const res = await fetch(
    `${API_BASE}/api/sessions/${sessionId}/messages?limit=${limit}`,
  )
  if (!res.ok) {
    throw new Error(`获取消息失败：HTTP ${res.status}`)
  }
  return (await res.json()) as MessageResponse[]
}

export async function closeSession(id: string): Promise<SessionResponse> {
  const res = await fetch(`${API_BASE}/api/sessions/${id}`, {
    method: 'DELETE',
  })
  if (!res.ok) {
    throw new Error(`关闭会话失败：HTTP ${res.status}`)
  }
  return (await res.json()) as SessionResponse
}

export interface FeedbackPayload {
  message_id: number
  session_id: string
  rating: number
  comment?: string
}

export async function sendFeedback(
  payload: FeedbackPayload,
): Promise<FeedbackResponse> {
  const res = await fetch(`${API_BASE}/api/feedback`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(payload),
  })
  if (!res.ok) {
    throw new Error(`提交反馈失败：HTTP ${res.status}`)
  }
  return (await res.json()) as FeedbackResponse
}

// ---------------------------------------------------------------------------
// SSE 流式聊天（POST + fetch + ReadableStream）
// ---------------------------------------------------------------------------

export interface ChatCallbacks {
  onSession?: (sessionId: string) => void
  onIntent?: (info: { intent: string; escalated: boolean; reason?: string }) => void
  onSources?: (sources: SourceInfo[]) => void
  onToolCall?: (call: ToolCallInfo) => void
  onToolResult?: (result: ToolResultInfo) => void
  onToken?: (token: string) => void
  onDone?: (
    info: {
      usage: Record<string, unknown>
      answerLength: number
      selfRag?: SelfRagInfo | null
      messageId?: number | null
      confidence?: number | null
    },
  ) => void
  onError?: (message: string) => void
}

/**
 * 发送一条聊天消息并消费 SSE 流。
 * @param message  用户消息文本
 * @param sessionId 会话 ID；为 null 时后端会自动创建新会话并通过 session 事件返回
 * @param callbacks 各事件回调
 * @param signal 可用于中断流（AbortController）
 */
export async function sendChat(
  message: string,
  sessionId: string | null,
  callbacks: ChatCallbacks,
  signal?: AbortSignal,
  userId: string = 'userA',
): Promise<void> {
  const res = await fetch(`${API_BASE}/api/chat`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({
      message,
      session_id: sessionId,
      tenant_id: 'default',
      user_id: userId,
    }),
    signal,
  })

  if (!res.ok || !res.body) {
    callbacks.onError?.(`请求失败：HTTP ${res.status}`)
    return
  }

  const reader = res.body.getReader()
  const decoder = new TextDecoder()
  let buffer = ''

  // 逐块读取，按 SSE 空行 `\n\n` 切分事件
  while (true) {
    const { value, done } = await reader.read()
    if (done) break
    buffer += decoder.decode(value, { stream: true })

    let sep: number
    while ((sep = buffer.indexOf('\n\n')) !== -1) {
      const rawBlock = buffer.slice(0, sep)
      buffer = buffer.slice(sep + 2)

      for (const line of rawBlock.split('\n')) {
        const trimmed = line.trimStart()
        if (!trimmed.startsWith('data:')) continue
        const json = trimmed.slice(5).trim()
        if (!json) continue
        try {
          const event = JSON.parse(json) as ChatEvent
          dispatchEvent(event, callbacks)
        } catch {
          // 跳过无法解析的片段（如心跳/注释行）
        }
      }
    }
  }
}

function dispatchEvent(event: ChatEvent, cb: ChatCallbacks): void {
  switch (event.type) {
    case 'session':
      cb.onSession?.(event.session_id)
      break
    case 'intent':
      cb.onIntent?.(event.data)
      break
    case 'sources':
      cb.onSources?.(event.data)
      break
    case 'tool_call':
      cb.onToolCall?.(event.data)
      break
    case 'tool_result':
      cb.onToolResult?.(event.data)
      break
    case 'token':
      cb.onToken?.(event.data)
      break
    case 'done':
      cb.onDone?.({
        usage: event.usage,
        answerLength: event.answer_length,
        selfRag: event.self_rag,
        messageId: event.message_id ?? null,
        confidence: event.confidence ?? null,
      })
      break
    case 'error':
      cb.onError?.(event.message)
      break
  }
}
