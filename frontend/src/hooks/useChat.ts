// 聊天 hook：消息状态 + SSE 流式接收
//
// 设计要点：
// - 发送时本地乐观插入 user 消息与一个 assistant 占位消息，随后用 token 事件逐步填充。
// - 流式期间用 streamingRef 标记，避免切换会话时 useEffect 重新拉取覆盖正在生成的内容。
// - 流结束（done）时，后端已通过 done 事件直接回传 message_id（落库主键）与 confidence，
//   本地据此把乐观占位 assistant 消息替换为真实字段，无需额外 loadMessages 往返。
import { useCallback, useEffect, useRef, useState } from 'react'
import { getMessages, sendChat } from '../api/client'
import type { MessageResponse, SourceInfo, ToolCallEntry, ToolCallInfo, ToolResultInfo } from '../types/chat'

interface UseChatOptions {
  /** 流式过程中后端新建了会话时回调（用于登记进会话列表） */
  onSessionCreated?: (sessionId: string) => void
  userId?: string
}

interface UseChatResult {
  messages: MessageResponse[]
  isStreaming: boolean
  error: string | null
  sendMessage: (text: string) => void
  /** 立即本地插入「转人工 / 人工交接」卡片（纯客户端态，不等后端响应） */
  pushEscalationCard: () => void
  loadMessages: (sessionId: string) => Promise<MessageResponse[] | undefined>
  clearError: () => void
  currentUserId: string
}

export function useChat(
  sessionId: string | null,
  options: UseChatOptions = {},
): UseChatResult {
  const { onSessionCreated, userId = 'userA' } = options
  const [messages, setMessages] = useState<MessageResponse[]>([])
  const [isStreaming, setIsStreaming] = useState(false)
  const [error, setError] = useState<string | null>(null)

  const streamingRef = useRef(false)
  const abortRef = useRef<AbortController | null>(null)
  // 本地特殊消息（如转人工卡片）的唯一 id 序列，独立于 Date.now() 乐观 id，避免碰撞
  const localSeqRef = useRef(0)

  const loadMessages = useCallback(
    async (sid: string): Promise<MessageResponse[] | undefined> => {
      try {
        const data = await getMessages(sid)
        setMessages(data)
        return data
      } catch (e) {
        setError(e instanceof Error ? e.message : '加载消息失败')
        return undefined
      }
    },
    [],
  )

  // 切换会话时（非流式）重新加载消息；流式期间不打断
  useEffect(() => {
    if (sessionId) {
      if (streamingRef.current) return
      setMessages([])
      void loadMessages(sessionId)
    } else {
      setMessages([])
    }
  }, [sessionId, loadMessages])

  const sendMessage = useCallback(
    (text: string) => {
      const content = text.trim()
      if (!content || streamingRef.current) return

      const userMsgId = -Date.now()
      const assistantId = -Date.now() - 1
      const now = new Date().toISOString()

      const userMsg: MessageResponse = {
        id: userMsgId,
        session_id: sessionId ?? '',
        role: 'user',
        content,
        created_at: now,
      }
      const assistantPlaceholder: MessageResponse = {
        id: assistantId,
        session_id: sessionId ?? '',
        role: 'assistant',
        content: '',
        created_at: now,
        sources: [],
      }

      setMessages((prev) => [...prev, userMsg, assistantPlaceholder])
      setError(null)
      setIsStreaming(true)
      streamingRef.current = true

      const controller = new AbortController()
      abortRef.current = controller
      let realSessionId = sessionId
      let sources: SourceInfo[] = []

      void sendChat(
        content,
        sessionId,
        {
          onSession: (id) => {
            realSessionId = id
            if (!sessionId || id !== sessionId) {
              onSessionCreated?.(id)
            }
          },
          onIntent: (info) => {
            // Phase 3-B：意图分类结果即时上占位消息（转人工徽章 / 意图标签可立即显示）
            setMessages((prev) =>
              prev.map((m) =>
                m.id === assistantId
                  ? { ...m, intent: info.intent, escalated: info.escalated }
                  : m,
              ),
            )
          },
          onSources: (s) => {
            sources = s
            setMessages((prev) =>
              prev.map((m) =>
                m.id === assistantId ? { ...m, sources: s } : m,
              ),
            )
          },
          onToolCall: (call: ToolCallInfo) => {
            // 工具调用即时追加到当前 assistant 占位消息的 tool_calls 链
            setMessages((prev) =>
              prev.map((m) =>
                m.id === assistantId
                  ? { ...m, tool_calls: [...(m.tool_calls ?? []), { call }] }
                  : m,
              ),
            )
          },
          onToolResult: (result: ToolResultInfo) => {
            // 把结果回填到匹配 tool_call_id 的条目
            setMessages((prev) =>
              prev.map((m) =>
                m.id === assistantId
                  ? {
                      ...m,
                      tool_calls: (m.tool_calls ?? []).map((entry) =>
                        entry.call.id === result.tool_call_id
                          ? { ...entry, result }
                          : entry,
                      ),
                    }
                  : m,
              ),
            )
          },
          onToken: (token) => {
            setMessages((prev) =>
              prev.map((m) =>
                m.id === assistantId
                  ? { ...m, content: m.content + token }
                  : m,
              ),
            )
          },
          onDone: (info) => {
            streamingRef.current = false
            setIsStreaming(false)
            abortRef.current = null
            // 后端 done 事件携带 self_rag（Self-RAG 自我校验信号）；
            // 该字段后端未必持久化到消息表，故优先用流式事件里的值兜底。
            const selfRag = info.selfRag ?? null
            // 直接用 done 透传的 message_id / confidence 设置本地 assistant 消息真实字段，
            // 不再额外 loadMessages 往返（feedback 据此精确关联具体回答）。
            setMessages((prev) =>
              prev.map((m) =>
                m.id === assistantId
                  ? {
                      ...m,
                      id: info.messageId ?? m.id,
                      confidence: info.confidence ?? m.confidence,
                      self_rag: selfRag,
                    }
                  : m,
              ),
            )
          },
          onError: (message) => {
            streamingRef.current = false
            setIsStreaming(false)
            abortRef.current = null
            setError(message)
            setMessages((prev) =>
              prev.map((m) =>
                m.id === assistantId
                  ? { ...m, content: m.content || `⚠️ ${message}` }
                  : m,
              ),
            )
          },
        },
        controller.signal,
        userId,
      ).catch((e: unknown) => {
        // 传输层错误（如后端未启动 / 网络不可达）：fetch 会抛异常而非返回 res.ok
        streamingRef.current = false
        setIsStreaming(false)
        abortRef.current = null
        const msg = e instanceof Error ? e.message : '网络错误，无法连接服务'
        setError(msg)
        setMessages((prev) =>
          prev.map((m) =>
            m.id === assistantId
              ? { ...m, content: m.content || `⚠️ ${msg}` }
              : m,
          ),
        )
      })
    },
    [sessionId, loadMessages, onSessionCreated, userId],
  )

  const clearError = useCallback(() => setError(null), [])

  // 立即本地插入「转人工 / 人工交接」卡片（assistant 角色 + kind='escalation'）。
  // 该卡片为纯客户端态：不等后端响应，确保点击「转人工」后 UX 不卡；
  // 后端即便偶发分类失败也照常展示。done 事件仅更新 assistantId 占位（id 不同），
  // 此卡片会被原样保留。
  const pushEscalationCard = useCallback(() => {
    const cardId = -1000000 - localSeqRef.current++
    const now = new Date().toISOString()
    const card: MessageResponse = {
      id: cardId,
      session_id: sessionId ?? '',
      role: 'assistant',
      content: '',
      created_at: now,
      kind: 'escalation',
    }
    setMessages((prev) => [...prev, card])
  }, [sessionId])

  useEffect(() => {
    return () => {
      abortRef.current?.abort()
    }
  }, [])

  return {
    messages,
    isStreaming,
    error,
    sendMessage,
    pushEscalationCard,
    loadMessages,
    clearError,
    currentUserId: userId,
  }
}
