import type { MessageResponse } from '../types/chat'
import { SourceCard } from './SourceCard'
import { FeedbackBar } from './FeedbackBar'
import { ToolCallCard } from './ToolCallCard'

// 意图 → 中文标签（Phase 3-B）
const INTENT_LABEL: Record<string, string> = {
  consult: '普通咨询',
  refund_dispute: '退款纠纷',
  complaint: '投诉',
  escalation: '要求人工',
  abuse: '辱骂',
  greeting: '寒暄',
  out_of_scope: '无关话题',
}

interface MessageBubbleProps {
  message: MessageResponse
  index: number
  sessionId: string | null
  isStreaming?: boolean
  onFeedback: (messageId: number, rating: number, comment?: string) => Promise<void>
}

export function MessageBubble({
  message,
  index,
  sessionId,
  isStreaming = false,
  onFeedback,
}: MessageBubbleProps) {
  // 转人工「人工交接」卡片：独立渲染，不进入普通气泡 / 意图标签 / 已转人工徽章逻辑
  if (message.kind === 'escalation') {
    return (
      <div
        className="msg-enter flex justify-start"
        style={{ animationDelay: `${Math.min(index, 8) * 40}ms` }}
      >
        <div className="flex max-w-[85%] flex-col items-start">
          <div className="w-full rounded-2xl rounded-bl-md border border-amber-400/30 bg-amber-400/10 px-4 py-3.5 text-[15px] leading-relaxed text-amber-100">
            <div className="mb-2.5 flex items-center gap-2">
              <span className="flex h-7 w-7 shrink-0 items-center justify-center rounded-full bg-amber-400/20 text-amber-300">
                <svg
                  viewBox="0 0 24 24"
                  fill="none"
                  stroke="currentColor"
                  strokeWidth="2"
                  strokeLinecap="round"
                  strokeLinejoin="round"
                  className="h-4 w-4"
                  aria-hidden="true"
                >
                  <path d="M3 14v-2a9 9 0 0 1 18 0v2" />
                  <path d="M3 14a2 2 0 0 0 2 2h1v-5H5a2 2 0 0 0-2 2z" />
                  <path d="M21 14a2 2 0 0 1-2 2h-1v-5h1a2 2 0 0 1 2 2z" />
                  <path d="M19 16v1a4 4 0 0 1-4 4h-3" />
                </svg>
              </span>
              <span className="font-display text-base font-semibold text-amber-200">
                已为您转接人工客服
              </span>
            </div>
            <ul className="space-y-2 text-amber-100/90">
              <li className="flex gap-2">
                <span className="mt-2 h-1 w-1 shrink-0 rounded-full bg-amber-300/70" />
                <span>
                  在线人工客服服务时间：
                  <b className="font-semibold text-amber-200">9:00–21:00</b>
                  （示例占位，请以官网公示为准）。
                </span>
              </li>
              <li className="flex gap-2">
                <span className="mt-2 h-1 w-1 shrink-0 rounded-full bg-amber-300/70" />
                <span>
                  如遇紧急订单 / 退款问题，可在下方输入框补充
                  <b className="font-semibold text-amber-200">订单号</b>
                  ，人工客服将优先为您处理。
                </span>
              </li>
              <li className="flex gap-2">
                <span className="mt-2 h-1 w-1 shrink-0 rounded-full bg-amber-300/70" />
                <span>
                  当前会话与历史记录将保留，供人工客服查看并跟进，请稍候。
                </span>
              </li>
            </ul>
          </div>
        </div>
      </div>
    )
  }

  const isUser = message.role === 'user'
  const isEmptyAssistant = !isUser && message.content.trim() === ''

  return (
    <div
      className={`msg-enter flex ${isUser ? 'justify-end' : 'justify-start'} ${
        isEmptyAssistant ? 'opacity-60' : ''
      }`}
      style={{ animationDelay: `${Math.min(index, 8) * 40}ms` }}
    >
      <div
        className={`flex max-w-[85%] flex-col ${
          isUser ? 'items-end' : 'items-start'
        }`}
      >
        {/* Agent 工具调用链：assistant 气泡上方展示思考过程 */}
        {!isUser && message.tool_calls && message.tool_calls.length > 0 && (
          <ToolCallCard toolCalls={message.tool_calls} isStreaming={isStreaming} />
        )}

        <div
          className={`rounded-2xl px-4 py-2.5 text-[15px] leading-relaxed ${
            isUser
              ? 'rounded-br-md bg-gradient-to-br from-brand-bright to-brand text-[#04140f] shadow-glow'
              : 'rounded-bl-md border border-hairline bg-panel text-ink'
          }`}
        >
          {isUser ? (
            <span className="whitespace-pre-wrap">{message.content}</span>
          ) : message.content ? (
            <span className="whitespace-pre-wrap">{message.content}</span>
          ) : (
            <span className="text-slate-400">正在思考…</span>
          )}
        </div>

        {!isUser && message.escalated && (
          <span className="mt-1 inline-flex items-center gap-1 rounded-full bg-amber-400/15 px-2 py-0.5 text-xs font-medium text-amber-300">
            <svg
              viewBox="0 0 24 24"
              fill="none"
              stroke="currentColor"
              strokeWidth="2"
              strokeLinecap="round"
              className="h-3 w-3"
              aria-hidden="true"
            >
              <path d="M12 9v4M12 17h.01M10.3 3.9 1.8 18a2 2 0 0 0 1.7 3h17a2 2 0 0 0 1.7-3L13.7 3.9a2 2 0 0 0-3.4 0z" />
            </svg>
            已转人工
          </span>
        )}

        {!isUser && message.intent && !message.escalated && (
          <span className="mt-1 inline-flex items-center rounded-full bg-white/5 px-2 py-0.5 text-xs font-medium text-ink-muted">
            意图 · {INTENT_LABEL[message.intent] ?? message.intent}
          </span>
        )}

        {/* 记忆点：Self-RAG「已自我校验」徽标（grounded 时才展示） */}
        {!isUser && message.self_rag?.grounded === true && (
          <span
            className="verified-badge"
            title="Self-RAG 已对回答做自我校验：基于知识库、未检测到编造"
          >
            <svg
              viewBox="0 0 24 24"
              fill="none"
              stroke="currentColor"
              strokeWidth="2.6"
              strokeLinecap="round"
              strokeLinejoin="round"
              aria-hidden="true"
            >
              <path className="check-path" d="M5 13l4 4 10-11" />
            </svg>
            已自我校验
            {message.self_rag.refined && <span className="sub">· 已补充检索</span>}
            {message.self_rag.confidence != null && (
              <span className="sub">
                · {(message.self_rag.confidence * 100).toFixed(0)}%
              </span>
            )}
          </span>
        )}

        {/* 记忆点：RAG 来源引用卡片 */}
        {!isUser && message.sources && message.sources.length > 0 && (
          <SourceCard
            sources={message.sources}
            confidence={message.confidence ?? null}
          />
        )}

        {/* 反馈条：仅对后端真实消息（id > 0）展示 */}
        {!isUser && message.id > 0 && (
          <FeedbackBar messageId={message.id} onFeedback={onFeedback} />
        )}
      </div>
    </div>
  )
}
