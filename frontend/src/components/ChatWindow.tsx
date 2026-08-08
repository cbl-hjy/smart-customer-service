import type { MessageResponse } from '../types/chat'
import { MessageBubble } from './MessageBubble'
import { TypingIndicator } from './TypingIndicator'

interface ChatWindowProps {
  messages: MessageResponse[]
  isStreaming: boolean
  sessionId: string | null
  onFeedback: (messageId: number, rating: number, comment?: string) => Promise<void>
  onLoadSuggested?: (q: string) => void
}

const SUGGESTIONS = ['如何申请退款？', '物流一般多久能到？', '支持哪些支付方式？']

export function ChatWindow({
  messages,
  isStreaming,
  sessionId,
  onFeedback,
  onLoadSuggested,
}: ChatWindowProps) {
  const isEmpty = messages.length === 0 && !isStreaming

  return (
    <main className="relative z-10 flex-1 overflow-y-auto">
      {isEmpty ? (
        <div className="mx-auto flex h-full max-w-2xl flex-col items-center justify-center px-4 text-center">
          {/* 装饰：图标背后的极光光晕 */}
          <div className="relative mb-5">
            <div
              className="absolute inset-0 -z-10 scale-150 rounded-full opacity-70 blur-2xl"
              style={{
                background:
                  'radial-gradient(circle, rgba(45,212,191,0.35), transparent 70%)',
              }}
              aria-hidden="true"
            />
            <div className="flex h-16 w-16 items-center justify-center rounded-2xl bg-brand-bright/15 text-brand-bright ring-1 ring-brand-bright/25">
              <svg
                viewBox="0 0 24 24"
                fill="none"
                stroke="currentColor"
                strokeWidth="1.6"
                strokeLinecap="round"
                strokeLinejoin="round"
                className="h-8 w-8"
                aria-hidden="true"
              >
                <rect x="4" y="8" width="16" height="11" rx="2.5" />
                <path d="M12 4v4M8.5 13h.01M15.5 13h.01M9 16h6" />
                <path d="M2 13v3M22 13v3" />
              </svg>
            </div>
          </div>
          <h2 className="font-display text-2xl font-semibold text-ink">
            有什么可以帮您？
          </h2>
          <p className="mt-2 max-w-md text-sm leading-relaxed text-ink-muted">
            我是电商智能客服，基于知识库为您解答。每条回答都标注来源，并自我校验可信度。
          </p>
          <div className="mt-6 flex flex-wrap justify-center gap-2">
            {SUGGESTIONS.map((q) => (
              <button
                key={q}
                type="button"
                onClick={() => onLoadSuggested?.(q)}
                className="btn-ghost px-3 py-2 text-sm"
              >
                {q}
              </button>
            ))}
          </div>
        </div>
      ) : (
        <div className="mx-auto max-w-3xl space-y-4 px-4 py-6">
          <section aria-label="对话消息" aria-live="polite" className="space-y-4">
            {messages.map((m, i) => (
              <MessageBubble
                key={m.id}
                message={m}
                index={i}
                sessionId={sessionId}
                isStreaming={isStreaming}
                onFeedback={onFeedback}
              />
            ))}
          </section>

          {isStreaming && (
            <div className="flex items-center gap-2 pl-1">
              <TypingIndicator />
            </div>
          )}
        </div>
      )}
    </main>
  )
}
