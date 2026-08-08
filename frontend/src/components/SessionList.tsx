import type { SessionResponse } from '../types/chat'

interface SessionListProps {
  sessions: SessionResponse[]
  currentSessionId: string | null
  isLoading: boolean
  onSelect: (id: string | null) => void
  onNewChat: () => void
  onClose: (id: string) => void
}

function formatTime(iso: string): string {
  const d = new Date(iso)
  if (Number.isNaN(d.getTime())) return ''
  return d.toLocaleString('zh-CN', {
    month: '2-digit',
    day: '2-digit',
    hour: '2-digit',
    minute: '2-digit',
  })
}

export function SessionList({
  sessions,
  currentSessionId,
  isLoading,
  onSelect,
  onNewChat,
  onClose,
}: SessionListProps) {
  return (
    <aside className="flex h-full w-full flex-col bg-surface">
      <div className="flex items-center justify-between px-4 py-3">
        <span className="text-sm font-semibold text-slate-500">会话</span>
        <button
          type="button"
          onClick={onNewChat}
          className="btn-primary h-8 px-3 text-sm"
          aria-label="新建会话"
        >
          <svg
            viewBox="0 0 24 24"
            fill="none"
            stroke="currentColor"
            strokeWidth="2.2"
            strokeLinecap="round"
            className="h-4 w-4"
            aria-hidden="true"
          >
            <path d="M12 5v14M5 12h14" />
          </svg>
          新建
        </button>
      </div>

      <nav aria-label="会话列表" className="flex-1 overflow-y-auto px-2 pb-3">
        {isLoading && sessions.length === 0 && (
          <p className="px-2 py-6 text-center text-sm text-slate-400">加载中…</p>
        )}
        {!isLoading && sessions.length === 0 && (
          <p className="px-2 py-6 text-center text-sm text-slate-400">
            还没有会话，点击「新建」开始
          </p>
        )}

        <ul className="space-y-1">
          {sessions.map((s) => {
            const active = s.session_id === currentSessionId
            return (
              <li key={s.session_id}>
                <div
                  role="button"
                  tabIndex={0}
                  aria-current={active ? 'true' : undefined}
                  onClick={() => onSelect(s.session_id)}
                  onKeyDown={(e) => {
                    if (e.key === 'Enter' || e.key === ' ') {
                      e.preventDefault()
                      onSelect(s.session_id)
                    }
                  }}
                  className={`group flex cursor-pointer items-center gap-2 rounded-xl px-3 py-2.5 transition-colors ${
                    active
                      ? 'bg-brand text-white shadow-soft'
                      : 'text-slate-700 hover:bg-white'
                  }`}
                >
                  <div className="min-w-0 flex-1">
                    <p
                      className={`truncate text-sm ${
                        active ? 'text-white' : 'text-slate-700'
                      }`}
                    >
                      会话 {s.session_id.slice(0, 8)}
                    </p>
                    <p
                      className={`truncate text-xs ${
                        active ? 'text-white/70' : 'text-slate-400'
                      }`}
                    >
                      {formatTime(s.updated_at)} · {s.message_count} 条
                    </p>
                  </div>
                  <button
                    type="button"
                    aria-label="关闭会话"
                    onClick={(e) => {
                      e.stopPropagation()
                      onClose(s.session_id)
                    }}
                    className={`shrink-0 rounded-lg p-1 opacity-0 transition focus-visible:opacity-100 group-hover:opacity-100 ${
                      active
                        ? 'text-white hover:bg-white/20'
                        : 'text-slate-400 hover:bg-slate-200'
                    }`}
                  >
                    <svg
                      viewBox="0 0 24 24"
                      fill="none"
                      stroke="currentColor"
                      strokeWidth="2"
                      strokeLinecap="round"
                      className="h-4 w-4"
                      aria-hidden="true"
                    >
                      <path d="M6 6l12 12M18 6L6 18" />
                    </svg>
                  </button>
                </div>
              </li>
            )
          })}
        </ul>
      </nav>
    </aside>
  )
}
