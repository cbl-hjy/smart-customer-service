interface HeaderProps {
  agentName: string
  online: boolean
  kbCount: number | null
  onToggleSidebar: () => void
  /** 当前模拟用户 ID（多用户隔离演示） */
  currentUserId: string
  /** 可选用户列表 */
  availableUsers: string[]
  /** 切换用户回调 */
  onSwitchUser: (userId: string) => void
}

export function Header({
  agentName,
  online,
  kbCount,
  onToggleSidebar,
  currentUserId,
  availableUsers,
  onSwitchUser,
}: HeaderProps) {
  return (
    <header className="relative z-10 flex items-center gap-3 border-b border-hairline glass-panel px-4 py-3">
      {/* 移动端：切换会话列表 */}
      <button
        type="button"
        onClick={onToggleSidebar}
        aria-label="切换会话列表"
        className="btn-ghost h-9 w-9 shrink-0 p-0 lg:hidden"
      >
        <svg
          viewBox="0 0 24 24"
          fill="none"
          stroke="currentColor"
          strokeWidth="2"
          strokeLinecap="round"
          className="h-5 w-5"
          aria-hidden="true"
        >
          <path d="M4 6h16M4 12h16M4 18h16" />
        </svg>
      </button>

      {/* Agent 头像 + 在线脉冲点 */}
      <div className="relative flex h-10 w-10 shrink-0 items-center justify-center rounded-full bg-brand-bright/15 text-brand-bright">
        <svg
          viewBox="0 0 24 24"
          fill="none"
          stroke="currentColor"
          strokeWidth="1.8"
          strokeLinecap="round"
          strokeLinejoin="round"
          className="h-5 w-5"
          aria-hidden="true"
        >
          <rect x="4" y="8" width="16" height="11" rx="2.5" />
          <path d="M12 4v4M8.5 13h.01M15.5 13h.01M9 16h6" />
          <path d="M2 13v3M22 13v3" />
        </svg>
        <span
          className={`pulse-dot absolute -bottom-0.5 -right-0.5 h-3 w-3 rounded-full ${
            online ? 'bg-emerald-500' : 'bg-slate-400'
          }`}
          aria-hidden="true"
        />
      </div>

      <div className="min-w-0 flex-1">
        <h1 className="truncate text-base font-semibold text-ink">{agentName}</h1>
        <p className="flex items-center gap-1.5 text-xs text-ink-muted">
          <span className={online ? 'text-emerald-400' : 'text-ink-muted'}>
            {online ? '在线' : '离线'}
          </span>
          {kbCount !== null && (
            <span className="text-ink-muted/50" aria-hidden="true">
              ·
            </span>
          )}
          {kbCount !== null && <span>知识库 {kbCount} 条</span>}
        </p>
      </div>

      {/* 多用户隔离演示：当前模拟用户切换器（AC-4 红线可视化） */}
      <div className="flex shrink-0 items-center gap-1.5">
        <span className="hidden text-xs text-ink-muted sm:inline">当前用户</span>
        <div className="flex items-center rounded-full border border-hairline bg-white/5 p-0.5">
          {availableUsers.map((uid) => (
            <button
              key={uid}
              type="button"
              onClick={() => onSwitchUser(uid)}
              className={`rounded-full px-2.5 py-1 text-xs font-medium transition-colors ${
                uid === currentUserId
                  ? 'bg-brand-bright text-[#04140f]'
                  : 'text-ink-muted hover:text-ink'
              }`}
              aria-pressed={uid === currentUserId}
            >
              {uid}
            </button>
          ))}
        </div>
      </div>
    </header>
  )
}
