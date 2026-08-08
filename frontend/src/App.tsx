import { useEffect, useState } from 'react'
import { Header } from './components/Header'
import { NavTabs } from './components/NavTabs'
import { SessionList } from './components/SessionList'
import { ChatWindow } from './components/ChatWindow'
import { InputBox } from './components/InputBox'
import { TicketsView } from './components/tickets/TicketsView'
import { AgentWorkbench } from './components/tickets/AgentWorkbench'
import { AdminDashboard } from './components/admin/AdminDashboard'
import { useSessions } from './hooks/useSessions'
import { useChat } from './hooks/useChat'
import { healthCheck, sendFeedback } from './api/client'
import type { HealthResponse } from './types/chat'
import type { ViewKey } from './views'

export default function App() {
  const {
    sessions,
    currentSessionId,
    isLoading: sessionsLoading,
    newChat,
    selectSession,
    closeSession,
    registerSession,
  } = useSessions()

  // 多用户隔离演示：当前模拟用户（AC-4 红线，前端切换 user_id → 后端工具层按此过滤订单）
  const availableUsers = ['userA', 'userB', 'userC']
  const [currentUserId, setCurrentUserId] = useState<string>('userA')

  const { messages, isStreaming, error: chatError, sendMessage, pushEscalationCard, clearError, currentUserId: chatUserId } = useChat(
    currentSessionId,
    { onSessionCreated: registerSession, userId: currentUserId },
  )

  const [health, setHealth] = useState<HealthResponse | null>(null)
  const [sidebarOpen, setSidebarOpen] = useState(false)
  const [view, setView] = useState<ViewKey>('chat')

  // 启动健康检查，驱动 Header 在线状态 + 知识库数量
  useEffect(() => {
    healthCheck()
      .then(setHealth)
      .catch(() => setHealth(null))
  }, [])

  const handleSend = (text: string) => {
    if (chatError) clearError()
    sendMessage(text)
    setSidebarOpen(false)
  }

  // 主动转人工：复用已验证的「转人工」意图分类路径触达后端 escalation 意图，
  // 同时本地即时插入「人工交接」卡片（不依赖 LLM 分类，确保 UX 不卡）。
  const handleEscalate = () => {
    if (chatError) clearError()
    sendMessage('转人工')
    pushEscalationCard()
    setSidebarOpen(false)
  }

  const handleFeedback = async (
    messageId: number,
    rating: number,
    comment?: string,
  ) => {
    if (!currentSessionId) return
    await sendFeedback({
      message_id: messageId,
      session_id: currentSessionId,
      rating,
      comment,
    })
  }

  const handleSuggested = (q: string) => {
    sendMessage(q)
    setSidebarOpen(false)
  }

  // 切换视图：非聊天视图时关闭移动端侧栏
  const handleViewChange = (v: ViewKey) => {
    setView(v)
    setSidebarOpen(false)
  }

  return (
    <div className="relative flex h-full w-full overflow-hidden app-bg grain text-ink">
      {/* 桌面端：固定左侧会话栏（仅聊天视图显示） */}
      {view === 'chat' && (
        <div className="relative z-10 hidden w-[280px] shrink-0 border-r border-hairline glass-panel lg:block">
          <SessionList
            sessions={sessions}
            currentSessionId={currentSessionId}
            isLoading={sessionsLoading}
            onSelect={selectSession}
            onNewChat={newChat}
            onClose={closeSession}
          />
        </div>
      )}

      {/* 移动端：抽屉式会话栏（仅聊天视图） */}
      {view === 'chat' && sidebarOpen && (
        <div className="fixed inset-0 z-40 lg:hidden">
          <div
            className="absolute inset-0 bg-slate-900/40"
            aria-hidden="true"
            onClick={() => setSidebarOpen(false)}
          />
          <div className="absolute left-0 top-0 z-40 h-full w-[280px] border-r border-hairline glass-panel shadow-xl">
            <SessionList
              sessions={sessions}
              currentSessionId={currentSessionId}
              isLoading={sessionsLoading}
              onSelect={(id) => {
                selectSession(id)
                setSidebarOpen(false)
              }}
              onNewChat={() => {
                void newChat()
                setSidebarOpen(false)
              }}
              onClose={closeSession}
            />
          </div>
        </div>
      )}

      {/* 主区：Header → NavTabs → 内容 */}
      <div className="relative z-10 flex min-w-0 flex-1 flex-col">
        <Header
          agentName="智能客服小知"
          online={!!health?.model_loaded}
          kbCount={health?.knowledge_base_count ?? null}
          onToggleSidebar={() => setSidebarOpen((v) => !v)}
          currentUserId={chatUserId}
          availableUsers={availableUsers}
          onSwitchUser={(uid) => {
            setCurrentUserId(uid)
            newChat()
          }}
        />

        <NavTabs current={view} onChange={handleViewChange} />

        {chatError && view === 'chat' && (
          <div
            role="alert"
            className="flex items-center justify-between gap-2 bg-rose-50 px-4 py-2 text-sm text-rose-600"
          >
            <span>⚠️ {chatError}</span>
            <button
              type="button"
              onClick={clearError}
              className="rounded px-2 py-0.5 text-rose-500 hover:bg-rose-100"
            >
              关闭
            </button>
          </div>
        )}

        {/* 视图内容区 */}
        {view === 'chat' && (
          <>
            <ChatWindow
              messages={messages}
              isStreaming={isStreaming}
              sessionId={currentSessionId}
              onFeedback={handleFeedback}
              onLoadSuggested={handleSuggested}
            />
            <InputBox disabled={isStreaming} onSend={handleSend} onEscalate={handleEscalate} />
          </>
        )}

        {view === 'tickets' && <TicketsView userId={currentUserId} />}

        {view === 'agent' && (
          <AgentWorkbench
            userId={currentUserId}
            availableUsers={availableUsers}
            onSwitchUser={setCurrentUserId}
          />
        )}

        {view === 'admin' && <AdminDashboard />}
      </div>
    </div>
  )
}
