// 会话管理 hook：会话列表 + 当前会话 + 新建/切换/关闭/注册
import { useCallback, useEffect, useState } from 'react'
import {
  closeSession as apiCloseSession,
  createSession as apiCreateSession,
  getSession,
  listSessions,
} from '../api/client'
import type { SessionResponse } from '../types/chat'

interface UseSessionsResult {
  sessions: SessionResponse[]
  currentSessionId: string | null
  isLoading: boolean
  error: string | null
  loadSessions: () => Promise<void>
  newChat: () => Promise<void>
  selectSession: (id: string | null) => void
  closeSession: (id: string) => Promise<void>
  /** 流式过程中后端新建了会话时，把会话登记进列表并设为当前 */
  registerSession: (id: string) => Promise<void>
}

export function useSessions(): UseSessionsResult {
  const [sessions, setSessions] = useState<SessionResponse[]>([])
  const [currentSessionId, setCurrentSessionId] = useState<string | null>(null)
  const [isLoading, setIsLoading] = useState(false)
  const [error, setError] = useState<string | null>(null)

  const loadSessions = useCallback(async () => {
    setIsLoading(true)
    setError(null)
    try {
      const data = await listSessions()
      setSessions(data)
      // 默认选中最近一条；已有选中则保持不变
      setCurrentSessionId((prev) => prev ?? data[0]?.session_id ?? null)
    } catch (e) {
      setError(e instanceof Error ? e.message : '加载会话失败')
    } finally {
      setIsLoading(false)
    }
  }, [])

  const newChat = useCallback(async () => {
    try {
      const session = await apiCreateSession('default')
      setSessions((prev) => [session, ...prev])
      setCurrentSessionId(session.session_id)
    } catch (e) {
      setError(e instanceof Error ? e.message : '创建会话失败')
    }
  }, [])

  const selectSession = useCallback((id: string | null) => {
    setCurrentSessionId(id)
  }, [])

  const closeSession = useCallback(async (id: string) => {
    try {
      await apiCloseSession(id)
      setSessions((prev) => prev.filter((s) => s.session_id !== id))
      setCurrentSessionId((prev) => (prev === id ? null : prev))
    } catch (e) {
      setError(e instanceof Error ? e.message : '关闭会话失败')
    }
  }, [])

  const registerSession = useCallback(async (id: string) => {
    try {
      const session = await getSession(id)
      setSessions((prev) =>
        prev.some((s) => s.session_id === id) ? prev : [session, ...prev],
      )
      setCurrentSessionId(id)
    } catch {
      // 兜底：拿不到详情也先记录 id，避免丢失会话
      setSessions((prev) =>
        prev.some((s) => s.session_id === id)
          ? prev
          : [
              {
                session_id: id,
                tenant_id: 'default',
                status: 'active',
                message_count: 0,
                created_at: new Date().toISOString(),
                updated_at: new Date().toISOString(),
              },
              ...prev,
            ],
      )
      setCurrentSessionId(id)
    }
  }, [])

  useEffect(() => {
    void loadSessions()
  }, [loadSessions])

  return {
    sessions,
    currentSessionId,
    isLoading,
    error,
    loadSessions,
    newChat,
    selectSession,
    closeSession,
    registerSession,
  }
}
