// 缓存管理面板 —— 缓存条目数 + 累计命中数 + 清空按钮

import { useCallback, useEffect, useState } from 'react'
import { clearCache, getCacheStats } from '../../api/admin'
import type { CacheStatsResponse } from '../../types/admin'

export function CachePanel() {
  const [stats, setStats] = useState<CacheStatsResponse | null>(null)
  const [isLoading, setIsLoading] = useState(false)
  const [isClearing, setIsClearing] = useState(false)
  const [error, setError] = useState<string | null>(null)
  const [justCleared, setJustCleared] = useState(false)

  const load = useCallback(async () => {
    setIsLoading(true)
    setError(null)
    try {
      const s = await getCacheStats()
      setStats(s)
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e))
    } finally {
      setIsLoading(false)
    }
  }, [])

  useEffect(() => {
    void load()
  }, [load])

  const handleClear = async () => {
    if (!confirm('确认清空语义缓存？清空后所有缓存答案将失效，需要重新生成。')) return
    setIsClearing(true)
    setError(null)
    try {
      await clearCache()
      setJustCleared(true)
      setTimeout(() => setJustCleared(false), 2000)
      await load()
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e))
    } finally {
      setIsClearing(false)
    }
  }

  return (
    <div className="space-y-4">
      {/* 统计卡片 */}
      <div className="grid grid-cols-2 gap-3">
        <div className="rounded-2xl border border-hairline bg-white/[0.02] px-4 py-4">
          <p className="text-xs text-ink-muted">缓存条目数</p>
          <p className="mt-1 font-display text-2xl font-semibold text-ink">
            {isLoading ? '—' : stats?.size ?? 0}
          </p>
          <p className="mt-1 text-xs text-ink-muted">已缓存的问答对数量</p>
        </div>
        <div className="rounded-2xl border border-emerald-500/30 bg-emerald-500/5 px-4 py-4">
          <p className="text-xs text-ink-muted">累计命中数</p>
          <p className="mt-1 font-display text-2xl font-semibold text-emerald-300">
            {isLoading ? '—' : stats?.total_hits ?? 0}
          </p>
          <p className="mt-1 text-xs text-ink-muted">省下的 LLM 调用次数</p>
        </div>
      </div>

      {/* 操作区 */}
      <div className="rounded-2xl border border-hairline bg-white/[0.02] p-4">
        <div className="flex items-center justify-between gap-3">
          <div>
            <h3 className="text-sm font-semibold text-ink">缓存管理</h3>
            <p className="mt-0.5 text-xs text-ink-muted">
              清空缓存后，所有重复问题将重新走 LLM 生成，用于验证脚本重置状态。
            </p>
          </div>
          <button
            type="button"
            onClick={() => void handleClear()}
            disabled={isClearing || isLoading}
            className="btn-ghost h-9 px-4 text-sm disabled:cursor-not-allowed disabled:opacity-50"
          >
            {isClearing ? (
              <>
                <span className="dot h-1.5 w-1.5 rounded-full bg-current" />
                <span className="dot h-1.5 w-1.5 rounded-full bg-current" />
                <span className="dot h-1.5 w-1.5 rounded-full bg-current" />
              </>
            ) : justCleared ? (
              <>
                <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.5" strokeLinecap="round" strokeLinejoin="round" className="h-4 w-4 text-emerald-400">
                  <path d="M20 6L9 17l-5-5" />
                </svg>
                已清空
              </>
            ) : (
              <>
                <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round" className="h-4 w-4">
                  <path d="M3 6h18M19 6v14a2 2 0 0 1-2 2H7a2 2 0 0 1-2-2V6m3 0V4a2 2 0 0 1 2-2h4a2 2 0 0 1 2 2v2" />
                </svg>
                清空缓存
              </>
            )}
          </button>
        </div>
        {error && (
          <p className="mt-3 text-sm text-rose-300">⚠️ {error}</p>
        )}
      </div>
    </div>
  )
}
