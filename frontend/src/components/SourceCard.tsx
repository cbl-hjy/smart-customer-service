import { useState } from 'react'
import type { SourceInfo } from '../types/chat'

interface SourceCardProps {
  sources: SourceInfo[]
  confidence?: number | null
}

// 归一化相关度 → 颜色档位（0-1，越大越绿）
// 重新设档基于 Phase 2 优化后真实数据：rerank 归一化分通常落在 0.4-0.95
function relevanceColor(rel: number): string {
  if (rel >= 0.8) return 'bg-emerald-400/15 text-emerald-300'
  if (rel >= 0.55) return 'bg-amber-400/15 text-amber-300'
  if (rel >= 0.3) return 'bg-orange-400/15 text-orange-300'
  return 'bg-slate-400/15 text-slate-300'
}

/**
 * 记忆点组件：RAG 来源引用卡片。
 * 展示 Agent 「智能来自哪里」——每条 assistant 消息下方展示检索到的
 * 知识库片段（文件名 + rerank 归一化分 + 内容预览）。top-1 加"最相关"标签。
 */
export function SourceCard({ sources, confidence }: SourceCardProps) {
  const [expanded, setExpanded] = useState(false)
  const visible = expanded ? sources : sources.slice(0, 1)

  // 选用最相关的分：rerank_score 优先（0-1 归一化），否则用 score
  const relevanceOf = (s: SourceInfo): number => {
    if (s.rerank_score != null) return s.rerank_score
    // 向量分兜底（baseline 路径），sigmoid 粗略映射到 0-1
    return 1 / (1 + Math.exp(-(s.score * 8 - 4)))
  }

  return (
    <div className="mt-2 w-full max-w-md rounded-xl border border-hairline bg-panel p-3">
      <div className="flex items-center justify-between">
        <button
          type="button"
          onClick={() => setExpanded((v) => !v)}
          aria-expanded={expanded}
          className="flex items-center gap-1.5 text-xs font-semibold text-ink-muted transition-colors hover:text-brand-bright"
        >
          <svg
            viewBox="0 0 24 24"
            fill="none"
            stroke="currentColor"
            strokeWidth="2"
            strokeLinecap="round"
            strokeLinejoin="round"
            className={`h-3.5 w-3.5 transition-transform ${
              expanded ? 'rotate-180' : ''
            }`}
            aria-hidden="true"
          >
            <path d="M6 9l6 6 6-6" />
          </svg>
          来源 · {sources.length} 条引用
        </button>
        {confidence !== null && confidence !== undefined && (
          <span
            className="text-xs text-ink-muted/70"
            title="综合 top-1 rerank 分（70%）+ top-1/top-2 差距（30%）"
          >
            置信度 {(confidence * 100).toFixed(0)}%
          </span>
        )}
      </div>

      <ul className="mt-2 space-y-2">
        {visible.map((s, i) => {
          const rel = relevanceOf(s)
          const isTop1 = i === 0
          return (
            <li
              key={`${s.source}-${i}`}
              className="rounded-lg bg-panel-strong p-2.5 ring-1 ring-hairline"
            >
              <div className="flex items-center justify-between gap-2">
                <span className="flex min-w-0 items-center gap-1.5 text-xs font-medium text-ink-muted">
                  <svg
                    viewBox="0 0 24 24"
                    fill="none"
                    stroke="currentColor"
                    strokeWidth="1.8"
                    strokeLinecap="round"
                    strokeLinejoin="round"
                    className="h-3.5 w-3.5 shrink-0 text-brand-bright/70"
                    aria-hidden="true"
                  >
                    <path d="M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8z" />
                    <path d="M14 2v6h6" />
                  </svg>
                  <span className="truncate">{s.source}</span>
                  {isTop1 && (
                    <span className="ml-1 shrink-0 rounded-md bg-emerald-400/20 px-1.5 py-0.5 text-[10px] font-semibold uppercase tracking-wider text-emerald-300">
                      最相关
                    </span>
                  )}
                </span>
                <span
                  className={`shrink-0 rounded-md px-1.5 py-0.5 text-[11px] font-semibold ${relevanceColor(rel)}`}
                  title={
                    s.rerank_score != null
                      ? `Rerank 归一化分（${(rel * 100).toFixed(1)}%）`
                      : `向量相似度（${(rel * 100).toFixed(1)}%）`
                  }
                >
                  {(rel * 100).toFixed(0)}
                </span>
              </div>
              <p className="mt-1 line-clamp-3 text-xs leading-relaxed text-ink-muted/80">
                {s.preview}
              </p>
            </li>
          )
        })}
      </ul>

      {sources.length > 1 && (
        <button
          type="button"
          onClick={() => setExpanded((v) => !v)}
          className="mt-2 text-xs font-medium text-brand-bright hover:underline"
        >
          {expanded ? '收起' : `展开全部 ${sources.length} 条`}
        </button>
      )}
    </div>
  )
}
