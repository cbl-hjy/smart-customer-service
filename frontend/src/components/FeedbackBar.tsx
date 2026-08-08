import { useState } from 'react'

interface FeedbackBarProps {
  messageId: number
  onFeedback: (messageId: number, rating: number, comment?: string) => Promise<void>
}

const STARS = [1, 2, 3, 4, 5]

export function FeedbackBar({ messageId, onFeedback }: FeedbackBarProps) {
  const [rating, setRating] = useState(0)
  const [hover, setHover] = useState(0)
  const [comment, setComment] = useState('')
  const [submitted, setSubmitted] = useState(false)
  const [error, setError] = useState<string | null>(null)

  if (submitted) {
    return (
      <div className="mt-1.5 flex items-center gap-1 text-xs font-medium text-emerald-600">
        <svg
          viewBox="0 0 24 24"
          fill="none"
          stroke="currentColor"
          strokeWidth="2.4"
          strokeLinecap="round"
          strokeLinejoin="round"
          className="h-3.5 w-3.5"
          aria-hidden="true"
        >
          <path d="M20 6 9 17l-5-5" />
        </svg>
        已收到您的反馈，谢谢！
      </div>
    )
  }

  const handleSubmit = async () => {
    if (rating === 0) return
    setError(null)
    try {
      await onFeedback(messageId, rating, comment.trim() || undefined)
      setSubmitted(true)
    } catch (e) {
      setError(e instanceof Error ? e.message : '提交失败')
    }
  }

  return (
    <div className="mt-1.5 flex flex-wrap items-center gap-2">
      <span className="text-xs text-slate-400">这条回答有帮助吗？</span>
      <div className="flex items-center" role="radiogroup" aria-label="评分">
        {STARS.map((n) => (
          <button
            key={n}
            type="button"
            role="radio"
            aria-checked={rating === n}
            aria-label={`${n} 星`}
            onMouseEnter={() => setHover(n)}
            onMouseLeave={() => setHover(0)}
            onClick={() => setRating(n)}
            className={`px-0.5 text-lg transition-transform hover:scale-110 ${
              n <= (hover || rating) ? 'text-amber-400' : 'text-slate-300'
            }`}
          >
            ★
          </button>
        ))}
      </div>

      {rating > 0 && (
        <div className="flex w-full items-center gap-2">
          <input
            type="text"
            value={comment}
            onChange={(e) => setComment(e.target.value)}
            placeholder="补充意见（可选）"
            className="flex-1 rounded-lg border border-slate-200 px-2 py-1 text-xs focus:border-brand focus:outline-none focus:ring-1 focus:ring-brand/30"
          />
          <button
            type="button"
            onClick={handleSubmit}
            className="btn-ghost h-7 px-3 text-xs"
          >
            提交
          </button>
        </div>
      )}

      {error && <span className="text-xs text-rose-500">{error}</span>}
    </div>
  )
}
