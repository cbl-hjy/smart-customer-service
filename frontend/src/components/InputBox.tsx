import { useRef, useState } from 'react'

interface InputBoxProps {
  disabled: boolean
  onSend: (text: string) => void
  onEscalate: () => void
}

export function InputBox({ disabled, onSend, onEscalate }: InputBoxProps) {
  const [value, setValue] = useState('')
  const ref = useRef<HTMLTextAreaElement>(null)

  const submit = () => {
    const text = value.trim()
    if (!text || disabled) return
    onSend(text)
    setValue('')
    ref.current?.focus()
  }

  return (
    <form
      className="relative z-10 border-t border-hairline glass-panel px-4 py-3"
      onSubmit={(e) => {
        e.preventDefault()
        submit()
      }}
    >
      <div className="mx-auto flex max-w-3xl items-end gap-2">
        {/* 常驻「转人工」入口：琥珀色呼应已转人工徽章，复用后端已验证的 escalation 意图路径 */}
        <button
          type="button"
          onClick={onEscalate}
          disabled={disabled}
          aria-label="转接人工客服"
          title="转接人工客服"
          className="btn-base h-[44px] shrink-0 gap-1.5 rounded-xl border border-amber-400/30 bg-amber-400/15 px-3 text-sm font-medium text-amber-300 transition-colors hover:bg-amber-400/25 hover:text-amber-200 disabled:cursor-not-allowed disabled:opacity-40"
        >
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
          转人工
        </button>

        <label htmlFor="chat-input" className="sr-only">
          输入消息
        </label>
        <textarea
          id="chat-input"
          ref={ref}
          rows={1}
          value={value}
          disabled={disabled}
          onChange={(e) => setValue(e.target.value)}
          onKeyDown={(e) => {
            if (e.key === 'Enter' && !e.shiftKey) {
              e.preventDefault()
              submit()
            }
          }}
          placeholder={disabled ? '回复生成中…' : '输入您的问题，Enter 发送，Shift+Enter 换行'}
          className="max-h-40 min-h-[44px] flex-1 resize-none rounded-xl border border-hairline bg-panel px-4 py-2.5 text-[15px] text-ink placeholder:text-ink-muted/60 focus:border-brand-bright focus:outline-none focus:ring-2 focus:ring-brand-bright/30 disabled:opacity-50"
        />
        <button
          type="submit"
          disabled={disabled || !value.trim()}
          aria-label="发送消息"
          className="btn-primary h-[44px] px-5 disabled:cursor-not-allowed disabled:opacity-40"
        >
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
            <path d="M22 2 11 13M22 2l-7 20-4-9-9-4 20-7z" />
          </svg>
          发送
        </button>
      </div>
    </form>
  )
}
