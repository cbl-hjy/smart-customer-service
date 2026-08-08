export function TypingIndicator() {
  return (
    <div
      className="flex items-center gap-1.5 rounded-2xl bg-panel px-4 py-3 ring-1 ring-hairline"
      role="status"
      aria-label="正在输入"
    >
      <span className="dot h-2 w-2 rounded-full bg-brand-bright/70" />
      <span className="dot h-2 w-2 rounded-full bg-brand-bright/70" />
      <span className="dot h-2 w-2 rounded-full bg-brand-bright/70" />
    </div>
  )
}
