import type { ToolCallEntry } from '../types/chat'

// 工具名 → 中文展示标签 + emoji 图标
const TOOL_LABEL: Record<string, { label: string; icon: string }> = {
  query_order: { label: '查询订单', icon: '📦' },
  track_logistics: { label: '查询物流', icon: '🚚' },
  check_inventory: { label: '查询库存', icon: '📋' },
  start_refund: { label: '发起退款', icon: '💰' },
  cancel_order: { label: '取消订单', icon: '❌' },
  search_knowledge_base: { label: '搜索知识库', icon: '📚' },
  transfer_to_human: { label: '转人工', icon: '🎧' },
}

interface ToolCallCardProps {
  toolCalls: ToolCallEntry[]
  /** 是否仍在流式生成中（影响进行中态展示） */
  isStreaming: boolean
}

/**
 * 工具调用链卡片：在 assistant 气泡上方展示 Agent 的"思考过程"。
 * 每条 tool_call 配对其 result，未配对的显示"进行中"加载态。
 */
export function ToolCallCard({ toolCalls, isStreaming }: ToolCallCardProps) {
  if (!toolCalls || toolCalls.length === 0) return null

  return (
    <div className="mb-1.5 flex flex-col gap-1">
      {toolCalls.map((entry, idx) => {
        const meta = TOOL_LABEL[entry.call.name] ?? {
          label: entry.call.name,
          icon: '🔧',
        }
        const pending = !entry.result
        const hasError =
          entry.result &&
          typeof entry.result === 'object' &&
          entry.result !== null &&
          'error' in entry.result
        const isTransfer = entry.call.name === 'transfer_to_human'

        // 状态色：进行中=蓝、成功=绿、出错=红、转人工=琥珀
        const statusColor = hasError
          ? 'border-rose-400/30 bg-rose-400/5 text-rose-200'
          : isTransfer
            ? 'border-amber-400/30 bg-amber-400/10 text-amber-100'
            : pending
              ? 'border-sky-400/30 bg-sky-400/5 text-sky-200'
              : 'border-emerald-400/30 bg-emerald-400/5 text-emerald-200'

        return (
          <div
            key={`${entry.call.id}-${idx}`}
            className={`flex items-center gap-2 rounded-lg border px-2.5 py-1.5 text-xs ${statusColor}`}
          >
            <span className="text-sm" aria-hidden="true">
              {meta.icon}
            </span>
            <span className="font-medium">{meta.label}</span>

            {/* 参数摘要：order_id / product_id / reason 等关键字段 */}
            {Object.keys(entry.call.arguments).length > 0 && (
              <span className="truncate text-current/70">
                {Object.entries(entry.call.arguments)
                  .map(([k, v]) => `${k}=${String(v)}`)
                  .join(' · ')}
              </span>
            )}

            {/* 状态标记 */}
            <span className="ml-auto flex items-center gap-1 text-[11px]">
              {pending && isStreaming ? (
                <>
                  <span
                    className="h-1.5 w-1.5 animate-pulse rounded-full bg-sky-400"
                    aria-hidden="true"
                  />
                  进行中
                </>
              ) : hasError ? (
                <>失败</>
              ) : isTransfer ? (
                <>已转接</>
              ) : (
                <>已完成</>
              )}
            </span>
          </div>
        )
      })}
    </div>
  )
}
