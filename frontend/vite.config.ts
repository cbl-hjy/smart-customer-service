import { defineConfig } from 'vite'
import react from '@vitejs/plugin-react'

// 前端直接调用后端 127.0.0.1:8000（后端 CORS 已允许 5173 端口），
// 因此这里不配置 proxy，避免 SSE 经 proxy 缓冲导致打字机效果延迟。
export default defineConfig({
  plugins: [react()],
  server: {
    port: 5173,
    host: '127.0.0.1',
  },
})
