# Frontend Dockerfile — 多阶段构建: node build → nginx serve
# 设计目标:
#   1. build 阶段用 node:20-alpine, 产物是静态文件
#   2. runtime 阶段只装 nginx, 镜像 < 200MB
#   3. nginx 反代 /api 到 backend, proxy_buffering off 保证 SSE 流式

# ── Stage 1: build ──
FROM node:20-alpine AS build
WORKDIR /app

COPY package*.json ./
RUN npm ci

COPY . .
# 构建时注入 API base URL(空字符串表示同源, 走 nginx 反代)
ENV VITE_API_BASE_URL=""
RUN npm run build

# ── Stage 2: nginx serve ──
FROM nginx:alpine AS runtime

# 拷贝构建产物
COPY --from=build /app/dist /usr/share/nginx/html

# nginx 配置: SPA fallback + /api 反代 + SSE 流式
COPY nginx.conf /etc/nginx/conf.d/default.conf

EXPOSE 80

HEALTHCHECK --interval=10s --timeout=3s --retries=3 --start-period=5s \
  CMD wget --no-verbose --tries=1 --spider http://localhost/ || exit 1

CMD ["nginx", "-g", "daemon off;"]
