# Smart Customer Service — Makefile
# 用法: make build / make up / make down / make logs / make health

PYTHON ?= python
COMPOSE ?= docker compose

.PHONY: build up down logs health ps restart clean help

build: ## 构建镜像(命中依赖层缓存 < 5s)
	$(COMPOSE) build

up: ## 启动 backend + frontend(后台)
	$(COMPOSE) up -d

up-trace: ## 启动含 Phoenix trace
	$(COMPOSE) --profile trace up -d

down: ## 停止服务(数据保留)
	$(COMPOSE) down

down-v: ## 停止并删除数据(慎用)
	$(COMPOSE) down -v

logs: ## 查看日志(实时)
	$(COMPOSE) logs -f --tail=100

ps: ## 查看容器状态
	$(COMPOSE) ps

restart: ## 重启服务
	$(COMPOSE) restart

health: ## 健康检查
	$(PYTHON) -c "import urllib.request; r=urllib.request.urlopen('http://localhost:8000/health',timeout=5); print(r.status, r.read().decode())"

health-wait: ## 等待 backend 健康(最多 60s)
	@for i in 1 2 3 4 5 6 7 8 9 10 11 12; do \
		curl -fsS http://localhost:8000/health && echo " ready" && exit 0; \
		echo "  waiting... ($$i/12)"; sleep 5; \
	done; echo "backend not ready"; exit 1

clean: ## 清理 dangling 镜像
	docker image prune -f

help: ## 显示帮助
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) | sort | awk 'BEGIN {FS = ":.*?## "}; {printf "\033[36m%-15s\033[0m %s\n", $$1, $$2}'

.DEFAULT_GOAL := help