# RAG 智能客服 Agent

面向电商售后场景的全栈 RAG 智能客服系统。基于 DeepSeek Function Calling 的 ReAct Agent，配合多路检索增强生成（RAG），处理包邮、退款、物流等高频率口语化问题，支持多轮对话、工具调用（查单/退款/转人工）、安全防护与成本控制。

## 功能特性

- **多路召回 RAG**：向量检索（BGE 中文 embedding）+ BM25 词法检索 + 图检索 + HyDE 假设文档检索，加权融合精排
- **Agent 工具调用**：DeepSeek Function Calling 驱动的 ReAct 循环，6 个工具插件化注册（知识检索 / 订单查询 / 发起退款 / 取消订单 / 转人工 / 工单查询）
- **多轮对话**：对话历史改写查询，支持追问与上下文衔接
- **安全防护**：Prompt 注入检测（规则 + LLM 两层）、PII 脱敏、输入校验
- **成本路由**：按问题复杂度自动调度大小模型，短查询走小模型降本
- **语义缓存**：向量相似度命中复用，降低延迟与 token 消耗
- **情绪识别**：检测用户情绪，自动升级转人工
- **评测体系**：golden set + RAGAS 离线评测（faithfulness / context_recall 等指标 + 硬闸门）
- **可观测性**：Prometheus 指标 + Arize Phoenix 链路追踪（可选）
- **全 Docker 部署**：backend + frontend 双容器编排，一键启动

## 技术栈

| 层 | 技术 |
|---|---|
| 后端 | FastAPI · StreamingResponse(SSE) · SQLModel · aiosqlite |
| 检索 | ChromaDB（向量）· jieba + rank_bm25（词法）· networkx（图）· cross-encoder 精排 |
| 模型 | DeepSeek（chat / reasoner）· BAAI/bge-small-zh-v1.5（embedding）· bge-reranker-v2-m3（reranker） |
| 前端 | React 18 · TypeScript · Tailwind CSS · Vite |
| 部署 | Docker Compose · Nginx · Prometheus · Grafana |

## 目录结构

```
smart-customer-service/
├── backend/
│   ├── app/
│   │   ├── agent/          # Agent 编排器 + 工具注册
│   │   ├── api/            # FastAPI 路由（chat / sessions / feedback / tickets / cost）
│   │   ├── business/       # 电商业务模型（订单 / 退款 / 优惠券 / 会员）
│   │   ├── cost/           # 成本路由 + 计费模型
│   │   ├── middleware/     # 鉴权 + Prometheus 指标中间件
│   │   ├── models/         # SQLModel 数据库模型
│   │   ├── observability/  # 指标 + 链路追踪 + 告警
│   │   ├── rag/            # RAG 全链路（分块 / 向量 / BM25 / 图 / 缓存 / 精排 / 生成）
│   │   ├── safety/         # 输入防护 + 输出脱敏 + 情绪识别
│   │   ├── config.py       # 环境变量配置
│   │   └── main.py         # FastAPI 入口
│   ├── data/raw/           # 知识库源文件（自备业务 Markdown，见下文）
│   ├── scripts/            # 知识库导入等工具
│   ├── requirements.txt
│   └── Dockerfile
├── frontend/
│   ├── src/                # 聊天窗口 / 会话列表 / 工单 / 管理面板
│   ├── Dockerfile
│   └── nginx.conf
├── grafana/                # 可选监控面板
├── docker-compose.yml      # backend + frontend（可选 Phoenix）编排
├── scripts/push_to_github.sh  # 一键提交源码至 GitHub（见下文）
└── .env.example            # 环境变量模板
```

## 快速开始

### 方式一：Docker Compose（推荐）

```bash
cp .env.example .env.prod     # 填入 DEEPSEEK_API_KEY 后保存
make up                       # 等价于 docker compose up -d
```

- 后端：http://localhost:8000 （接口文档 /docs）
- 前端：http://localhost
- 可选链路追踪：`make up-trace`（Phoenix 面板 http://localhost:6006）

### 方式二：本地开发

```bash
# 后端
cd backend
python -m venv venv && source venv/Scripts/activate   # Windows
pip install -r requirements.txt
cp ../.env.example .env                               # 填入 DEEPSEEK_API_KEY
python -m scripts.ingest                              # 初始化知识库（见下）
uvicorn app.main:app --reload --port 8000

# 前端（另开终端）
cd frontend
npm install
npm run dev                                           # http://localhost:5173
```

## 环境变量

复制 `.env.example` 为 `.env`（本地）或 `.env.prod`（Docker），核心变量：

| 变量 | 必填 | 说明 |
|---|---|---|
| `DEEPSEEK_API_KEY` | ✅ | DeepSeek API 密钥 |
| `DEEPSEEK_MODEL` | | 主模型（默认 `deepseek-chat`） |
| `DEEPSEEK_LARGE_MODEL` / `DEEPSEEK_SMALL_MODEL` | | 成本路由的大小模型（默认 reasoner / chat） |
| `CHROMA_DB_PATH` / `SQLITE_DB_PATH` | | 向量库 / 对话库路径 |
| `API_KEY` | | 可选，设置后保护管理端点（请求头 `X-API-Key`） |
| `PORT` / `CORS_ORIGINS` | | 服务端口与跨域白名单 |

## 知识库导入

> 业务知识文档（`backend/data/raw/*.md`）属于私有资料，**不随仓库上传**。

将你的业务知识写成 Markdown 放入 `backend/data/raw/`，然后执行：

```bash
cd backend
python -m scripts.ingest          # 分块 + 向量化 + 写入 ChromaDB
python -m scripts.ingest --clear  # 清空重建
```

也可用 `scripts/generate_synthetic_qa.py` 基于已有知识合成扩充问答对。

## 测试

```bash
cd backend
python -m pytest test_*.py -q     # 运行全部回归测试（agent / rag / 安全 / 业务）
```

## 安全与隐私

- `.env*`、密钥、证书文件一律不提交，镜像构建不 bake secrets（通过 `env_file` 注入）
- 对话记录、数据库、向量库、评估数据、日志均为本地运行产物，不入库
- 提交前运行 `./scripts/push_to_github.sh --dry-run` 可预览待提交清单并做安全自检

## 一键提交至 GitHub

仓库内置提交脚本，只提交源码与部署配置，自动过滤日志、数据、`.env`、内部文档：

```bash
./scripts/push_to_github.sh --dry-run https://github.com/<用户名>/<仓库名>.git  # 先预览
./scripts/push_to_github.sh https://github.com/<用户名>/<仓库名>.git            # 提交并推送
```

## License

[MIT](LICENSE)
