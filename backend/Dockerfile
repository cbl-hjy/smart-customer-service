# Backend Dockerfile — 多阶段构建
# 设计目标:
#   1. 依赖层缓存: requirements.txt 不变时, rebuild 命中缓存 < 5s
#   2. 镜像瘦身: CPU-only torch (省 ~1.5GB), slim 基础镜像
#   3. BGE 模型预下载: 避免运行时每次启动下载 ~100MB
#   4. 不含 secrets: DEEPSEEK_API_KEY 通过 env_file 注入, 不 baked 进镜像

# ── Stage 1: builder —— 装依赖(利用 layer cache)──
FROM python:3.11-slim AS builder
WORKDIR /build

# 系统依赖(torch CPU 版需要)
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

# CPU-only torch 索引(省 ~1.5GB GPU 依赖)
# 写到独立 pip 配置文件, 避免 requirements.txt 里写死 URL
RUN pip install --no-cache-dir --upgrade pip

COPY requirements.txt .
# torch 单独装 CPU 版(覆盖 requirements.txt 的 torch>=2.0.0)
RUN pip install --user --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu \
    && pip install --user --no-cache-dir -r requirements.txt \
    && pip uninstall -y torch \
    && pip install --user --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu

# ── Stage 2: runtime —— 精简镜像,不含构建工具──
FROM python:3.11-slim AS runtime
WORKDIR /app

# 运行时系统依赖(chroma 需要)
RUN apt-get update && apt-get install -y --no-install-recommends \
    libglib2.0-0 \
    libsm6 \
    libxext6 \
    libxrender-dev \
    libgl1 \
    curl \
    && rm -rf /var/lib/apt/lists/*

# 拷贝 pip --user 装好的依赖
COPY --from=builder /root/.local /root/.local
ENV PATH=/root/.local/bin:$PATH
ENV PYTHONUNBUFFERED=1
ENV PYTHONDONTWRITEBYTECODE=1

# 拷贝应用代码(只拷必要的)
COPY app/ ./app/
COPY scripts/ ./scripts/

# 数据目录(挂载 volume 覆盖)
RUN mkdir -p /app/data/raw /app/data/processed /app/data/chroma
COPY data/raw/.gitkeep /app/data/raw/.gitkeep

# BGE 模型预下载到镜像(避免运行时下载)
# 用 ModelScope 镜像下载, 构建时网络可用
ENV HF_ENDPOINT=https://hf-mirror.com
ENV MODELSCOPE_CACHE=/app/models
RUN python -c "from app.rag.embedding import get_embedding_model; get_embedding_model(); print('BGE embedding model downloaded')" \
    && python -c "from app.rag.rerank import get_reranker_model; get_reranker_model(); print('BGE reranker model downloaded')" \
    || echo "Model download failed, will retry at runtime"

EXPOSE 8000

HEALTHCHECK --interval=10s --timeout=5s --retries=3 --start-period=40s \
  CMD curl -fsS http://localhost:8000/health || exit 1

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
