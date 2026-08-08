"""知识库导入脚本 — 离线建库流程。

使用方法（从项目根目录运行）：
    python scripts/ingest.py              # 导入 data/raw/ 下所有文件
    python scripts/ingest.py --clear      # 清空后重新导入

或从 backend 目录运行：
    python ../scripts/ingest.py

流程：
    读取文件 → 清洗 → 分块 → 向量化 → 存入 ChromaDB

这是 RAG 系统的"建库"步骤——先把知识灌进向量库，
之后用户查询时才能检索到相关内容。
"""
# ── HF 镜像设置必须在所有 app import 之前 ──
# ingest.py 会 import chunking（LlamaIndex）和 retrieval（chromadb），
# 这两个库内部会 import huggingface_hub，而 huggingface_hub 的 ENDPOINT
# 常量在 import 时就固定。所以必须在最前面设置环境变量 + patch 常量。
import os
os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
os.environ.setdefault("HF_HUB_DOWNLOAD_TIMEOUT", "60")

import sys
import argparse
import time

# 检测 backend 目录（scripts/ 在项目根，app/ 在 backend/）
_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
_PROJECT_ROOT = os.path.dirname(_SCRIPT_DIR)
_BACKEND_DIR = os.path.join(_PROJECT_ROOT, "backend")
sys.path.insert(0, _BACKEND_DIR)

from app.config import CHROMA_DB_PATH
from app.rag.chunking import clean_document, chunk_text
from app.rag.embedding import embed_texts, get_embedding_model
from app.rag.retrieval import add_documents, count, clear


# 支持的文件格式
SUPPORTED_EXTENSIONS = {".md", ".txt", ".rst"}

# 文件名 → 类目映射（按前缀匹配，用于元数据预过滤）
_CATEGORY_PREFIX_MAP = {
    "refund": "refund",
    "logistics": "logistics",
    "payment": "payment",
    "account": "account",
    "promotion": "promotion",
    "security": "security",
    "orders": "orders",
    "product": "product",
}


def _infer_category(filename: str) -> str:
    """从文件名推断类目，用于元数据预过滤。

    匹配规则：文件名前缀匹配 _CATEGORY_PREFIX_MAP。
    兜底：中文关键词启发式 → general。
    """
    base = filename.lower().replace(".md", "").replace(".txt", "").replace(".rst", "")
    for prefix, category in _CATEGORY_PREFIX_MAP.items():
        if base.startswith(prefix):
            return category
    # 兜底：中文关键词
    if any(kw in base for kw in ["退款", "售后", "退货", "换货"]):
        return "refund"
    if any(kw in base for kw in ["物流", "配送", "快递", "发货", "签收"]):
        return "logistics"
    if any(kw in base for kw in ["支付", "付款", "发票", "价格"]):
        return "payment"
    if any(kw in base for kw in ["账户", "密码", "安全", "验证"]):
        return "account"
    if any(kw in base for kw in ["促销", "优惠", "活动", "积分"]):
        return "promotion"
    return "general"


def read_files(data_dir: str) -> list:
    """读取目录下所有支持的文档文件。

    Returns:
        [{path, filename, content}, ...]
    """
    files = []
    if not os.path.exists(data_dir):
        print(f"[Warning] 目录不存在: {data_dir}")
        return files

    for filename in sorted(os.listdir(data_dir)):
        ext = os.path.splitext(filename)[1].lower()
        if ext not in SUPPORTED_EXTENSIONS:
            continue
        filepath = os.path.join(data_dir, filename)
        with open(filepath, "r", encoding="utf-8") as f:
            content = f.read()
        files.append({
            "path": filepath,
            "filename": filename,
            "content": content,
        })

    return files


def ingest(data_dir: str = None, do_clear: bool = False):
    """执行完整的导入流程。"""
    if data_dir is None:
        # 默认读取 backend/data/raw/
        data_dir = os.path.join(_BACKEND_DIR, "data", "raw")

    print("=" * 60)
    print("知识库导入工具")
    print("=" * 60)

    # 0. 清空（可选）
    if do_clear:
        print("\n[0/5] 清空已有知识库...")
        clear()
        print("      已清空")

    # 1. 读取文件
    print(f"\n[1/5] 读取文件: {data_dir}")
    files = read_files(data_dir)
    print(f"      找到 {len(files)} 个文件")
    if not files:
        print("      没有可导入的文件，请将 .md/.txt 文件放入 data/raw/")
        return

    # 2. 清洗 + 分块
    print("\n[2/5] 清洗 + 分块...")
    all_chunks = []
    all_metadatas = []
    all_ids = []
    for file_info in files:
        cleaned = clean_document(file_info["content"])
        chunks = chunk_text(cleaned)
        for i, chunk in enumerate(chunks):
            all_chunks.append(chunk)
            all_metadatas.append({
                "source": file_info["filename"],
                "chunk_index": i,
                "total_chunks": len(chunks),
                "category": _infer_category(file_info["filename"]),
            })
            all_ids.append(f"{file_info['filename']}_chunk_{i}")
        print(f"      {file_info['filename']}: {len(chunks)} 块")
    print(f"      总计: {len(all_chunks)} 块")

    if not all_chunks:
        print("      分块后无内容，请检查文件是否为空")
        return

    # 3. 向量化（这一步最慢，首次需下载模型）
    print("\n[3/5] 加载 embedding 模型 + 向量化...")
    t0 = time.time()
    # 先加载模型（会触发首次下载）
    get_embedding_model()
    # 批量向量化
    embeddings = embed_texts(all_chunks)
    t1 = time.time()
    print(f"      向量化完成: {len(embeddings)} 个向量, 耗时 {t1-t0:.1f}s")

    # 4. 存入 ChromaDB
    print("\n[4/5] 存入 ChromaDB...")
    # 分批存入（ChromaDB 每次 add 建议不超过 5000 条）
    batch_size = 500
    for i in range(0, len(all_chunks), batch_size):
        end = min(i + batch_size, len(all_chunks))
        add_documents(
            chunks=all_chunks[i:end],
            embeddings=embeddings[i:end],
            metadatas=all_metadatas[i:end],
            ids=all_ids[i:end],
        )
    print(f"      已存入 {len(all_chunks)} 条记录")

    # 5. 验证
    print("\n[5/5] 验证...")
    total = count()
    print(f"      ChromaDB 现有 {total} 条记录")
    print(f"      存储路径: {os.path.abspath(CHROMA_DB_PATH)}")

    print("\n" + "=" * 60)
    print("导入完成！现在可以启动 API 服务并测试 RAG 查询。")
    print("=" * 60)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="知识库导入工具")
    parser.add_argument(
        "--data-dir",
        default=None,
        help="文档目录路径（默认 data/raw/）",
    )
    parser.add_argument(
        "--clear",
        action="store_true",
        help="导入前清空已有知识库",
    )
    args = parser.parse_args()
    ingest(data_dir=args.data_dir, do_clear=args.clear)
