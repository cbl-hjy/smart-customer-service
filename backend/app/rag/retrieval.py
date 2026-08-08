"""ChromaDB 向量检索 — RAG 管道的"记忆"。

ChromaDB 是什么？
  - 轻量级向量数据库，纯 Python 实现
  - 数据存在本地磁盘（不需要起独立服务）
  - 支持：向量存储 + 元数据过滤 + 相似度检索

MVP 阶段：
  - 纯向量检索 top-5（余弦相似度）
  - 无 BM25、无 RRF 融合、无 reranking
  - Phase 2 加混合检索 + 重排

为什么不直接用 LlamaIndex 的 VectorStoreIndex？
  - MVP 追求透明：ChromaDB 的 API 非常直白
  - add() 存、query() 查，所见即所得
  - Phase 2 引入 LlamaIndex 做编排时再封装
"""
import os
from typing import List, Dict, Any, Optional

import chromadb
from chromadb.config import Settings

from app.config import CHROMA_DB_PATH

# ChromaDB collection 名
COLLECTION_NAME = "knowledge_base"

# 单例 client
_client: Optional[chromadb.PersistentClient] = None


def get_client() -> chromadb.PersistentClient:
    """获取 ChromaDB 客户端单例。

    PersistentClient：数据持久化到磁盘，重启不丢失。
    （vs HttpClient：需要起独立 ChromaDB 服务，MVP 不需要）
    """
    global _client
    if _client is not None:
        return _client

    os.makedirs(CHROMA_DB_PATH, exist_ok=True)
    _client = chromadb.PersistentClient(path=CHROMA_DB_PATH)
    return _client


def get_collection():
    """获取知识库 collection（不存在则创建）。"""
    client = get_client()
    # get_or_create：已存在则获取，不存在则创建
    # cosine：余弦相似度（归一化向量的标准度量）
    collection = client.get_or_create_collection(
        name=COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"},
    )
    return collection


def add_documents(
    chunks: List[str],
    embeddings: List[List[float]],
    metadatas: List[Dict[str, Any]],
    ids: List[str],
):
    """将文本块+向量存入 ChromaDB。

    Args:
        chunks: 文本块列表
        embeddings: 对应的向量列表
        metadatas: 每个块的元数据（如 source, chunk_index 等）
        ids: 唯一 ID 列表
    """
    collection = get_collection()
    collection.add(
        documents=chunks,
        embeddings=embeddings,
        metadatas=metadatas,
        ids=ids,
    )


def search(
    query_embedding: List[float],
    top_k: int = 5,
    where: Optional[Dict] = None,
) -> List[Dict[str, Any]]:
    """向量检索：找出最相似的 top_k 个文本块。

    Args:
        query_embedding: 查询向量
        top_k: 返回结果数（默认5）
        where: 元数据过滤条件（Phase 4 多租户用）

    Returns:
        结果列表，每项包含：document, score, metadata, id
    """
    collection = get_collection()
    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=top_k,
        where=where,
    )

    # 整理结果格式
    documents = results["documents"][0]
    distances = results["distances"][0]
    metadatas = results["metadatas"][0]
    ids = results["ids"][0]

    return [
        {
            "id": ids[i],
            "content": documents[i],
            "score": 1 - distances[i],  # cosine distance → similarity
            "metadata": metadatas[i],
        }
        for i in range(len(documents))
    ]


def count() -> int:
    """返回知识库中的文档块数量。"""
    collection = get_collection()
    return collection.count()


def clear():
    """清空知识库（重新导入前调用）。"""
    client = get_client()
    try:
        client.delete_collection(COLLECTION_NAME)
    except Exception:
        pass  # collection 不存在就算了
