"""重新导入知识库到实时向量库（data/chroma, collection "knowledge_base"）。

用途：用当前 chunking 配置（CHUNK_SIZE=512, CHUNK_OVERLAP=64）重新切分
data/raw/ 下的全部类目文件（refund.md / logistics.md / payment.md / account.md / faq.md），
为每个 chunk 写入正确的 category 元数据，从而激活检索时的「元数据预过滤」
（hybrid_search 的 where 参数 / Self-RAG 多跳补缺的 category 预过滤）。

关键设计：
  - 类目文件由 scripts/split_faq.py 生成：每个文件对应一个 category。
  - 类目判定「按文件名映射」（refund.md -> refund），不再看正文（正文含大量跨类目
    关键词会互相污染）；中文关键词仅作兜底（未来若新增中文名文件）。
  - chunk 的 category 元数据 = 其所属源文件的类目，供检索层按类目做 where 过滤。
  - 所有文件切分后汇总，clear() 删除旧 collection 一次，再统一 add_documents。

运行：从 backend/ 目录
  source venv/Scripts/activate && python scripts/ingest.py
"""
import os
import re
import sys
import glob

# 允许从 backend/ 任意位置运行：把 backend 根目录加入 import 路径
_BACKEND_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _BACKEND_ROOT not in sys.path:
    sys.path.insert(0, _BACKEND_ROOT)

from app.config import CHUNK_SIZE, CHUNK_OVERLAP  # noqa: E402
from app.rag.chunking import clean_document, process_document  # noqa: E402
from app.rag.embedding import embed_texts  # noqa: E402
from app.rag.retrieval import clear, add_documents, count  # noqa: E402
from app.rag.graph import (  # noqa: E402
    KnowledgeGraph, ExtractionCache, compute_chunk_hash,
    extract_entities_constraints, apply_extraction_to_graph, validate_extraction,
)

RAW_DIR = os.path.join(_BACKEND_ROOT, "data", "raw")

# ── 文件名 → 类目（类目文件拆分后的稳定映射，优先于关键词）──
_FILENAME_CATEGORY = {
    "refund.md": "refund",
    "logistics.md": "logistics",
    "payment.md": "payment",
    "account.md": "account",
    "promotion.md": "payment",
    "security.md": "account",
    "faq.md": "general",
    "brand_policy.md": "refund",  # 品牌专属售后条款，属售后类目
}

# 类目词表（仅作兜底：文件名不含英文类目词时，按中文关键词推断）。
# 与 self_rag 的意图→类目、split_faq 的分类规则保持一致。
_CATEGORY_SOURCE_RULES = [
    (r"退款|售后|退货|换货", "refund"),
    (r"物流|配送|快递|发货", "logistics"),
    (r"支付|付款|发票|价格", "payment"),
    (r"账户|密码|安全|验证", "account"),
]

# 不参与 ingest 的文件（原始完整备份）
_SKIP_FILES = {"_faq_full.md"}


def infer_category_from_source(source_name: str) -> str:
    """根据源文件名推断类目，作为该文件所有 chunk 的 category 元数据。

    为什么按文件名映射而非正文：
      - 类目文件由 split_faq.py 按类目拆分，文件名就是稳定、准确的类别信号；
      - 正文含大量跨类目关键词（退款/发票/发货/售后…），拿来分类会互相污染；
      - 若未来新增中文名文件（如「退款政策.md」），中文关键词兜底仍可正确归类。
    返回 refund / logistics / payment / account / general 之一。
    """
    base = os.path.basename(source_name or "")
    if base in _FILENAME_CATEGORY:
        return _FILENAME_CATEGORY[base]
    for pat, cat in _CATEGORY_SOURCE_RULES:
        if re.search(pat, base):
            return cat
    return "general"


def main():
    files = sorted(glob.glob(os.path.join(RAW_DIR, "*.md")))
    files = [f for f in files if os.path.basename(f) not in _SKIP_FILES]
    if not files:
        raise SystemExit(f"data/raw/ 下没有可导入的 .md 源文件（已排除 {_SKIP_FILES}）")

    all_chunks, all_embeddings, all_metadatas, all_ids = [], [], [], []
    per_file = {}

    for fp in files:
        source = os.path.basename(fp)
        with open(fp, "r", encoding="utf-8") as f:
            raw = f.read()
        # 2. 清洗 + 分块
        cleaned = clean_document(raw)
        chunks = process_document(cleaned)
        if not chunks:
            print(f"[Ingest] 跳过空文件 {source}")
            continue
        # 3. 批量向量化
        embeddings = embed_texts(chunks)
        # 4. category 元数据（按文件名映射类目）
        category = infer_category_from_source(source)
        metadatas = [
            {
                "source": source,
                "chunk_index": i,
                "total_chunks": len(chunks),
                "category": category,
            }
            for i in range(len(chunks))
        ]
        ids = [f"{source}_chunk_{i}" for i in range(len(chunks))]

        all_chunks += chunks
        all_embeddings += embeddings
        all_metadatas += metadatas
        all_ids += ids
        per_file[source] = (len(chunks), category)
        print(f"[Ingest] {source:<14} {len(chunks):>4} 块  ->  category={category}")

    if not all_chunks:
        raise SystemExit("没有任何 chunk 可写入，终止。")

    print(f"\n[Ingest] 共 {len(all_chunks)} 块（来自 {len(per_file)} 个文件），"
          f"chunk_size={CHUNK_SIZE}, overlap={CHUNK_OVERLAP}")
    print("[Ingest] 各类目块数:", {c: sum(1 for m in all_metadatas if m["category"] == c)
                                    for c in ["refund", "logistics", "payment", "account", "general"]})

    # 5. 清空旧 collection 再重建（避免过时块残留）
    clear()
    print("[Ingest] 已清空旧 collection")

    # 6. 一次性写入（id 带源文件前缀，跨文件唯一）
    add_documents(chunks=all_chunks, embeddings=all_embeddings,
                  metadatas=all_metadatas, ids=all_ids)
    print("[Ingest] 写入完成")

    # 6.5 GraphRAG 实体抽取（fail-open：抽取失败不阻塞 ingest）
    # GRAPH_DIR 支持环境变量覆盖（沙箱环境写 data/graph 被拒，用 GRAPH_DIR 指向可写目录）
    graph_dir = os.getenv("GRAPH_DIR", os.path.join(_BACKEND_ROOT, "data", "graph"))
    os.makedirs(graph_dir, exist_ok=True)
    graph_path = os.path.join(graph_dir, "knowledge_graph.json")
    cache_path = os.path.join(graph_dir, "extraction_cache.json")

    kg = KnowledgeGraph()
    cache = ExtractionCache(cache_path)
    llm_calls = 0
    cache_hits = 0
    validation_issues = 0

    for i, (chunk_text, chunk_id) in enumerate(zip(all_chunks, all_ids)):
        chunk_hash = compute_chunk_hash(chunk_text)
        cached = cache.get(chunk_hash)
        if cached is not None:
            apply_extraction_to_graph(kg, cached, chunk_id=chunk_id)
            cache_hits += 1
        else:
            extraction = extract_entities_constraints(chunk_text, chunk_id=chunk_id)
            cache.set(chunk_hash, extraction)
            apply_extraction_to_graph(kg, extraction, chunk_id=chunk_id)
            llm_calls += 1
            # 校验抽取质量（仅日志告警，不阻塞）
            report = validate_extraction(extraction)
            if report["entity_consistency"]["rate"] < 0.9:
                print(f"  [WARN] chunk {chunk_id} 实体一致性偏低: {report['entity_consistency']['rate']:.0%}")
                validation_issues += 1

    kg.save(graph_path)
    print(f"[Ingest] GraphRAG 实体抽取完成: {kg.node_count} 实体, {kg.edge_count} 关系")
    print(f"         LLM 调用={llm_calls}, 缓存命中={cache_hits}, 校验告警={validation_issues}")
    print(f"         图已保存到 {graph_path}")

    # 7. 校验
    total = count()
    print(f"\n[Ingest] 最终 count() = {total}")
    if total != len(all_chunks):
        print(f"[WARN] count({total}) 与 chunks({len(all_chunks)}) 不一致！")

    print("\n[Ingest] 各块首行预览：")
    for i, c in enumerate(all_chunks):
        print(f"  {all_ids[i]:<24} [{all_metadatas[i]['category']:<8}] "
              f"len={len(c):<5} | 首行: {c.strip().splitlines()[0][:28]}")


if __name__ == "__main__":
    main()
