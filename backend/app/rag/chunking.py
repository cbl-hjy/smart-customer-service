"""文档清洗 + 分块 — RAG 管道第一步。

Phase 2 改进：markdown 主题感知分块（解决 semantic magnet 问题）。

为何改进？
  - 旧策略：纯 SentenceSplitter 按 512 token 切分，会跨 ### 标题合并多个无关主题
  - 实测问题：payment.md 是巨型多主题文件（含发票/支付/价保/预售/以旧换新/
    账号注销/营销黑名单/分期/亲属卡/免密等 30+ 主题），按 token 切分后
    chunk_4 同时含「账号注销+营销黑名单+分期信用」3 个无关主题，对任何沾边
    query 都召回，成为语义磁石，污染检索结果。
  - 新策略：先按 ### 三级标题切分（每个 ### 是单一主题），段落超 chunk_size
    时再用 SentenceSplitter 细切。这样 chunk 语义边界与文档结构对齐，
    embedding 更聚焦，semantic magnet 根治。

为什么保留 SentenceSplitter？
  - 段落超长（如某些无 ### 结构的长 FAQ）仍需要按 token 细切
  - 无 ### 标题的文档自动回退 SentenceSplitter，向后兼容
  - SentenceSplitter 已处理 token 计数 + 句子边界 + 重叠 + 边界对齐

为什么 chunk_size=512、overlap=64？
  - 512 tokens 约 350-400 个中文字，足够覆盖一个完整的 FAQ 问答段
  - 64 overlap（约12.5%）保证跨块语义不断裂，又不会产生太多冗余
  - BGE 模型 max_seq_length=512，分块太大 embedding 会被截断
"""
import re
from typing import List

from llama_index.core.node_parser import SentenceSplitter

from app.config import CHUNK_SIZE, CHUNK_OVERLAP


# ───────────────────── SentenceSplitter 单例（避免每次重建）─────────────────────
_splitter_instance: SentenceSplitter | None = None


def _get_splitter(
    chunk_size: int = CHUNK_SIZE,
    chunk_overlap: int = CHUNK_OVERLAP,
) -> SentenceSplitter:
    """SentenceSplitter 单例（参数固定时复用，避免重复初始化）。"""
    global _splitter_instance
    if _splitter_instance is None:
        _splitter_instance = SentenceSplitter(
            chunk_size=chunk_size, chunk_overlap=chunk_overlap
        )
    return _splitter_instance


def clean_document(text: str) -> str:
    """清洗文档：去 HTML 标签、规范化空白、去多余空行。

    MVP 阶段只用正则，能覆盖 90% 的常见脏数据。
    """
    # 1. 去 HTML 标签
    text = re.sub(r"<[^>]+>", "", text)
    # 2. 去markdown图片语法 ![alt](url)
    text = re.sub(r"!\[.*?\]\(.*?\)", "", text)
    # 3. 规范化空白：多个连续空格变一个
    text = re.sub(r"[ \t]+", " ", text)
    # 4. 去行首行尾空格
    text = "\n".join(line.strip() for line in text.splitlines())
    # 5. 多个连续空行变一个空行
    text = re.sub(r"\n{3,}", "\n\n", text)
    # 6. 去首尾空白
    return text.strip()


def chunk_by_markdown_sections(
    text: str,
    chunk_size: int = CHUNK_SIZE,
    chunk_overlap: int = CHUNK_OVERLAP,
) -> List[str]:
    """按 markdown 三级标题切分，每段单一主题（semantic magnet 根治）。

    策略：
      1. 检测文本是否含 ### 三级标题；无则回退 SentenceSplitter（兼容旧文档）
      2. 按 ### 切分（保留分隔符），每个 ### 段落是独立主题
      3. ### 之前的内容（文件标题/## 章节标题）作为 preamble 附加到首个 ###
         段，提供上下文；后续段不重复附加（避免冗余）
      4. 段落超 chunk_size*2 字符（粗略估算，中文 1 字≈1.5 token）时用
         SentenceSplitter 细切；否则整段作为一个 chunk

    Args:
        text: 清洗后的文本
        chunk_size: 单段最大 token 数（超过则细切）
        chunk_overlap: 细切时块间重叠 token 数

    Returns:
        文本块列表（每块单一主题，或回退到 SentenceSplitter 切分）
    """
    if not text.strip():
        return []

    # 1. 无 ### 标题 → 回退 SentenceSplitter
    if not re.search(r"^###\s+", text, re.MULTILINE):
        return _get_splitter(chunk_size, chunk_overlap).split_text(text)

    # 2. 按 ### 切分（保留分隔符）
    parts = re.split(r"(?=^###\s+)", text, flags=re.MULTILINE)

    chunks: List[str] = []
    preamble: str = ""  ### 之前的内容（文件/章节标题），附加到首个 ### 段
    for part in parts:
        part = part.strip()
        if not part:
            continue

        # ### 之前的内容（文件标题 + ## 章节标题），缓存为 preamble
        if not part.startswith("###"):
            preamble = part
            continue

        # 首个 ### 段：附加 preamble 提供上下文（文件/章节标题）
        if not chunks and preamble:
            part = preamble + "\n\n" + part
            preamble = ""  # 只附加一次，避免后续段重复

        # 段落超长 → 用 SentenceSplitter 细切（粗略估算：中文 1 字≈1.5 token，
        # chunk_size 是 token 数，所以字符数超 chunk_size*2 时细切）
        if len(part) > chunk_size * 2:
            sub = _get_splitter(chunk_size, chunk_overlap).split_text(part)
            chunks.extend(sub)
        else:
            chunks.append(part)

    # 兜底：所有 part 都不含 ### 内容（理论不会，但防御性处理）
    if not chunks:
        return _get_splitter(chunk_size, chunk_overlap).split_text(text)

    return chunks


def chunk_text(
    text: str,
    chunk_size: int = CHUNK_SIZE,
    chunk_overlap: int = CHUNK_OVERLAP,
) -> List[str]:
    """将清洗后的文本分块（Phase 2: markdown 主题感知分块）。

    优先按 markdown ### 三级标题切分（每段单一主题，根治 semantic magnet）；
    无 ### 标题时回退 SentenceSplitter 按 token 切分（兼容旧文档）。

    Args:
        text: 清洗后的文本
        chunk_size: 每块最大 token 数（默认 512）
        chunk_overlap: 块间重叠 token 数（默认 64）

    Returns:
        文本块列表
    """
    return chunk_by_markdown_sections(text, chunk_size, chunk_overlap)


def process_document(text: str) -> List[str]:
    """完整处理：清洗 → 分块。一键调用。"""
    cleaned = clean_document(text)
    return chunk_text(cleaned)
