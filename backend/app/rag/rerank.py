"""Cross-encoder 重排序（Phase 2-3 + Phase 3 B1+）— BAAI/bge-reranker-v2-m3 离线重排。

为何要 rerank？
  - Phase 2-2 的「BM25+向量+RRF」是「召回层」：靠两套召回融合把 gold 拉进候选集，
    但融合分（RRF）只反映「两套检索都靠前」，并不真正建模 query 与 passage 的相关性，
    所以最终排名（尤其 @1）未必最优——这正是 2-2 暴露的 @1 回退问题。
  - Cross-encoder（bge-reranker-v2-m3）是「精排层」：把 (query, passage) 句对拼在一起过 BERT，
    直接输出一个「相关度 logit」，对语义匹配的判断远强于双塔召回。
  - 标准做法：召回层给 10~20 个候选 → cross-encoder 逐对打分 → 按分数重排取 top_k。

模型加载范式（Phase 3 B1+：默认 v2-m3，回退 base）：
  - 默认查 BAAI/bge-reranker-v2-m3（精度更高，多语言+长文本）
  - v2-m3 不可用时回退 BAAI/bge-reranker-base（fail-open，保证 rerank 不崩溃）
  - 查找顺序：backend/models/<short_name>/ → modelscope 缓存 → ModelScope 下载
  - 命中则 local_files_only=True 离线加载，不再发任何网络请求（国内避免超时卡死）

bge-reranker 输入约定（v2-m3 与 base 一致）：
  - 句对 = [query, passage]，不需要给 query 加任何前缀（前缀是 embedding 模型用的）。
  - 输出 logits 形状 (batch, 1)，单值，越大越相关；取 logits.view(-1,) 即每条句对的相关分。

Phase 3 B1+ AC-3: GPU 推理（v2-m3 CPU ~300ms 超 200ms 阈值，GPU ~15ms 达标）。
"""
import os as _os

# 与 embedding.py 一致：HF 镜像在 transformers import 之前设置，避免去 hf-mirror 补文件超时。
_os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")

import torch  # noqa: E402
from transformers import (  # noqa: E402
    AutoModelForSequenceClassification,
    AutoTokenizer,
)


# ───────────────────── 本地路径解析（离线优先）─────────────────────
def _resolve_reranker_path(model_name: str = "BAAI/bge-reranker-v2-m3") -> str:
    """确保 reranker 模型文件完整可用，返回本地目录路径（离线优先）。

    查找顺序（以 model_name 为准，默认 v2-m3）：
      1. backend/models/<model_short_name>/ 文件完整 → 直接离线加载
      2. backend/models/modelscope/models/<model_name 替换 / 为 -->/snapshots/<ver>/ 完整 → 离线加载
      3. 都不在 → 用 ModelScope 下载到 backend/models/modelscope

    关键文件：config.json + 权重(pytorch_model.bin|model.safetensors) + 分词器
    （BERT 分词器需要 vocab.txt 与 tokenizer_config.json）。
    """
    # 模型目录：backend/models/<model_name 最后一段>/
    project_root = _os.path.dirname(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
    model_short_name = model_name.split("/")[-1]
    local_model_dir = _os.path.join(project_root, "models", model_short_name)

    # 必需文件完整性检查（分词器文件与具体 tokenizer 实现相关，做「或」判断）：
    #   - config.json：模型配置（必需）
    #   - 权重：pytorch_model.bin 或 model.safetensors 二选一
    #   - 分词器：BERT(BertTokenizer) 用 vocab.txt + tokenizer_config.json；
    #             BGE 的 BPE/SentencePiece 用 tokenizer.json / tokenizer_config.json /
    #             special_tokens_map.json / sentencepiece.bpe.model。
    #             只要存在 tokenizer.json 或 (vocab.txt 且 tokenizer_config.json) 即可离线加载。
    def _complete(d: str) -> bool:
        if not _os.path.exists(_os.path.join(d, "config.json")):
            return False
        has_weight = _os.path.exists(_os.path.join(d, "pytorch_model.bin")) or _os.path.exists(
            _os.path.join(d, "model.safetensors")
        )
        if not has_weight:
            return False
        has_tok = _os.path.exists(_os.path.join(d, "tokenizer.json")) or (
            _os.path.exists(_os.path.join(d, "vocab.txt"))
            and _os.path.exists(_os.path.join(d, "tokenizer_config.json"))
        )
        return has_tok

    if _complete(local_model_dir):
        print(f"[Rerank] 模型文件完整，离线加载: {local_model_dir}")
        return local_model_dir

    # 检查 ModelScope 缓存目录
    modelscope_cache = _os.path.join(project_root, "models", "modelscope")
    modelscope_snapshots_dir = _os.path.join(
        modelscope_cache, "models", model_name.replace("/", "--"), "snapshots"
    )
    if _os.path.isdir(modelscope_snapshots_dir):
        for version in _os.listdir(modelscope_snapshots_dir):
            candidate = _os.path.join(modelscope_snapshots_dir, version)
            if not _os.path.isdir(candidate):
                continue
            if _complete(candidate):
                print(f"[Rerank] ModelScope 缓存命中，离线加载: {candidate}")
                return candidate

    # 本地都没有，尝试 ModelScope 下载
    print(f"[Rerank] 本地 reranker 模型不完整，尝试从 ModelScope 下载: {model_name}")
    try:
        from modelscope import snapshot_download

        _os.makedirs(modelscope_cache, exist_ok=True)
        model_dir = snapshot_download(model_name, cache_dir=modelscope_cache)
        print(f"[Rerank] ModelScope 下载完成: {model_dir}")
        return model_dir
    except ImportError:
        raise RuntimeError(
            "未安装 modelscope，无法下载 reranker 模型。\n"
            "请先安装：pip install modelscope\n"
            "或手动下载 BAAI/bge-reranker-base 到 backend/models/bge-reranker-base/ 后重试。"
        ) from None
    except Exception as e:
        raise RuntimeError(
            f"ModelScope 下载 reranker 模型失败: {e}\n"
            "若本机网络不可用，请在本机执行：\n"
            "  python -c \"from modelscope import snapshot_download; "
            "snapshot_download('BAAI/bge-reranker-base', cache_dir='modelscope')\"\n"
            "下载后重新运行本评测。"
        ) from e


# ───────────────────── v2-m3 → base 回退 ─────────────────────
# Phase 3 B1+: 默认用 v2-m3（精度更高），但沙箱可能无法下载 ~2GB 模型。
# fail-open：v2-m3 不可用时回退到 bge-reranker-base（已离线可用），保证 rerank 不崩溃。
def _resolve_reranker_path_with_fallback() -> str:
    """先试 v2-m3，不可用则回退 base（fail-open，保证 rerank 永不因模型缺失崩溃）。"""
    try:
        return _resolve_reranker_path("BAAI/bge-reranker-v2-m3")
    except Exception as e:
        print(f"[Rerank] v2-m3 不可用，回退到 bge-reranker-base: {e}")
        return _resolve_reranker_path("BAAI/bge-reranker-base")


# ───────────────────── 模型单例（模块级懒加载）─────────────────────
_reranker = None          # AutoModelForSequenceClassification 实例
_reranker_tok = None      # AutoTokenizer 实例
_reranker_loaded_path = None


def _get_device() -> str:
    """返回推理设备：优先 cuda，无 GPU 时回退 cpu。"""
    return "cuda" if torch.cuda.is_available() else "cpu"


def _get_reranker():
    """获取 (model, tokenizer) 单例，首次调用时离线加载。"""
    global _reranker, _reranker_tok, _reranker_loaded_path
    if _reranker is not None and _reranker_tok is not None:
        return _reranker, _reranker_tok

    resolved_path = _resolve_reranker_path_with_fallback()
    print(f"[Rerank] 加载模型: {resolved_path} ...")
    tokenizer = AutoTokenizer.from_pretrained(resolved_path, local_files_only=True)
    model = AutoModelForSequenceClassification.from_pretrained(
        resolved_path, local_files_only=True
    )
    model.eval()  # 推理模式
    # Phase 3 B1+ AC-3: GPU 推理（v2-m3 CPU ~300ms 超 200ms 阈值，GPU ~30ms 达标）
    device = _get_device()
    model.to(device)
    print(f"[Rerank] 模型加载完成，设备: {device}")
    _reranker = model
    _reranker_tok = tokenizer
    _reranker_loaded_path = resolved_path
    return _reranker, _reranker_tok


def rerank(query: str, candidates: list, batch_size: int = 8) -> list:
    """用 cross-encoder 对候选块做二次精排。

    Args:
        query: 用户原始问句（文本）。
        candidates: hybrid_search 返回的候选列表，每项形如
            {id, content, score, metadata, rrf_score, ...}。
        batch_size: 每批句对数（默认 8；候选通常 10~20，分两批即可）。

    Returns:
        按 rerank 分数降序重排后的 candidates 列表。
        保留原字段（id/content/score/metadata/rrf_score），并附加 rerank_score 字段。
        - score 仍是向量相似度（前端 SourceCard 展示用，不改）。
        - rerank_score 为 cross-encoder 输出的相关度 logit，越高越相关。
    """
    if not candidates:
        return []

    model, tok = _get_reranker()
    device = _get_device()
    scored = []

    for i in range(0, len(candidates), batch_size):
        batch = candidates[i : i + batch_size]
        # bge-reranker-base 句对约定：[[query, passage], ...]，无需给 query 加前缀
        pairs = [[query, c["content"]] for c in batch]
        inputs = tok(
            pairs,
            padding=True,
            truncation=True,
            max_length=512,
            return_tensors="pt",
        )
        inputs = {k: v.to(device) for k, v in inputs.items()}
        with torch.no_grad():
            logits = model(**inputs).logits.view(-1,).float()
        for c, s in zip(batch, logits.tolist()):
            item = dict(c)          # 保留所有原始字段
            item["rerank_score"] = float(s)
            scored.append(item)

    # 按 rerank 分数降序
    scored.sort(key=lambda x: x["rerank_score"], reverse=True)
    return scored
