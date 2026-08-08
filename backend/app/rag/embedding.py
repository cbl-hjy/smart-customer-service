"""BGE Embedding 模型封装 — 基于 transformers 直接加载。

为什么不用 sentence-transformers？
  - sentence-transformers 5.x 有 breaking change（Pooling.__init__ 要求 embedding_dimension），
    而旧模型配置不包含这个字段，导致加载就崩
  - 3.x 版本又有 huggingface-hub 依赖冲突问题
  - 追版本是无底洞，不如用 transformers 直接加载，自己写 pooling 逻辑
  - 教学项目追求透明：每一步（tokenize → forward → CLS pooling → L2 normalize）都看得见

BGE 模型的 embedding 原理：
  1. Tokenize：文本 → token IDs + attention_mask
  2. Forward：通过 BERT encoder，得到 last_hidden_state（每个 token 一个向量）
  3. CLS Pooling：取第一个 token [CLS] 的 hidden state 作为整个句子的表示
     （BGE 用 CLS pooling，不是 mean pooling）
  4. L2 Normalize：归一化后余弦相似度 = 点积，计算更快

MVP 用 BAAI/bge-small-zh-v1.5：
  - ~100MB，下载快
  - 512 维向量
  - Phase 2 换 BGE-M3 只改 EMBEDDING_MODEL 配置 + 可能加 dense+sparse 混合
"""
# ── HF 镜像设置必须在 transformers/huggingface_hub import 之前 ──
# 国内 huggingface.co 被墙，必须走 hf-mirror.com 镜像。
# 关键：huggingface_hub.constants.ENDPOINT 在 import 时就固定了，
# 所以必须在任何 HF 相关 import 之前设置环境变量，
# 并且在 import 后直接 patch 常量（防止被其他模块提前 import 过）
import os as _os

_os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
_os.environ.setdefault("HF_HUB_DOWNLOAD_TIMEOUT", "60")

# 先 import huggingface_hub 并强制覆盖 ENDPOINT 常量
# （即使 chromadb/llamaindex 已经触发过 import，这里也能纠正）
# 尊重已设置的系统级 HF_ENDPOINT（用户可在系统环境变量里改）
try:
    import huggingface_hub.constants as _hf_constants
    _hf_constants.ENDPOINT = _os.environ.get("HF_ENDPOINT", "https://hf-mirror.com")
except ImportError:
    pass

# 现在才 import transformers（它会读取已修正的 ENDPOINT）
import torch
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer

from app.config import EMBEDDING_MODEL
from typing import List, Optional, Tuple

# 单例实例：(model, tokenizer, dimension)
_instance: Optional[Tuple[AutoModel, AutoTokenizer, int]] = None


def _resolve_model_path(model_name: str) -> str:
    """确保模型文件完整可用，返回本地目录路径。

    策略：
      1. 检查项目目录 backend/models/<model_short_name>/ 是否有完整模型文件
      2. 完整 → 返回该本地路径（后续离线加载，不发网络请求）
      3. 不完整 → 用 ModelScope 下载到该目录
      4. ModelScope 失败 → 抛异常（不回退 hf-mirror，那对你这台机器超时）

    为什么用项目目录而不是 HF cache？
      - HF cache 依赖 HF_HOME 环境变量，可能指向旧工作区的不完整缓存
        （实际踩坑：HF_HOME 指向了 2026-07-19 的旧工作区，里面有个 .incomplete
         下载残骸，代码误判"缓存命中"导致跳过下载，transformers 又去请求
         hf-mirror.com 补文件 → 超时死循环）
      - HF cache 的 blobs/snapshots/refs 结构复杂，不完整时难以自动检测
      - 项目目录简单直观：文件就在那，完整与否一目了然
      - 换电脑时模型跟着项目走（虽然 95MB 不适合 git，但可以手动拷贝）
    """
    import os

    # 模型目录：backend/models/<model_name 最后一段>/
    # 例如 BAAI/bge-small-zh-v1.5 → backend/models/bge-small-zh-v1.5/
    project_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    model_short_name = model_name.split("/")[-1]
    local_model_dir = os.path.join(project_root, "models", model_short_name)

    # 关键文件完整性检查
    # config.json: 模型配置（必需）
    # vocab.txt: BERT 中文分词词典（必需，BGE 用 BertTokenizer）
    # tokenizer_config.json: tokenizer 配置（必需）
    # pytorch_model.bin 或 model.safetensors: 权重文件（二选一）
    required_files = ["config.json", "vocab.txt", "tokenizer_config.json"]
    has_pytorch = os.path.exists(os.path.join(local_model_dir, "pytorch_model.bin"))
    has_safetensors = os.path.exists(os.path.join(local_model_dir, "model.safetensors"))

    all_present = all(
        os.path.exists(os.path.join(local_model_dir, f)) for f in required_files
    ) and (has_pytorch or has_safetensors)

    if all_present:
        print(f"[Embedding] 模型文件完整，离线加载: {local_model_dir}")
        return local_model_dir

    # 文件不完整，先检查 ModelScope 缓存目录（上次下载的）
    # ModelScope 目录结构: models/modelscope/models/BAAI--bge-small-zh-v1.5/snapshots/master/
    modelscope_cache = os.path.join(project_root, "models", "modelscope")
    modelscope_snapshots_dir = os.path.join(
        modelscope_cache, "models",
        model_name.replace("/", "--"), "snapshots"
    )
    if os.path.isdir(modelscope_snapshots_dir):
        for version in os.listdir(modelscope_snapshots_dir):
            candidate = os.path.join(modelscope_snapshots_dir, version)
            if not os.path.isdir(candidate):
                continue
            if all(os.path.exists(os.path.join(candidate, f)) for f in required_files) and (
                os.path.exists(os.path.join(candidate, "pytorch_model.bin"))
                or os.path.exists(os.path.join(candidate, "model.safetensors"))
            ):
                print(f"[Embedding] ModelScope 缓存命中，离线加载: {candidate}")
                return candidate

    # ModelScope 缓存也没有，才真正下载
    missing = [f for f in required_files if not os.path.exists(os.path.join(local_model_dir, f))]
    if not (has_pytorch or has_safetensors):
        missing.append("pytorch_model.bin 或 model.safetensors")
    print(f"[Embedding] 本地模型不完整，缺失: {missing}")
    print(f"[Embedding] 从 ModelScope 下载到: {modelscope_cache}")

    try:
        from modelscope import snapshot_download

        os.makedirs(modelscope_cache, exist_ok=True)
        model_dir = snapshot_download(model_name, cache_dir=modelscope_cache)
        print(f"[Embedding] ModelScope 下载完成: {model_dir}")
        return model_dir
    except ImportError:
        raise RuntimeError(
            "未安装 modelscope，无法下载模型。\n"
            "请先安装：pip install modelscope\n"
            "或手动下载模型文件到 backend/models/ 目录后重试。"
        ) from None
    except Exception as e:
        raise RuntimeError(
            f"ModelScope 下载模型失败: {e}\n"
            "可能原因：网络不稳定、ModelScope 上该模型文件缺失。\n"
            "建议：\n"
            "1. 多试几次（网络波动）\n"
            "2. 手动从 https://modelscope.cn/models/BAAI/bge-small-zh-v1.5 下载\n"
            "   把 config.json / pytorch_model.bin / vocab.txt / tokenizer_config.json\n"
            "   放到 backend/models/bge-small-zh-v1.5/ 目录下"
        ) from e


def get_embedding_model(model_name: str = None):
    """获取 embedding 模型单例。

    返回 (model, tokenizer, dimension) 三元组。
    首次调用时下载+加载模型（约3-5秒），后续调用直接返回缓存。

    为什么用单例？
      - 模型加载需要 3-5 秒，每次请求都加载会拖垮性能
      - 单例确保全局只加载一次，后续调用直接复用
    """
    global _instance
    if _instance is not None:
        return _instance

    # 模型选择优先级：参数 > config 配置
    name = model_name or EMBEDDING_MODEL

    # 解析为本地路径：确保模型文件完整
    resolved_path = _resolve_model_path(name)

    print(f"[Embedding] 加载模型: {name} (路径: {resolved_path}) ...")

    # local_files_only=True：强制离线加载，不再发任何网络请求
    # （之前的坑：即使本地有缓存，transformers 还是会发 HEAD 请求检查更新，
    #  在国内会超时卡死。加这个参数彻底杜绝网络请求）
    # fix_mistral_regex=False：跳过 transformers 4.x 的 Mistral 正则检查
    #  （这个检查会对所有模型发一次网络请求，即使不是 Mistral，在国内会超时）
    tokenizer = AutoTokenizer.from_pretrained(
        resolved_path, fix_mistral_regex=False, local_files_only=True
    )
    model = AutoModel.from_pretrained(resolved_path, local_files_only=True)
    model.eval()  # 推理模式，关闭 dropout

    # 获取向量维度（hidden_size）
    dimension = model.config.hidden_size
    print(f"[Embedding] 模型加载完成，向量维度: {dimension}")

    _instance = (model, tokenizer, dimension)
    return _instance


def _embed(texts: List[str]) -> torch.Tensor:
    """内部方法：批量文本向量化，返回 torch.Tensor（未归一化）。

    流程：tokenize → model.forward → CLS pooling
    """
    model, tokenizer, _ = get_embedding_model()

    # tokenize：自动 padding + truncation（max_length 通常 512）
    encoded = tokenizer(
        texts,
        padding=True,
        truncation=True,
        max_length=512,
        return_tensors="pt",
    )

    # 推理模式，不需要梯度
    with torch.no_grad():
        outputs = model(**encoded)

    # CLS Pooling：取 [CLS] token（位置 0）的 hidden state
    # last_hidden_state shape: (batch_size, seq_len, hidden_size)
    cls_embeddings = outputs.last_hidden_state[:, 0, :]  # (batch_size, hidden_size)

    return cls_embeddings


def embed_texts(texts: List[str]) -> List[List[float]]:
    """批量文本向量化。

    Args:
        texts: 文本列表

    Returns:
        向量列表（每个向量是归一化后的 float 列表）
    """
    cls_embeddings = _embed(texts)

    # L2 归一化：归一化后余弦相似度 = 点积，ChromaDB 检索更快
    normalized = F.normalize(cls_embeddings, p=2, dim=1)

    return normalized.tolist()


def embed_query(text: str) -> List[float]:
    """单条查询向量化。"""
    cls_embeddings = _embed([text])
    normalized = F.normalize(cls_embeddings, p=2, dim=1)
    return normalized[0].tolist()
