"""RAG 管道端到端测试 — 验证检索+生成是否正常工作。

使用方法（在 backend 目录下）：
    python test_rag.py

前提条件：
    1. 已运行 python ../scripts/ingest.py 导入知识库
    2. .env 中配置了 DEEPSEEK_API_KEY
"""
# ── HF 镜像设置必须在所有 app import 之前 ──
import os
os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
os.environ.setdefault("HF_HUB_DOWNLOAD_TIMEOUT", "60")

import sys

# 确保当前目录在 path 中
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from app.rag.retrieval import count
from app.rag.pipeline import get_pipeline


def test_rag():
    print("=" * 60)
    print("RAG 管道端到端测试")
    print("=" * 60)

    # 1. 检查知识库是否有数据
    total = count()
    print(f"\n[1/3] 知识库状态: {total} 条记录")
    if total == 0:
        print("  ❌ 知识库为空！请先运行: python ../scripts/ingest.py")
        return

    # 2. 测试查询
    pipeline = get_pipeline()
    test_questions = [
        "商品坏了怎么退款？",
        "物流一般多久能到？",
        "优惠券能不能叠加使用？",
    ]

    print(f"\n[2/3] 开始测试 {len(test_questions)} 个问题...\n")

    for i, question in enumerate(test_questions, 1):
        print(f"  ── 问题 {i}: {question}")
        result = pipeline.query(question)
        print(f"  回答: {result['answer'][:200]}...")
        print(f"  来源: {len(result['sources'])} 个片段, "
              f"最高分: {result['sources'][0]['score']:.4f}" if result['sources'] else "  无来源")
        print(f"  Token: {result['usage']['total_tokens']}")
        print()

    # 3. 测试不在知识库中的问题（验证"不知道就说不知道"）
    print("[3/3] 测试未知问题（应回答不知道）...")
    unknown_q = "如何造火箭？"
    print(f"  问题: {unknown_q}")
    result = pipeline.query(unknown_q)
    print(f"  回答: {result['answer'][:200]}")
    print()

    print("=" * 60)
    print("测试完成！")
    print("=" * 60)


if __name__ == "__main__":
    test_rag()
