"""query_rewrite — 查询改写模块，支持 expand/decompose/hyde 三模式。

Source: plan/rag-deepening-kb-expansion Phase 2 step 6
AC-5: 短查询 HitRate@5 >= 0.85（expand/hyde 模式提升短查询召回）
AC-6: faithfulness >= 0.90（改写不引入幻觉）
AC-14: fail-open（LLM 失败降级原查询，返回非空）

接口设计：
  rewrite_query(query, mode, history=None) -> str | list[str]
  - mode="expand": 短查询扩写为更丰富的检索文本（返回 str）
  - mode="decompose": 复合查询拆子问题（返回 list[str]，<=3 个）
  - mode="hyde": 生成假设文档（返回 str）
  - history: Optional[List[Dict]] 预留参数（Phase 4 context_rewrite 复用）
  - fail-open: LLM 失败时返回原查询（expand/hyde）或 [原查询]（decompose）
"""
import json
import logging
from typing import List, Dict, Optional, Union

from app.rag.context_rewrite import _format_history  # 复用统一的历史格式化（3 轮=6 条）
logger = logging.getLogger(__name__)

# 子问题数量上限（plan: <=3，与 query_decompose.py 保持一致）
MAX_SUB_QUERIES = 3

_VALID_MODES = ("expand", "decompose", "hyde")


def _call_llm(prompt: str, json_mode: bool = False) -> Union[str, dict]:
    """调用 DeepSeek LLM，返回文本或 JSON dict。

    Args:
        prompt: 完整 prompt 文本。
        json_mode: True 时用 response_format=json_object，返回解析后的 dict。

    Returns:
        json_mode=False 返回 str；json_mode=True 返回 dict。
    """
    from app.rag.generation import get_client
    from app.config import DEEPSEEK_MODEL

    client = get_client()
    kwargs: dict = {
        "model": DEEPSEEK_MODEL,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0.3,
    }
    if json_mode:
        kwargs["response_format"] = {"type": "json_object"}
    response = client.chat.completions.create(**kwargs)
    content = response.choices[0].message.content.strip()
    if json_mode:
        return json.loads(content)
    return content


def _build_expand_prompt(query: str, history: Optional[List[Dict]] = None) -> str:
    """expand 模式 prompt：短查询扩写为知识库风格文本。"""
    return f"""你是电商客服知识库检索专家。请将以下短查询扩写为一段更丰富的检索文本，包含可能的关键词和规则描述。

短查询：{query}{_format_history(history)}

要求：
1. 扩写后的文本应包含知识库中可能出现的具体规则、数字、条件
2. 保持客观、第三人称
3. 不要编造具体数字，只描述可能的方向
4. 直接输出扩写文本，不要其他说明"""


def _build_decompose_prompt(query: str, history: Optional[List[Dict]] = None) -> str:
    """decompose 模式 prompt：复合查询拆子问题。"""
    return f"""你是查询分解专家。将以下复合查询拆分为 {MAX_SUB_QUERIES} 个以内的独立子问题。

复合查询：{query}{_format_history(history)}

请以 JSON 格式返回：{{"sub_queries": ["子问题1", "子问题2", ...]}}

要求：
1. 每个子问题独立可检索
2. 子问题数量 <= {MAX_SUB_QUERIES}
3. 子问题合起来覆盖原查询全部信息需求
4. 返回纯 JSON"""


def _build_hyde_prompt(query: str, history: Optional[List[Dict]] = None) -> str:
    """hyde 模式 prompt：生成假设文档。"""
    return f"""你是电商客服知识库文档生成助手。请为以下查询生成一段「假设的知识库原文」，模拟客服 FAQ 文档的措辞和风格。

查询：{query}{_format_history(history)}

要求：
1. 生成一段客观、第三人称的知识库风格文本
2. 包含可能的具体规则、数字、条件
3. 不要编造确切数字，描述可能的方向
4. 直接输出假设文档内容，不要其他说明"""


def rewrite_query(
    query: str,
    mode: str = "expand",
    history: Optional[List[Dict]] = None,
) -> Union[str, List[str]]:
    """查询改写入口，按 mode 调用对应改写策略。

    Args:
        query: 用户原始查询。
        mode: 改写模式 — "expand"（短查询扩写）/ "decompose"（复合查询分解）/ "hyde"（假设文档）。
        history: 可选对话历史（Phase 4 context_rewrite 复用参数，只取最近 3 轮）。

    Returns:
        expand/hyde 模式返回 str（改写后文本）；
        decompose 模式返回 list[str]（子查询列表，<= MAX_SUB_QUERIES 个）。

    Raises:
        ValueError: mode 不在 _VALID_MODES 中。

    Fail-open:
        LLM 调用失败或返回空时，expand/hyde 返回原查询，decompose 返回 [原查询]。
    """
    if mode not in _VALID_MODES:
        raise ValueError(f"Unsupported mode: {mode}, must be one of {_VALID_MODES}")

    if mode == "expand":
        prompt = _build_expand_prompt(query, history)
        try:
            result = _call_llm(prompt)
            if not result or not isinstance(result, str):
                logger.warning("expand 返回空，fail-open 返回原查询")
                return query
            return result
        except Exception as e:
            logger.warning(f"expand 失败，fail-open 返回原查询: {e}")
            return query

    if mode == "decompose":
        prompt = _build_decompose_prompt(query, history)
        try:
            result = _call_llm(prompt, json_mode=True)
            if isinstance(result, dict):
                sub_queries = result.get("sub_queries", [])
            elif isinstance(result, str):
                sub_queries = json.loads(result).get("sub_queries", [])
            else:
                sub_queries = []
            if not sub_queries:
                logger.warning("decompose 返回空，fail-open 返回 [原查询]")
                return [query]
            return sub_queries[:MAX_SUB_QUERIES]
        except Exception as e:
            logger.warning(f"decompose 失败，fail-open 返回 [原查询]: {e}")
            return [query]

    # mode == "hyde"
    prompt = _build_hyde_prompt(query, history)
    try:
        result = _call_llm(prompt)
        if not result or not isinstance(result, str):
            logger.warning("hyde 返回空，fail-open 返回原查询")
            return query
        return result
    except Exception as e:
        logger.warning(f"hyde 失败，fail-open 返回原查询: {e}")
        return query
