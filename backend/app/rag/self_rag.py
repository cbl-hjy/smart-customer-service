"""Self-RAG（轻量版）— 生成后自我反思 + 按需精准补缺检索（Phase 5）。

与 Phase 3-C faithfulness_check 的区别（为什么需要两个）：
  - faithfulness_check：硬闸门。二分类（忠实/不忠实），不忠实就整段重检索+重生成（最多1次）。
                        代价高，只在「高风险」触发。
  - self_rag（本模块）：软反思。产出分级的 grounded 评分 + 具体「缺了哪些信息」清单，
                        当模型自己判断需要更多证据时，只针对缺的点做一次「精准补缺检索」，
                        再生成一段**补充**话术追加到回答后面（而非推倒重来）。
                        常开、低成本，并对外暴露 grounded 信号供可观测性/前端展示。

之所以保留两者：硬闸门兜底防严重幻觉，软反思提质 + 可解释，分工不同。
"""
import json
import logging
import re
from typing import Dict, Any, List, Optional

from app.rag.generation import get_client
from app.rag.embedding import embed_query
from app.rag.hybrid import hybrid_search
from app.config import DEEPSEEK_MODEL

logger = logging.getLogger(__name__)

SELF_RAG_PROMPT = """你是严谨的回答自评员。给定【用户问题】【知识库上下文】【AI回答】，请评估回答是否完全基于上下文、有无遗漏关键信息。

评估规则：
1. 逐条核对：回答中的每个事实声明都应能在【知识库上下文】中找到依据。
2. 若某些重要信息在上下文中存在、但 AI 回答遗漏了，请列出（missing）。
3. 若回答包含上下文未提及的具体数字/政策/承诺，判为不 grounded（grounded=false）。
4. 若为了更好回答，需要再从知识库补充检索某方面信息，请在 needs_retrieval 标明 true，并在 missing 写出要补检索的关键点。
5. 给出 0-1 的 grounded 置信度（confidence）：完全有依据=1，部分缺依据=0.5，明显编造=0。

只返回一个 JSON 对象，不要任何额外文字：
{{"grounded": true, "confidence": 0.9, "missing": [], "needs_retrieval": false}}

【用户问题】
{query}

【知识库上下文】
{context}

【AI回答】
{answer}"""

SUPPLEMENT_PROMPT = """你是电商客服助手。用户问题：【{query}】
你已给出的初步回答：【{first_answer}】
你判断还需补充以下信息：【{missing}】
以下是补充检索到的知识库内容：
{extra_context}

请只输出一段简洁的补充回答（不超过120字），专门针对上面【需补充】的点补全，不要重复初步回答已有的内容。若补充内容与初步回答存在冲突，以补充内容为准。"""


def _parse_self_rag_json(content: str) -> Optional[Dict[str, Any]]:
    """鲁棒解析 Self-RAG 反思 JSON（兜底空 JSON / markdown 围栏 / 前后废话）。

    DeepSeek 在 json_object 模式下偶发返回：
      - 空串（直接 fail）
      - 带 ```json 围栏的包裹（json.loads 直接抛异常）
      - 前置/后置解释性废话（"好的，以下是评估结果：{...}"）
    这里统一：去围栏 → 截取首个 '{' 到最后一个 '}' 的子串 → 容错解析。
    解析失败返回 None，上层据此重试 / fail-open，而不是静默放行（避免反思静默 no-op）。
    """
    if not content:
        return None
    text = content.strip()
    # 1) 去 markdown 代码围栏 ```json ... ``` / ``` ... ```
    fence = re.search(r"```(?:json)?\s*(.*?)\s*```", text, re.DOTALL | re.IGNORECASE)
    if fence:
        text = fence.group(1).strip()
    # 2) 截取首个 '{' 到最后一个 '}' 的子串（应对前后废话）
    start, end = text.find("{"), text.rfind("}")
    if start != -1 and end > start:
        text = text[start : end + 1]
    try:
        data = json.loads(text)
    except (json.JSONDecodeError, ValueError):
        return None
    if not isinstance(data, dict):
        return None
    return data


def self_reflect(query: str, answer: str, context: str) -> Dict[str, Any]:
    """对回答做自我反思，返回分级评估。异常 fail-open：默认认为已 grounded。

    重试：deepseek 对 json_object 请求偶发返回空内容或带围栏/废话的非纯 JSON，
    这里最多重试 1 次（共 2 次），经 _parse_self_rag_json 容错解析仍失败才 fail-open 放行。
    """
    client = get_client()
    prompt = SELF_RAG_PROMPT.format(query=query, context=context, answer=answer)
    last_err = None
    for _ in range(2):
        try:
            resp = client.chat.completions.create(
                model=DEEPSEEK_MODEL,
                messages=[{"role": "user", "content": prompt}],
                temperature=0,
                max_tokens=400,
                response_format={"type": "json_object"},
            )
            content = (resp.choices[0].message.content or "").strip()
            data = _parse_self_rag_json(content)
            if data is None:
                last_err = "empty/non-json content"
                continue
            # 容错取字段（confidence 可能是字符串/异常类型，统一转 float，失败回退 0.5）
            confidence_raw = data.get("confidence", 0.5)
            try:
                confidence = float(confidence_raw)
            except (TypeError, ValueError):
                confidence = 0.5
            return {
                "grounded": bool(data.get("grounded", True)),
                "confidence": confidence,
                "missing": [str(x) for x in (data.get("missing") or [])],
                "needs_retrieval": bool(data.get("needs_retrieval", False)),
            }
        except Exception as e:
            last_err = e
    logger.error(f"Self-RAG 反思异常，fail-open: {last_err}")
    return {"grounded": True, "confidence": 0.5, "missing": [], "needs_retrieval": False}


# 类目词表（与 ingest.py 的 infer_category_from_source、hybrid_search 的 where 过滤保持一致）。
# 用于：当意图未明确指向某类目时，从 query + 缺失关键词里硬猜 candidate category。
_CATEGORY_KW_RULES = [
    (r"退款|售后|退货|换货", "refund"),
    (r"物流|配送|快递|发货", "logistics"),
    (r"支付|付款|发票|价格", "payment"),
    (r"账户|密码|安全|验证", "account"),
]


def _infer_categories(intent: str, query: str, missing_text: str = "") -> Optional[List[str]]:
    """根据意图 + 查询/缺失关键词，推断补缺检索应预过滤的候选 category 列表。

    设计（为什么这样映射）：
      - 明确意图优先（覆盖面最稳）：refund_dispute→只盯着退款类；complaint→退款+通用。
      - 其余（consult / out_of_scope 等）：模型没给明确类目，就从 query + 缺失点里
        用关键词硬猜；猜不出（返回 None）就不过滤，让混合检索自由召回，避免误杀相关块。
    返回的 list 会做成 {"category": {"$in": list}} 透传给向量检索。
    """
    # 1) 明确意图映射（与意图分类枚举一致）
    explicit = {
        "refund_dispute": ["refund"],
        "complaint": ["refund", "general"],
    }
    if intent in explicit:
        return explicit[intent]

    # 2) 其余：关键词推断（query + missing 一起看，缺失点往往是"还差哪方面"的强信号）
    text = f"{query} {missing_text}"
    cats: set = set()
    for pat, cat in _CATEGORY_KW_RULES:
        if re.search(pat, text):
            cats.add(cat)
    return list(cats) if cats else None


def _build_where(intent: str, query: str, missing: List[str]) -> Optional[Dict]:
    """构造 metadata 预过滤条件；推断不出类目则返回 None（不过滤，交给混合检索自由召回）。"""
    cats = _infer_categories(intent, query, " ".join(missing))
    if not cats:
        return None
    return {"category": {"$in": cats}}


def _generate_supplement(
    query: str, first_answer: str, missing: List[str], extra_context: str
) -> tuple:
    """生成一段补充话术，返回 (supplement_text, usage_dict)。

    与单跳时代逻辑一致：只针对 missing 要点补全，不重复首轮回答已有内容；
    若与首轮冲突以补充内容为准。返回 usage 以便多跳累加 token 消耗。
    """
    client = get_client()
    prompt = SUPPLEMENT_PROMPT.format(
        query=query,
        first_answer=first_answer,
        missing="；".join(missing),
        extra_context=extra_context,
    )
    resp = client.chat.completions.create(
        model=DEEPSEEK_MODEL,
        messages=[{"role": "user", "content": prompt}],
        temperature=0.3,
        max_tokens=300,
    )
    supplement = (resp.choices[0].message.content or "").strip()
    usage = {
        "prompt_tokens": resp.usage.prompt_tokens,
        "completion_tokens": resp.usage.completion_tokens,
        "total_tokens": resp.usage.total_tokens,
    }
    return supplement, usage


def self_rag_refine(
    query: str,
    retrieved: List[Dict[str, Any]],
    conversation_history: Optional[List[Dict[str, str]]] = None,
    first_answer: str = "",
    context: str = "",
    intent: str = "",
    max_hops: int = 2,
) -> Dict[str, Any]:
    """对首轮回答做 Self-RAG：若模型判断需要补检索，则做「最多 max_hops 跳」的精准补缺，
    每跳补齐并生成补充话术后，对「首轮回答 + 已累计补充话术」再反思一次，
    直到 grounded 或跳数用尽，最终拼出完整补充话术。

    多跳流程（为什么这样做）：
      - 第 1 跳：用 subq = query + missing 补缺并生成补充话术（保持旧逻辑）。
      - 补充后对「首轮+补充」再 self_reflect；若仍 needs_retrieval 且 missing 非空，
        基于新 missing 进行第 2 跳补缺（追加到前一段话术后），如此迭代。
      - 达到 max_hops 或已 grounded（不再需要补检索）则停止。
    元数据预过滤：每跳拼 subq 前，按 intent + missing 关键词映射出候选 category，
    构造 where={"category": {"$in": cats}} 透传给 hybrid_search（结果<2 时其内部会降级放弃过滤）。

    返回 {answer, refined, reflect, usage_delta, hops}
      - answer: 拼接后的补充话术（refined=False 时为空串，表示不需要/未做补充）
      - refined: 是否真的做了补缺补充
      - reflect: 最后一跳的 self_reflect 分级评估（供前端 self_rag 字段）
      - usage_delta: 各跳补缺产生的 token 消耗累加（无补充时为空）
      - hops: 实际补缺跳数（整数，供可观测性）
    注意：answer/refined/reflect/usage_delta 四个键始终保留（前端契约），仅额外多了 hops。
    全程 fail-open：任一环节异常都降级为「不补充、保留原回答」（不抛出）。
    """
    reflect = self_reflect(query, first_answer, context)
    if not reflect["needs_retrieval"] or not reflect["missing"]:
        # 首轮反思即认为无需补检索：直接放行，0 跳。
        return {
            "answer": "",
            "refined": False,
            "reflect": reflect,
            "usage_delta": {},
            "hops": 0,
        }

    supplement_parts: List[str] = []
    usage_delta: Dict[str, int] = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
    hops_done = 0

    try:
        for _ in range(max_hops):
            # 1) 拼补检索子查询（missing 要点），并按意图/缺失关键词做元数据预过滤
            subq = (query + " " + " ".join(reflect["missing"]))[:200]
            where = _build_where(intent, query, reflect["missing"])
            q_emb = embed_query(subq)
            extra = hybrid_search(subq, q_emb, top_k=3, where=where)

            extra_context = "\n\n".join(
                f"[来源{i+1}] {c.get('metadata', {}).get('source', '?')}\n{c['content']}"
                for i, c in enumerate(extra)
            )
            supplement, usage = _generate_supplement(
                query, first_answer, reflect["missing"], extra_context
            )
            if supplement:
                supplement_parts.append(supplement)
                usage_delta["prompt_tokens"] += usage["prompt_tokens"]
                usage_delta["completion_tokens"] += usage["completion_tokens"]
                usage_delta["total_tokens"] += usage["total_tokens"]
            hops_done += 1

            # 2) 把「首轮回答 + 已累计补充话术」拼起来，再反思一次
            combined = first_answer
            if supplement_parts:
                combined = first_answer + "\n\n" + "\n\n".join(supplement_parts)
            reflect = self_reflect(query, combined, context)

            # 3) 已 grounded 或不再需要补检索 → 停止；否则进入下一跳（若还有 hops 配额）
            if not reflect["needs_retrieval"] or not reflect["missing"]:
                break
    except Exception as e:
        logger.warning(f"Self-RAG 多跳补缺异常，维持原回答（不补充）: {e}")
        # fail-open：任一跳异常则整体降级为「不补充、保留原回答」，避免半截补充误导用户
        return {
            "answer": "",
            "refined": False,
            "reflect": reflect,
            "usage_delta": {},
            "hops": 0,
        }

    refined = len(supplement_parts) > 0
    # 无补充则 usage_delta 置空，保持「无补充时为空」的契约
    if not refined:
        usage_delta = {}
    return {
        "answer": "\n\n".join(supplement_parts),
        "refined": refined,
        "reflect": reflect,
        "usage_delta": usage_delta,
        "hops": hops_done,
    }
