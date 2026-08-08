"""LLM 合成 QA 对 — 知识库第一轮扩充。

用 deepseek-v4-flash 为每个类目生成 30 条常见问答对，
输出到 data/raw/<category>_synthetic.md，直接兼容现有 ingest.py 管道。

使用方式：
    python scripts/generate_synthetic_qa.py              # 全部类目
    python scripts/generate_synthetic_qa.py --cat refund  # 单个类目
    python scripts/generate_synthetic_qa.py --cat refund --count 50  # 自定义数量
    python scripts/generate_synthetic_qa.py --dry-run    # 只生成到 stdout
"""
import os
import sys
import time
import argparse

# 检测 backend 目录
_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
_PROJECT_ROOT = os.path.dirname(_SCRIPT_DIR)
_BACKEND_DIR = os.path.join(_PROJECT_ROOT, "backend")
sys.path.insert(0, _BACKEND_DIR)

from openai import OpenAI
from app.config import DEEPSEEK_API_KEY, DEEPSEEK_BASE_URL, DEEPSEEK_MODEL

# ── 类目定义 ────────────────────────────────────────────

CATEGORIES = {
    "refund": {
        "name": "退款售后",
        "context": "退货退款流程、换货规则、退款到账时间、运费承担、部分退款、跨境退款、已发货退款、退款纠纷",
        "existing_coverage": "已有 30KB 退款 FAQ，覆盖基本流程。合成重点补：边界 case（部分退款、赠品退回）、异常 flow（超时未到账、拒绝退款申诉）、多轮追问（'上次说的退款链接再发一下'）",
    },
    "logistics": {
        "name": "物流配送",
        "context": "发货时效、物流查询、签收规则、物流异常（丢件/破损/显示签收未收到）、修改地址、自提、跨境物流",
        "existing_coverage": "已有 9KB 物流 FAQ，覆盖基本查询。合成重点补：异常 case（物流显示签收但未收到、配送超时索赔）、跨境物流时效、大促期间物流延迟说明",
    },
    "payment": {
        "name": "支付付款",
        "context": "支付方式（微信/支付宝/银行卡/花呗）、支付失败、重复扣款、发票开具、发票修改、退款原路返回、支付限额、跨境支付",
        "existing_coverage": "已有 12KB 支付 FAQ。合成重点补：重复扣款处理、发票修改流程、支付限额说明、大额支付风控拦截",
    },
    "account": {
        "name": "账户安全",
        "context": "注册登录、密码找回、手机换绑、实名认证、账户冻结、注销账户、隐私设置、第三方登录绑定",
        "existing_coverage": "已有 8KB 账户 FAQ。合成重点补：账户被盗应急处理、注销后数据保留政策、海外手机号注册、企业账户 vs 个人账户",
    },
    "promotion": {
        "name": "促销优惠",
        "context": "优惠券领取与使用、满减规则、会员折扣、限时秒杀、积分兑换、新人专享、大促活动规则（618/双11）、优惠叠加规则",
        "existing_coverage": "⚠️ 仅 3KB，极薄。合成重点全量覆盖：优惠券使用限制、叠加规则、过期处理、活动价保、积分获取与过期",
    },
    "security": {
        "name": "安全隐私",
        "context": "隐私政策、数据保护、Cookie 政策、第三方数据共享、用户权利（访问/更正/删除）、儿童隐私、数据泄露应急",
        "existing_coverage": "已有 4KB 安全 FAQ。合成重点补：GDPR/个保法相关、数据删除请求流程、第三方 SDK 数据共享说明、安全漏洞报告渠道",
    },
    "orders": {
        "name": "订单管理",
        "context": "查询订单状态、取消订单、修改订单（地址/商品/规格）、合并订单、订单超时自动取消、订单导出、历史订单查询",
        "existing_coverage": "🆕 全新类目，无现成数据。需从零覆盖：订单全生命周期（待付款→待发货→运输中→已签收→已完成→已取消）、各状态可操作项、异常订单处理",
    },
    "product": {
        "name": "商品信息",
        "context": "商品规格参数、尺码表、材质成分、产地信息、使用说明、保修政策、退换货条件（7天无理由）、商品比价、缺货到货通知",
        "existing_coverage": "🆕 全新类目，无现成数据。需从零覆盖：常见品类（服装/电子/食品/美妆）的通用问答、商品详情页信息解读、商品对比建议",
    },
}

# ── Prompt 模板 ──────────────────────────────────────────

SYSTEM_PROMPT = """你是一个电商客服培训师，负责为知识库生成高质量的常见问答对。

要求：
1. 每个问答必须独立、完整（不需要上下文就能理解）
2. 答案准确、专业、简洁（50-200字），像真实客服会说的话
3. 覆盖：正常流程、边界case、异常情况、多轮追问场景
4. 使用中国大陆电商平台的通用规则（7天无理由、邮费争议处理等）
5. 不要编造具体公司名、电话号、网址（用"请查阅平台公告"或"联系在线客服"替代）
6. 不要生成完全相同或高度重复的问题"""

USER_PROMPT_TEMPLATE = """请为电商客服知识库生成【{name}】类目的常见问答对。

类目范围：{context}

现有覆盖说明：{existing}

请生成 {count} 个问答对，按以下格式输出（严格按此格式）：

Q: [客户问题]
A: [客服回答]

---

Q: [下一个问题]
A: [下一个答案]

每个 QA 对之间用 --- 分隔。现在开始生成："""


# ── 生成逻辑 ─────────────────────────────────────────────

def generate_category(client: OpenAI, cat_key: str, count: int = 30, verbose: bool = True) -> str:
    """调用 DeepSeek 为单个类目生成 QA 对，返回 raw markdown 文本。"""
    cat_info = CATEGORIES[cat_key]
    user_prompt = USER_PROMPT_TEMPLATE.format(
        name=cat_info["name"],
        context=cat_info["context"],
        existing=cat_info["existing_coverage"],
        count=count,
    )

    if verbose:
        print(f"\n  生成中: {cat_info['name']} ({count} 条)...", end=" ", flush=True)
        t0 = time.time()

    for attempt in range(3):
        try:
            response = client.chat.completions.create(
                model=DEEPSEEK_MODEL,
                messages=[
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": user_prompt},
                ],
                temperature=0.5,  # 创造性 + 一致性平衡
                max_tokens=8192,
            )
            content = response.choices[0].message.content
            if not content or len(content.strip()) < 200:
                if attempt < 2:
                    if verbose:
                        print(f"重试(内容太短:{len(content or '')}字符)...", end=" ", flush=True)
                    time.sleep(2)
                    continue
                raise ValueError(f"生成内容过短: {len(content or '')} 字符")

            if verbose:
                elapsed = time.time() - t0
                pairs = content.count("Q: ")
                print(f"完成 ✓ ({pairs} 对, {elapsed:.1f}s)")

            return content

        except Exception as e:
            if attempt < 2:
                if verbose:
                    print(f"重试({e})...", end=" ", flush=True)
                time.sleep(3 * (attempt + 1))
            else:
                raise

    raise RuntimeError(f"类目 {cat_key} 生成失败（3 次重试耗尽）")


def post_process(text: str, cat_key: str) -> str:
    """后处理：添加文件头、筛选有效 QA 对、去重。"""
    cat_info = CATEGORIES[cat_key]
    lines = text.strip().split("\n")
    
    # 构建输出
    output_lines = [
        f"# {cat_info['name']} 常见问答（AI 合成 · 第一轮）",
        f"",
        f"> 自动生成时间：{time.strftime('%Y-%m-%d %H:%M')}",
        f"> 模型：{DEEPSEEK_MODEL}",
        f"> 覆盖场景：{cat_info['context']}",
        f"",
    ]
    
    seen_questions = set()
    qa_count = 0
    
    for line in lines:
        stripped = line.strip()
        if stripped.startswith("Q: ") or stripped.startswith("A: "):
            # 简单去重：Q 开头的问题内容
            if stripped.startswith("Q: "):
                q_text = stripped[3:].strip().rstrip("？?")
                if q_text in seen_questions:
                    continue
                seen_questions.add(q_text)
                qa_count += 1
            output_lines.append(line)
        elif stripped == "---":
            output_lines.append(line)
        elif stripped.startswith("#"):
            # 保留 markdown 标题
            output_lines.append(line)
    
    return "\n".join(output_lines)


def main():
    parser = argparse.ArgumentParser(description="LLM 合成 QA 对生成器")
    parser.add_argument("--cat", help="指定类目 (refund/logistics/payment/account/promotion/security/orders/product)")
    parser.add_argument("--count", type=int, default=30, help="每个类目生成的 QA 数量（默认 30）")
    parser.add_argument("--dry-run", action="store_true", help="只打印到 stdout，不写文件")
    parser.add_argument("--delay", type=float, default=2.0, help="API 调用间隔（秒，默认 2.0）")
    args = parser.parse_args()

    # 构建客户端
    client = OpenAI(api_key=DEEPSEEK_API_KEY, base_url=DEEPSEEK_BASE_URL)

    # 确定要处理的类目
    if args.cat:
        if args.cat not in CATEGORIES:
            print(f"未知类目: {args.cat}，可选：{', '.join(CATEGORIES.keys())}")
            sys.exit(1)
        target_cats = [args.cat]
    else:
        target_cats = list(CATEGORIES.keys())

    data_dir = os.path.join(_BACKEND_DIR, "data", "raw")
    if not args.dry_run:
        os.makedirs(data_dir, exist_ok=True)

    total_pairs = 0
    for cat_key in target_cats:
        raw = generate_category(client, cat_key, args.count)
        processed = post_process(raw, cat_key)
        
        # 统计实际生成的 QA 对数
        pairs_in_file = processed.count("Q: ")
        
        if args.dry_run:
            print(f"\n{'='*60}")
            print(processed)
            print(f"{'='*60}")
        else:
            out_path = os.path.join(data_dir, f"{cat_key}_synthetic.md")
            with open(out_path, "w", encoding="utf-8") as f:
                f.write(processed)
            print(f"    已写入: {out_path} ({pairs_in_file} 对)")

        total_pairs += pairs_in_file

        # 礼貌延迟，避免 API 限流
        if cat_key != target_cats[-1]:
            time.sleep(args.delay)

    print(f"\n{'='*60}")
    print(f"全部完成: {len(target_cats)} 个类目, 共 {total_pairs} 个 QA 对")
    if not args.dry_run:
        print(f"文件位置: {data_dir}/")
        print(f"下一步: cd backend && python ../scripts/ingest.py --clear")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
