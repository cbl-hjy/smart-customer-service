"""Phase 1-4 API 端到端测试 — 验证所有 FastAPI 端点是否正常工作。

使用方法（在 backend 目录下）：
    # 终端 1: 启动服务器
    python -m uvicorn app.main:app --reload --host 127.0.0.1 --port 8000

    # 终端 2: 运行测试
    python test_api.py

前提条件：
    1. 已运行 python ../scripts/ingest.py 导入知识库
    2. .env 中配置了 DEEPSEEK_API_KEY
    3. uvicorn 服务器已启动（见上方命令）

测试覆盖：
    [1] 健康检查        GET  /health
    [2] 创建会话        POST /api/sessions
    [3] SSE 流式聊天    POST /api/chat
    [4] 获取消息历史    GET  /api/sessions/{id}/messages
    [5] 列出会话        GET  /api/sessions
    [6] 提交反馈        POST /api/feedback
    [7] 关闭会话        DELETE /api/sessions/{id}
"""
import json
import httpx
import sys

BASE_URL = "http://127.0.0.1:8000"
TIMEOUT = httpx.Timeout(connect=5.0, read=60.0, write=5.0, pool=5.0)


def print_header(title: str):
    print(f"\n{'=' * 60}")
    print(f"  {title}")
    print(f"{'=' * 60}")


def print_step(step: str, status: str, detail: str = ""):
    icon = "OK" if status == "ok" else "FAIL" if status == "fail" else "..."
    print(f"  [{icon}] {step}" + (f" — {detail}" if detail else ""))


def test_health():
    """[1] 健康检查"""
    print_header("[1] 健康检查 GET /health")
    with httpx.Client(timeout=TIMEOUT) as client:
        resp = client.get(f"{BASE_URL}/health")
        if resp.status_code == 200:
            data = resp.json()
            print_step("HTTP 200", "ok")
            print(f"       知识库: {data.get('knowledge_base_count', '?')} 条")
            print(f"       模型: {'已加载' if data.get('model_loaded') else '未加载'}")
            return True
        else:
            print_step(f"HTTP {resp.status_code}", "fail")
            return False


def test_create_session():
    """[2] 创建会话"""
    print_header("[2] 创建会话 POST /api/sessions")
    with httpx.Client(timeout=TIMEOUT) as client:
        resp = client.post(
            f"{BASE_URL}/api/sessions",
            json={"tenant_id": "default"},
        )
        if resp.status_code == 201:
            data = resp.json()
            session_id = data["session_id"]
            print_step("HTTP 201", "ok", f"session_id={session_id[:8]}...")
            print(f"       状态: {data['status']}")
            print(f"       消息数: {data['message_count']}")
            return session_id
        else:
            print_step(f"HTTP {resp.status_code}", "fail", resp.text)
            return None


def test_chat_sse(session_id: str = None):
    """[3] SSE 流式聊天"""
    print_header("[3] SSE 流式聊天 POST /api/chat")
    question = "商品坏了怎么退款？"

    payload = {"message": question, "tenant_id": "default"}
    if session_id:
        payload["session_id"] = session_id

    print(f"  问题: {question}")

    # SSE 需要用 stream 模式
    with httpx.Client(timeout=TIMEOUT) as client:
        with client.stream("POST", f"{BASE_URL}/api/chat", json=payload) as resp:
            if resp.status_code != 200:
                print_step(f"HTTP {resp.status_code}", "fail")
                return None, None

            print_step("HTTP 200, SSE 流开始", "ok")

            session_id_recv = None
            sources_count = 0
            answer = ""
            usage = None
            event_count = 0

            for line in resp.iter_lines():
                if not line or not line.startswith("data: "):
                    continue

                payload_str = line[6:]  # 去掉 "data: " 前缀
                try:
                    event = json.loads(payload_str)
                except json.JSONDecodeError:
                    continue

                event_count += 1
                etype = event.get("type")

                if etype == "session":
                    session_id_recv = event.get("session_id")
                    print(f"  [session] session_id={session_id_recv[:8]}...")

                elif etype == "sources":
                    sources_count = len(event.get("data", []))
                    print(f"  [sources] 检索到 {sources_count} 个来源")
                    for s in event.get("data", [])[:3]:
                        print(f"    - {s.get('source', '?')} (score={s.get('score', '?')})")

                elif etype == "token":
                    answer += event.get("data", "")
                    # 只在终端打印一次进度点，避免刷屏
                    print(".", end="", flush=True)

                elif etype == "done":
                    usage = event.get("usage", {})
                    print(f"\n  [done] tokens={usage.get('total_tokens', '?')}")
                    print(f"  回答: {answer[:200]}...")

                elif etype == "error":
                    print(f"\n  [error] {event.get('message', '?')}")
                    return session_id_recv, None

            print_step(f"SSE 流结束 ({event_count} 事件)", "ok")
            return session_id_recv, answer


def test_chat_closed_session(session_id: str):
    """[3b] 边界用例：向已关闭会话发消息应返回 400。"""
    print_header("[3b] 边界用例：向 closed 会话发消息")
    with httpx.Client(timeout=TIMEOUT) as client:
        resp = client.post(
            f"{BASE_URL}/api/chat",
            json={"message": "再来一轮", "session_id": session_id, "tenant_id": "default"},
        )
        if resp.status_code == 400:
            print_step("HTTP 400 (正确拒绝)", "ok", resp.json().get("detail", ""))
            return True
        else:
            print_step(f"HTTP {resp.status_code} (期望 400)", "fail")
            return False


def test_multi_turn_context(session_id: str):
    """[3c] 多轮对话：第二轮的 history 是否包含第一轮。"""
    print_header("[3c] 多轮对话上下文传递")
    with httpx.Client(timeout=TIMEOUT) as client:
        # 第二轮：故意问和第一轮相关的问题，看 LLM 是否记住上下文
        with client.stream(
            "POST", f"{BASE_URL}/api/chat",
            json={"message": "运费由谁承担？", "session_id": session_id, "tenant_id": "default"},
        ) as resp:
            if resp.status_code != 200:
                print_step(f"HTTP {resp.status_code}", "fail")
                return False
            print_step("HTTP 200, SSE 流开始", "ok")
            answer = ""
            for line in resp.iter_lines():
                if not line or not line.startswith("data: "):
                    continue
                event = json.loads(line[6:])
                if event.get("type") == "token":
                    answer += event.get("data", "")
                    print(".", end="", flush=True)
                elif event.get("type") == "done":
                    break
                elif event.get("type") == "error":
                    print(f"\n  [error] {event.get('message', '?')}")
                    return False
            print(f"\n  第二轮回答: {answer[:200]}...")
            # 验证 LLM 回答里包含和上下文相关的词
            has_context = any(kw in answer for kw in ["运费", "商家", "买家", "承担"])
            if has_context:
                print_step("上下文已传递给 LLM", "ok", "回答含运费相关词")
                return True
            else:
                print_step("上下文可能未传递", "fail", "回答不含上下文关键词")
                return False


def test_get_messages(session_id: str):
    """[4] 获取消息历史"""
    print_header(f"[4] 获取消息历史 GET /api/sessions/{session_id[:8]}.../messages")
    with httpx.Client(timeout=TIMEOUT) as client:
        resp = client.get(f"{BASE_URL}/api/sessions/{session_id}/messages")
        if resp.status_code == 200:
            messages = resp.json()
            print_step("HTTP 200", "ok", f"{len(messages)} 条消息")
            for msg in messages:
                role = msg["role"]
                content = msg["content"][:80]
                sources = msg.get("sources")
                src_info = f", 来源={len(sources)}" if sources else ""
                print(f"    [{role}] {content}...{src_info}")
            # 返回 assistant 消息的 ID（用于反馈测试）
            for msg in messages:
                if msg["role"] == "assistant":
                    return msg["id"]
            return None
        else:
            print_step(f"HTTP {resp.status_code}", "fail", resp.text)
            return None


def test_list_sessions():
    """[5] 列出会话"""
    print_header("[5] 列出会话 GET /api/sessions")
    with httpx.Client(timeout=TIMEOUT) as client:
        resp = client.get(f"{BASE_URL}/api/sessions?limit=10")
        if resp.status_code == 200:
            sessions = resp.json()
            print_step("HTTP 200", "ok", f"{len(sessions)} 个会话")
            for s in sessions[:5]:
                print(f"    {s['session_id'][:8]}... | {s['status']} | {s['message_count']} 条消息")
            return True
        else:
            print_step(f"HTTP {resp.status_code}", "fail")
            return False


def test_feedback(message_id: int, session_id: str):
    """[6] 提交反馈"""
    print_header(f"[6] 提交反馈 POST /api/feedback (message_id={message_id})")
    with httpx.Client(timeout=TIMEOUT) as client:
        resp = client.post(
            f"{BASE_URL}/api/feedback",
            json={
                "message_id": message_id,
                "session_id": session_id,
                "rating": 5,
                "comment": "回答很准确，引用了知识库",
            },
        )
        if resp.status_code == 201:
            data = resp.json()
            print_step("HTTP 201", "ok", f"rating={data['rating']}")
            return True
        else:
            print_step(f"HTTP {resp.status_code}", "fail", resp.text)
            return False


def test_close_session(session_id: str):
    """[7] 关闭会话"""
    print_header(f"[7] 关闭会话 DELETE /api/sessions/{session_id[:8]}...")
    with httpx.Client(timeout=TIMEOUT) as client:
        resp = client.delete(f"{BASE_URL}/api/sessions/{session_id}")
        if resp.status_code == 200:
            data = resp.json()
            print_step("HTTP 200", "ok", f"状态={data['status']}")
            return True
        else:
            print_step(f"HTTP {resp.status_code}", "fail", resp.text)
            return False


def main():
    print("=" * 60)
    print("  Phase 1-4 API 端到端测试")
    print("  目标: 验证 FastAPI SSE 接口 + 会话管理 + 反馈")
    print("=" * 60)

    # 检查服务器是否运行
    try:
        with httpx.Client(timeout=httpx.Timeout(3.0)) as client:
            client.get(f"{BASE_URL}/")
    except httpx.ConnectError:
        print("\n  [FAIL] 无法连接到服务器！")
        print(f"  请先启动: python -m uvicorn app.main:app --reload --host 127.0.0.1 --port 8000")
        sys.exit(1)

    results = []

    # [1] 健康检查
    results.append(("健康检查", test_health()))

    # [2] 创建会话
    session_id = test_create_session()
    results.append(("创建会话", session_id is not None))

    # [3] SSE 流式聊天（用新创建的会话）
    chat_session_id, answer = test_chat_sse(session_id)
    results.append(("SSE 流式聊天", answer is not None))

    # [3b] 边界用例：关闭后发消息应被拒绝
    if chat_session_id:
        results.append(("边界：关闭后拒绝", test_chat_closed_session(chat_session_id)))
    else:
        results.append(("边界：关闭后拒绝", False))

    # [3c] 多轮上下文 — 新建一个会话跑两轮
    multi_session_id = test_create_session()
    if multi_session_id:
        with httpx.Client(timeout=TIMEOUT) as client:
            with client.stream("POST", f"{BASE_URL}/api/chat",
                json={"message": "商品坏了，运费谁出？", "session_id": multi_session_id, "tenant_id": "default"}) as r:
                for line in r.iter_lines():
                    if line.startswith("data: "):
                        ev = json.loads(line[6:])
                        if ev.get("type") == "done":
                            break
        results.append(("多轮上下文", test_multi_turn_context(multi_session_id)))
    else:
        results.append(("多轮上下文", False))

    # [4] 获取消息历史
    assistant_msg_id = None
    if chat_session_id:
        assistant_msg_id = test_get_messages(chat_session_id)
    results.append(("获取消息历史", assistant_msg_id is not None))

    # [5] 列出会话
    results.append(("列出会话", test_list_sessions()))

    # [6] 提交反馈
    if assistant_msg_id and chat_session_id:
        results.append(("提交反馈", test_feedback(assistant_msg_id, chat_session_id)))
    else:
        print_header("[6] 提交反馈 — 跳过（无 assistant 消息 ID）")
        results.append(("提交反馈", False))

    # [7] 关闭会话
    if chat_session_id:
        results.append(("关闭会话", test_close_session(chat_session_id)))
    else:
        results.append(("关闭会话", False))

    # 汇总
    print_header("测试结果汇总")
    all_pass = True
    for name, passed in results:
        icon = "OK" if passed else "FAIL"
        print(f"  [{icon}] {name}")
        if not passed:
            all_pass = False

    print()
    if all_pass:
        print("  Phase 1-4 API 测试全部通过！")
    else:
        print("  部分测试未通过，请检查上方日志。")

    print("=" * 60)


if __name__ == "__main__":
    main()
