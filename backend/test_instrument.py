"""隔离测试：注册 Phoenix + 安装 OpenAI instrumentor，打一个真实 DeepSeek 调用，
强制 flush，确认 span 是否被导出到 Phoenix。"""
import os
import time
from phoenix.otel import register
from openinference.instrumentation.openai import OpenAIInstrumentor
from opentelemetry import trace

# 用和后端 phoenix_client 完全相同的注册方式
tp = register(
    project_name="instrument-test",
    endpoint="http://127.0.0.1:6006/v1/traces",
    batch=True,
)
OpenAIInstrumentor().instrument()
print("instrumented:", OpenAIInstrumentor().is_instrumented_by_opentelemetry)

from openai import OpenAI
client = OpenAI(
    api_key=os.environ["DEEPSEEK_API_KEY"],
    base_url=os.environ.get("DEEPSEEK_BASE_URL", "https://api.deepseek.com/v1"),
)

tracer = trace.get_tracer("test")
with tracer.start_as_current_span("manual-span"):
    resp = client.chat.completions.create(
        model="deepseek-chat",
        messages=[{"role": "user", "content": "say hi in 3 words"}],
        max_tokens=20,
    )
    print("LLM reply:", resp.choices[0].message.content)

print("force flushing...")
tp.force_flush()
time.sleep(3)
print("done; check Phoenix project 'instrument-test'")
