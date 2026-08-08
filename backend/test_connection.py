"""验证 DeepSeek API 连接是否正常。"""
import os
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

client = OpenAI(
    api_key=os.getenv("DEEPSEEK_API_KEY"),
    base_url=os.getenv("DEEPSEEK_BASE_URL"),
)

response = client.chat.completions.create(
    model=os.getenv("DEEPSEEK_MODEL", "deepseek-chat"),
    messages=[
        {"role": "system", "content": "你是一个电商客服助手。"},
        {"role": "user", "content": "你好，请问7天无理由退款怎么申请？"},
    ],
    max_tokens=200,
    temperature=0.3,
)

print("=== DeepSeek API 连接测试 ===")
print(f"模型: {response.model}")
print(f"回复: {response.choices[0].message.content}")
print(f"Token 用量: {response.usage.total_tokens}")
print("=== 连接成功！ ===")
