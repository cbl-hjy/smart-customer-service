"""Phoenix 可观测性（替代 Langfuse）。

使用 OpenInference 自动 instrumentor：安装后所有 OpenAI 客户端调用自动记录为 span，
无需手动 wrapper / contextvar 注入 trace 上下文。

设计原则：
  - Phoenix collector 不可达 / 依赖缺失 → 初始化失败仅告警，应用照常运行（无埋点）
  - 业务代码零侵入：只需在应用启动时调用一次 init_phoenix()
  - 短生命周期请求（SSE 流式）结束后可调 flush_phoenix() 主动导出，
    避免 BatchSpanProcessor 的批量延迟让 span 迟迟不出现在 Phoenix UI
"""
import logging
import os

logger = logging.getLogger(__name__)

_initialized = False
# register() 返回的 TracerProvider。必须保留引用，否则后续无法 force_flush()：
# BatchSpanProcessor 默认攒够一批 / 等满 5s 才导出，流式请求结束时主动 flush
# 才能保证刚结束的 LLM span 立刻落到 Phoenix。
_tracer_provider = None


def init_phoenix():
    """应用启动时调用：注册 Phoenix collector + 安装 OpenAI instrumentor。失败不抛异常。"""
    global _initialized, _tracer_provider
    if _initialized:
        return
    _initialized = True
    try:
        from phoenix.otel import register

        _tracer_provider = register(
            project_name="smart-customer-service",
            endpoint=os.getenv("PHOENIX_ENDPOINT", "http://127.0.0.1:6006/v1/traces"),
            batch=True,  # 生产用 BatchSpanProcessor，避免每个 span 同步阻塞导出
        )
        from openinference.instrumentation.openai import OpenAIInstrumentor

        # 显式传入 tracer_provider：不依赖「全局 TracerProvider」。
        # 若进程内已有其它库先设过全局 provider，OTel 会拒绝覆盖并只打一条
        # "Overriding of current TracerProvider is not allowed" 警告，
        # 此时 instrument() 默认拿到的会是别人的 provider，span 永远到不了 Phoenix。
        OpenAIInstrumentor().instrument(tracer_provider=_tracer_provider)
        logger.info("Phoenix 已启用（OpenAI 自动埋点）")
    except Exception as e:
        _tracer_provider = None
        logger.warning(f"Phoenix 初始化失败，降级无埋点: {e}")


def get_tracer(name: str = "app.rag"):
    """获取绑定到 Phoenix TracerProvider 的 tracer；未初始化/初始化失败时返回 None。

    WHY 返回 None 而不是 no-op tracer？
      - 调用方（如 pipeline 的检索埋点）需要显式判断「Phoenix 是否可用」，
        None 时直接跳过 span 创建，零开销、零风险；
      - 绝不因埋点导致业务（检索/生成）报错，与 init_phoenix 的降级原则一致。
    """
    if _tracer_provider is None:
        return None
    try:
        return _tracer_provider.get_tracer(name)
    except Exception as e:
        logger.warning(f"获取 Phoenix tracer 失败（降级无埋点）: {e}")
        return None


def flush_phoenix(timeout_millis: int = 5000) -> bool:
    """主动把已结束的 span 推送到 Phoenix。任何异常都吞掉，绝不影响业务响应。

    为什么需要它？
      - batch=True 时 BatchSpanProcessor 是「攒批+定时」导出，span 结束后
        最长要等 schedule_delay（默认 5s）才发出；SSE 请求返回时用户已经
        在看 Phoenix 了，却什么都没有，看起来就像埋点失效。
      - 调用方在流式响应收尾处调一次，即可让本轮 LLM span 立刻可见。

    Returns:
        True 表示已触发并完成导出；False 表示未初始化或导出失败/超时。
    """
    if _tracer_provider is None:
        return False
    try:
        return bool(_tracer_provider.force_flush(timeout_millis))
    except Exception as e:  # 导出失败绝不能影响业务
        logger.warning(f"Phoenix flush 失败（忽略）: {e}")
        return False


__all__ = ["init_phoenix", "flush_phoenix", "get_tracer"]
