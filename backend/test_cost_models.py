"""CostRecord 模型测试。

Source: plan/cost-observability Phase 1 step 2
AC-2: cost_records 表存在，每轮对话写一条 CostRecord
"""
import pytest
from sqlmodel import SQLModel, Session, create_engine

from app.cost.models import CostRecord


class TestCostRecordModel:
    """AC-2: CostRecord 模型字段完整性。"""

    def test_model_has_required_fields(self):
        """CostRecord 必须含所有 spec 定义的字段。"""
        columns = {c.name for c in CostRecord.__table__.columns}
        required = {
            "id", "session_id", "user_id", "message_id", "intent",
            "route_signal", "model_used", "prompt_tokens", "completion_tokens",
            "total_tokens", "ttft_ms", "cached", "created_at",
        }
        assert required.issubset(columns), f"缺少字段: {required - columns}"

    def test_model_can_be_instantiated(self):
        """CostRecord 可实例化并写入内存 DB。"""
        engine = create_engine("sqlite:///:memory:")
        SQLModel.metadata.create_all(engine)
        record = CostRecord(
            session_id="sess-1",
            user_id="user-1",
            route_signal="tool_keyword",
            model_used="deepseek-reasoner",
            prompt_tokens=100,
            completion_tokens=50,
            total_tokens=150,
            ttft_ms=800,
            cached=False,
        )
        with Session(engine) as session:
            session.add(record)
            session.commit()
            session.refresh(record)
            assert record.id is not None
            assert record.created_at is not None

    def test_cached_record_has_zero_tokens(self):
        """AC-10: 缓存命中路径 CostRecord token=0, cached=True。"""
        engine = create_engine("sqlite:///:memory:")
        SQLModel.metadata.create_all(engine)
        record = CostRecord(
            session_id="sess-1",
            user_id="user-1",
            route_signal="default_small",
            model_used="deepseek-chat",
            prompt_tokens=0,
            completion_tokens=0,
            total_tokens=0,
            ttft_ms=0,
            cached=True,
        )
        with Session(engine) as session:
            session.add(record)
            session.commit()
            session.refresh(record)
            assert record.cached is True
            assert record.total_tokens == 0
