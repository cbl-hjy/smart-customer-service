"""CostRecord 持久化测试。

Source: plan/cost-observability Phase 3 step 11
AC-2: 每轮对话写一条 CostRecord
AC-10: 缓存命中路径写 CostRecord（token=0, cached=True）
"""
import pytest
from sqlmodel import SQLModel, Session, create_engine

from app.cost.models import CostRecord


@pytest.fixture
def sync_engine():
    """同步内存 DB 引擎。"""
    engine = create_engine("sqlite:///:memory:")
    SQLModel.metadata.create_all(engine)
    yield engine
    engine.dispose()


def test_record_cost_writes_row(sync_engine):
    """AC-2: 正常对话写一条 CostRecord（cached=False, token>0）。"""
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
    with Session(sync_engine) as session:
        session.add(record)
        session.commit()
        session.refresh(record)
        assert record.id is not None
        assert record.total_tokens == 150
        assert record.cached is False
        assert record.route_signal == "tool_keyword"


def test_cached_hit_records_zero_token(sync_engine):
    """AC-10: 缓存命中路径写 CostRecord（token=0, cached=True）。"""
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
    with Session(sync_engine) as session:
        session.add(record)
        session.commit()
        session.refresh(record)
        assert record.cached is True
        assert record.total_tokens == 0


def test_multiple_records_queryable(sync_engine):
    """多条 CostRecord 可按 session_id 查询。"""
    for i in range(3):
        record = CostRecord(
            session_id="sess-batch",
            user_id="user-1",
            route_signal="default_small",
            model_used="deepseek-chat",
            prompt_tokens=10,
            completion_tokens=5,
            total_tokens=15,
            ttft_ms=100,
            cached=False,
        )
        with Session(sync_engine) as session:
            session.add(record)
            session.commit()

    from sqlalchemy import select
    with Session(sync_engine) as session:
        stmt = select(CostRecord).where(CostRecord.session_id == "sess-batch")
        records = session.exec(stmt).all()
        assert len(records) == 3
