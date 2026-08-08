"""语义缓存（Semantic Cache）— 用向量相似度复用历史答案。

为什么需要语义缓存？
  - 客服场景里"退款流程是什么""怎么开发票"这类问题会被反复问到，
    每次都走 检索 → DeepSeek 生成 约 2s 延迟 + 真金白银的 token 成本。
  - 如果两次提问语义接近（近义/同义），答案本就一样，没必要再调 LLM。
  - 思路：把"问题向量 → 历史答案"缓存下来，新提问先算相似度，
    命中就直接 replay 旧答案，首 token 延迟从 ~2s 降到 <50ms、成本趋零。

为什么用「向量余弦相似度 + 高阈值」而不是字面匹配？
  - 用户措辞千变万化（"退款咋弄" vs "怎么退款"），字面匹配漏判严重。
  - embed_query 已做 L2 归一化，余弦相似度 = 点积（np.dot），计算极快。
  - 阈值默认 0.90：只在「近义/同义」时才命中——宁可漏判不可误答，
    客服场景答错一句的代价远高于多算一次 LLM。

为什么 SQLite 持久化 + 内存双写？
  - 持久化：重启后端后缓存不丢，命中率随时间累积。
  - 内存 list[dict]：避免每次查询都 SELECT 全表，相似度在内存里 O(n) 算完；
    启动时全量加载一次，写入时追加，读取时零 DB 开销。
"""
import asyncio
import json
import logging
import time
from typing import Optional, Dict, Any, List

import numpy as np
from sqlalchemy import select, delete
from sqlalchemy.ext.asyncio import AsyncSession

from app.config import SEMANTIC_CACHE_THRESHOLD
from app.rag.embedding import embed_query
from app.models.database import engine, SemanticCacheRow

logger = logging.getLogger(__name__)

# ── 内存索引淘汰策略（LRU + TTL）────────────────────────
# WHY：内存索引 self._entries 原先只增不减，长期运行的进程会无限膨胀（内存泄漏）。
#   加两道闸门：
#     - MAX_ENTRIES：LRU 上限，超过时淘汰「最久未使用」的条目（列表头部）；
#     - TTL_SECONDS：过期时间，lookup 时顺手清理超龄条目（答案可能已过时）。
#   两者都只作用于「进程内内存索引」，不主动删 SQLite 行：
#     持久层是可再生副产物，重启后重新加载时 stored_at 会重置，
#     由内存侧的 LRU/TTL 再次约束规模，避免为淘汰引入额外的 DB 写放大。
# 优先读 config.py 的同名配置（当前不存在，则回退到模块常量；按约定不新增 config 项）。
try:  # pragma: no cover - 配置项可选
    from app.config import SEMANTIC_CACHE_MAX_ENTRIES as MAX_ENTRIES
except ImportError:
    MAX_ENTRIES = 1000
try:  # pragma: no cover - 配置项可选
    from app.config import SEMANTIC_CACHE_TTL_SECONDS as TTL_SECONDS
except ImportError:
    TTL_SECONDS = 3600


class SemanticCache:
    """语义缓存：内存索引 + SQLite 落盘。

    内存结构 self._entries: list[dict]，每个元素
        {"id": int, "embedding": np.array, "answer": str,
         "sources": list, "hit_count": int}
    其中 embedding 直接存 numpy 数组，lookup 时 np.dot 算相似度。
    """

    def __init__(self, threshold: Optional[float] = None, persist: bool = True):
        # 命中阈值：相似度 ≥ 该值才复用旧答案。None 时回退到全局配置（默认 0.90）。
        self.threshold = threshold if threshold is not None else SEMANTIC_CACHE_THRESHOLD
        # persist=True（默认，生产使用）：内存索引 + SQLite 落盘，重启不丢。
        # persist=False（评测脚本用）：仅内存索引、完全不碰 SQLite 文件，
        #   避免与运行中的 uvicorn 争用同一 .db 文件的写锁（database is locked）。
        self.persist = persist
        # 内存索引（含 numpy embedding），启动时从 DB 全量加载、写入时追加。
        self._entries: List[Dict[str, Any]] = []
        # 是否已从 DB 加载过：避免每次 lookup 都读全表。
        self._loaded = False

    async def _ensure_loaded(self):
        """首次访问时把 semantic_cache 全表载入内存。

        为什么懒加载而不是启动时强制加载？
          - 缓存是「查询加速」副产品，不应拖慢应用启动；
          - 首次 lookup/store 时加载一次即可，之后内存直接命中。
        若表尚未创建（极端时序）或加载失败，降级为空索引，保证服务不崩。
        """
        if self._loaded:
            return
        if not self.persist:
            # 内存模式：不读 SQLite，直接以空索引就绪。
            self._loaded = True
            return
        try:
            async with AsyncSession(engine) as session:
                result = await session.execute(select(SemanticCacheRow))
                rows = result.scalars().all()
            entries = []
            load_ts = time.time()
            for row in rows:
                entries.append(
                    {
                        "id": row.id,
                        # query_embedding 存的是 JSON 字符串，还原成 numpy 数组
                        "embedding": np.array(json.loads(row.query_embedding), dtype=float),
                        "answer": row.answer_text,
                        # sources_json 同样存 JSON 字符串，还原成来源列表
                        "sources": json.loads(row.sources_json),
                        "hit_count": row.hit_count,
                        # 作用域（B5）：从 DB 加载历史条目时也读回，保证内存索引与库一致
                        "tenant_id": row.tenant_id,
                        "session_id": row.session_id,
                        # TTL：DB 行没有时间戳列（不改 schema），以「加载时刻」作为
                        # stored_at 起算——历史条目获得一个完整 TTL 周期，之后照常过期。
                        "stored_at": load_ts,
                    }
                )
            # LRU 上限同样约束启动加载：只保留最新的 MAX_ENTRIES 条（id 越大越新）。
            if len(entries) > MAX_ENTRIES:
                entries = entries[-MAX_ENTRIES:]
            self._entries = entries
            self._loaded = True
        except Exception as e:  # 表不存在 / DB 暂不可用 / 旧表缺列（升级迁移）
            msg = str(e)
            # 旧表缺少 tenant_id/session_id 列：语义缓存是可再生副产物，直接重建表
            # （顺带清空旧的无作用域条目，避免上线后跨会话泄漏），再降级为空索引。
            if "no such column" in msg or "tenant_id" in msg or "session_id" in msg:
                logger.warning(f"语义缓存表缺少作用域列，尝试重建表: {e}")
                try:
                    async with engine.begin() as conn:
                        await conn.run_sync(
                            lambda sync_conn: SemanticCacheRow.__table__.drop(
                                sync_conn, checkfirst=True
                            )
                        )
                        await conn.run_sync(SemanticCacheRow.metadata.create_all)
                    self._entries = []
                    self._loaded = True
                    return
                except Exception as e2:
                    logger.warning(f"语义缓存表重建失败（降级为空索引）: {e2}")
            logger.warning(f"语义缓存加载失败（降级为空索引）: {e}")
            self._entries = []
            self._loaded = True

    async def lookup(
        self, question: str, tenant_id: str = "default", session_id: str = ""
    ) -> Optional[dict]:
        """查缓存：在 (tenant_id, session_id) 作用域内返回最相似的命中项或 None。

        算法：
          1. embed_query 得 q_emb（已 L2 归一化）
          2. 遍历【同作用域】内存 entries，算 np.dot(q_emb, e["embedding"]) = 余弦相似度
          3. 取相似度最高的；若 ≥ 阈值则返回 {id, answer, sources, similarity, intent}

        B5 修复（缓存 key 加 session/tenant）：
          - 作用域硬过滤：tenant_id 或 session_id 不匹配的条目直接跳过。
          - 作用域规则（由 pipeline.stream_query 决定，见下）：
              · 首轮（无历史）：session_id="" → 租户内全局共享，保留 FAQ 复用收益
              · 多轮（有历史）：session_id=具体会话 → 仅本会话命中，答案可能含上下文
          - 这样「那运费怎么算」这类多轮追问不会把 A 的上下文答案泄漏给全新会话的 B。

        为什么只在 ≥ threshold 才命中？
          - BGE 归一化向量下，0.90 约等于「近义/同义」语义区间，
            低于此值说明问题可能真有差异，复用答案有答错风险，宁可走实时生成。
        为什么把 lookup 放在「意图分类 / 检索 / 生成」全部之前？
          - 命中即直接 replay 旧答案，连意图分类的 DeepSeek 调用都省了，
            这才是语义缓存真正的延迟/成本收益（首 token <50ms、零 LLM token）。
          - 缓存命中时复用写入时一并存下的 intent，前端事件流与实时路径一致。
        """
        await self._ensure_loaded()

        # ── TTL 过期清理（顺手做）──
        # lookup 是缓存的高频入口，在这里惰性清理即可，无需后台定时器。
        # 过期条目视为未命中并从内存索引删除（不碰 SQLite，理由见模块顶部说明）。
        now = time.time()
        if self._entries:
            fresh = [
                e for e in self._entries
                if now - e.get("stored_at", now) <= TTL_SECONDS
            ]
            if len(fresh) != len(self._entries):
                logger.debug(f"语义缓存 TTL 清理 {len(self._entries) - len(fresh)} 条过期条目")
                self._entries = fresh

        # embed_query 跑 BGE 模型推理（CPU 密集、~50-100ms），用 to_thread 丢到线程池，
        # 避免阻塞 asyncio event loop（否则并发请求会被这一个同步推理卡住）。
        q_emb = np.array(await asyncio.to_thread(embed_query, question), dtype=float)

        best_sim = -1.0
        best = None
        for e in self._entries:
            # 作用域硬过滤（B5）：租户或会话不匹配直接跳过，杜绝跨会话/跨租户泄漏
            if e.get("tenant_id") != tenant_id or e.get("session_id") != session_id:
                continue
            # 归一化向量 → 余弦相似度 = 点积
            sim = float(np.dot(q_emb, e["embedding"]))
            if sim > best_sim:
                best_sim = sim
                best = e

        if best is not None and best_sim >= self.threshold:
            # ── LRU：命中即移到列表尾部（尾部 = 最近使用，头部 = 最久未用）──
            # 注意：不能用 list.remove(best)——dict 相等比较会触碰 numpy 数组的
            # 模糊真值（ValueError），必须用身份（is）定位后按下标删除。
            for i, e in enumerate(self._entries):
                if e is best:
                    del self._entries[i]
                    self._entries.append(best)
                    break
            return {
                "id": best["id"],
                "answer": best["answer"],
                "sources": best["sources"],
                "similarity": best_sim,
                # 写入时一并存的意图（内存索引里有；从 DB 加载的历史条目无此字段则回退 None）
                "intent": best.get("intent"),
            }
        return None

    async def store(
        self,
        question: str,
        answer: str,
        sources: list = None,
        intent=None,
        tenant_id: str = "default",
        session_id: str = "",
    ):
        """写入一条缓存：先落 SQLite，再追加到内存索引。作用域见 lookup。

        只应在「安全答案」路径上调用（低风险实时生成 / 高风险忠实度校验通过后的答案），
        确保被缓存的答案本身正确，绝不复用未经验证的答案。
        intent 一并写入内存索引，使缓存命中时也能透出一致的事件流（无需再调 LLM 分类）。
        """
        await self._ensure_loaded()
        if sources is None:
            sources = []
        # 同 lookup：BGE 推理丢到线程池，避免阻塞 event loop。
        emb = await asyncio.to_thread(embed_query, question)
        if self.persist:
            row = SemanticCacheRow(
                query_text=question,
                # 512 维 float 存成 JSON 字符串（SQLite 无原生向量类型）
                query_embedding=json.dumps(emb, ensure_ascii=False),
                answer_text=answer,
                sources_json=json.dumps(sources, ensure_ascii=False),
                hit_count=0,
                tenant_id=tenant_id,
                session_id=session_id,
            )
            async with AsyncSession(engine) as session:
                session.add(row)
                await session.commit()
                # commit 后属性会被 SQLAlchemy 过期，refresh 重新读回拿到自增 id
                await session.refresh(row)
                entry_id = row.id
        else:
            # 内存模式：用负数自减 id 保证进程内唯一，不写 SQLite。
            entry_id = -len(self._entries) - 1

        # 追加到内存索引（尾部 = 最近使用），避免下次查询再读 DB
        self._entries.append(
            {
                "id": entry_id,
                "embedding": np.array(emb, dtype=float),
                "answer": answer,
                "sources": sources,
                "hit_count": 0,
                "intent": intent,
                "tenant_id": tenant_id,
                "session_id": session_id,
                # TTL 起算时间戳：lookup 时 now - stored_at > TTL_SECONDS 即过期
                "stored_at": time.time(),
            }
        )

        # ── LRU 淘汰：超上限时从头部（最久未使用）弹出 ──
        # 列表顺序即 LRU 顺序：store 追加到尾部、lookup 命中移到尾部，
        # 因此头部永远是「最久未被使用」的条目。只淘汰内存索引，不删 SQLite 行。
        while len(self._entries) > MAX_ENTRIES:
            evicted = self._entries.pop(0)
            logger.debug(f"语义缓存 LRU 淘汰条目 id={evicted.get('id')}")

    async def bump_hit(self, id: int):
        """命中后计数 +1（内存与 SQLite 双写）。

        用于统计缓存收益：total_hits 越高说明省下的 LLM 调用越多。
        persist=False（内存模式）时只更新内存计数，不碰 SQLite。
        """
        if self.persist:
            async with AsyncSession(engine) as session:
                row = await session.get(SemanticCacheRow, id)
                if row is None:
                    return
                row.hit_count += 1
                await session.commit()

        # 同步内存计数
        for e in self._entries:
            if e["id"] == id:
                e["hit_count"] += 1
                break

    async def stats(self) -> dict:
        """返回缓存统计：条目数与累计命中数。"""
        await self._ensure_loaded()
        return {
            "size": len(self._entries),
            "total_hits": sum(e["hit_count"] for e in self._entries),
        }

    async def clear(self):
        """清空缓存：删 SQLite 全表（persist=True）+ 清空内存索引。

        persist=False（内存模式）时只清内存，不碰 SQLite 文件。
        """
        if self.persist:
            async with AsyncSession(engine) as session:
                await session.execute(delete(SemanticCacheRow))
                await session.commit()
        self._entries = []
        # 清空后视为已加载（空表），下次 lookup 不再触发全表读取
        self._loaded = True


# ── 全局单例 ─────────────────────────────────────────────
# 与 pipeline.py 的 get_pipeline() 同款写法：模块级懒加载，全局唯一。
_cache: Optional[SemanticCache] = None


def get_cache() -> SemanticCache:
    """获取语义缓存单例。"""
    global _cache
    if _cache is None:
        _cache = SemanticCache()
    return _cache
