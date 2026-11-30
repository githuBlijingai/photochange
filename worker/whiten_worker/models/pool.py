"""模型常驻池。

三类状态分清（PLAN 7.1）：会话上下文在 Rust，权重在本进程，请求队列在 Rust。
这里只管权重：加载、淘汰、TTL 降级、用量统计。

CPU 全局并发为 1，worker 是单线程主循环，所以池不需要锁；Rust 侧已经串行化。
"""

from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

from ..protocol import log
from ..registry import ModelSpec

HOT = "hot"
LOADING = "loading"
COLD = "cold"


@dataclass
class Entry:
    name: str
    size_mb: int
    # 默认冷：从 usage.json 恢复的条目只有计数，权重并没有加载。
    state: str = COLD
    loaded_at: float = 0.0
    last_used: float = 0.0
    uses: int = 0
    uses_7d: int = 0
    handle: Any = None


@dataclass
class PoolStats:
    hits: int = 0
    misses: int = 0
    evictions: int = 0
    loads: int = 0
    ttl_unloads: int = 0
    load_seconds: float = 0.0


Loader = Callable[[ModelSpec], Any]


class Pool:
    def __init__(
        self,
        *,
        specs: dict[str, ModelSpec],
        loader: Loader,
        budget_mb: int = 4096,
        max_resident: int = 6,
        ttl_seconds: int = 900,
        min_residency_seconds: int = 180,
        clock: Callable[[], float] = time.monotonic,
        usage_path: Path | None = None,
    ):
        self._specs = dict(specs)
        self._loader = loader
        self.budget_mb = budget_mb
        self.max_resident = max_resident
        self.ttl_seconds = ttl_seconds
        self.min_residency_seconds = min_residency_seconds
        self._clock = clock
        self._entries: dict[str, Entry] = {}
        self._pinned: set[str] = {name for name, s in specs.items() if s.pinned}
        self._stage_weight: dict[str, float] = {name: s.base_score for name, s in specs.items()}
        self._stats = PoolStats()
        self._usage_path = usage_path
        if usage_path is not None:
            self._load_usage()

    # ---------- 查询 ----------

    def used_mb(self) -> int:
        return sum(e.size_mb for e in self._entries.values() if e.state == HOT)

    def hot_names(self) -> list[str]:
        return [e.name for e in self._entries.values() if e.state == HOT]

    def get(self, name: str) -> Entry | None:
        return self._entries.get(name)

    def is_hot(self, name: str) -> bool:
        e = self._entries.get(name)
        return e is not None and e.state == HOT

    # ---------- 加载 / 释放 ----------

    def ensure(self, name: str) -> Entry:
        spec = self._spec(name)
        now = self._clock()

        entry = self._entries.get(name)
        if entry is not None and entry.state == HOT:
            self._stats.hits += 1
            entry.last_used = now
            entry.uses += 1
            entry.uses_7d += 1
            self._save_usage()
            return entry

        if entry is not None and entry.state == LOADING:
            # 单线程主循环下不该出现；真出现就是自己重入了。
            from ..protocol import WorkerError

            raise WorkerError("pool_reentry", f"模型 {name} 正在加载中，检测到重入调用")

        self._stats.misses += 1
        self.poll_ttl()
        self._make_room(spec.size_mb, name)

        # 冷条目里保留着历史计数（包括从 usage.json 恢复的），重新加载不能清零，
        # 所以原地复用条目，不 pop 重建。
        entry = self._entries.get(name)
        if entry is None:
            entry = Entry(name=name, size_mb=spec.size_mb)
            self._entries[name] = entry
        entry.size_mb = spec.size_mb
        entry.state = LOADING
        entry.loaded_at = now
        entry.last_used = now
        entry.handle = None
        started = time.monotonic()
        try:
            entry.handle = self._loader(spec)
        except Exception as exc:  # 加载失败不能把池带崩，也不能丢历史计数
            entry.state = COLD
            entry.loaded_at = 0.0
            entry.handle = None
            from ..protocol import WorkerError

            raise WorkerError("load_failed", f"模型 {name} 加载失败：{exc}") from exc
        finally:
            self._stats.load_seconds += time.monotonic() - started

        entry.state = HOT
        entry.uses += 1
        entry.uses_7d += 1
        self._stats.loads += 1
        log(f"模型 {name} 已加载（{spec.size_mb}MB，池占用 {self.used_mb()}MB）")
        self._save_usage()
        return entry

    def _unload(self, name: str) -> bool:
        """释放权重但**保留条目与统计**：只清 handle、状态转 COLD。

        历史使用次数是评分和"要不要预热"的依据（阶段 9）。如果卸载时把条目 pop 掉，
        一个用过 100 次、闲置被降级的模型，下次加载会从 1 重新计数，评分永远上不去。
        """
        entry = self._entries.get(name)
        if entry is None or entry.state != HOT:
            return False
        entry.handle = None
        entry.state = COLD
        entry.loaded_at = 0.0
        return True

    def release(self, name: str) -> bool:
        if not self._unload(name):
            return False
        log(f"模型 {name} 已卸载（计数保留）")
        return True

    def touch(self, name: str) -> None:
        entry = self._entries.get(name)
        if entry is not None and entry.state == HOT:
            entry.last_used = self._clock()
            entry.uses += 1
            entry.uses_7d += 1

    def pin(self, name: str, pinned: bool = True) -> list[str]:
        self._spec(name)
        if pinned:
            self._pinned.add(name)
        else:
            self._pinned.discard(name)
        return sorted(self._pinned)

    # ---------- TTL ----------

    def poll_ttl(self) -> list[str]:
        now = self._clock()
        unloaded: list[str] = []
        for name in list(self._entries):
            e = self._entries[name]
            if e.state != HOT or name in self._pinned:
                continue
            if now - e.last_used >= self.ttl_seconds:
                if self._unload(name):
                    self._stats.ttl_unloads += 1
                    unloaded.append(name)
        if unloaded:
            log(f"TTL 到期卸载：{', '.join(unloaded)}")
        return unloaded

    # ---------- 评分与淘汰 ----------

    def score(self, entry: Entry) -> float:
        """0.45 最近使用 + 0.35 近 7 天频率 + 0.15 阶段权重 + 0.05 置顶。"""
        now = self._clock()
        idle = max(0.0, now - entry.last_used)
        recency = 1.0 / (1.0 + idle / 600.0)
        freq = min(1.0, entry.uses_7d / 20.0)
        stage = self._stage_weight.get(entry.name, 0.0)
        pin = 1.0 if entry.name in self._pinned else 0.0
        return 0.45 * recency + 0.35 * freq + 0.15 * stage + 0.05 * pin

    def _evictable(self) -> list[Entry]:
        now = self._clock()
        return [
            e
            for e in self._entries.values()
            if e.state == HOT
            and e.name not in self._pinned
            and now - e.loaded_at >= self.min_residency_seconds
        ]

    def _evict_one(self, *, allow_fresh: bool = False) -> bool:
        candidates = self._evictable()
        if not candidates and allow_fresh:
            # 常驻数量硬上限时，允许突破最短驻留（新模型等着进）
            candidates = [
                e for e in self._entries.values() if e.state == HOT and e.name not in self._pinned
            ]
        if not candidates:
            return False
        victim = min(candidates, key=self.score)
        score_before = self.score(victim)
        self._unload(victim.name)
        self._stats.evictions += 1
        log(f"预算/槽位不足，淘汰 {victim.name}（score={score_before:.3f}，现占用 {self.used_mb()}MB）")
        return True

    def _make_room(self, need_mb: int, incoming: str) -> None:
        from ..protocol import WorkerError

        while self.used_mb() + need_mb > self.budget_mb:
            if not self._evict_one():
                raise WorkerError(
                    "budget_exhausted",
                    f"载入 {incoming} 需要 {need_mb}MB，预算 {self.budget_mb}MB 内没有可淘汰的模型",
                    "把 WHITEN_POOL_BUDGET_MB 调大，或先 release 一个模型",
                )
        hot_after = [e for e in self._entries.values() if e.state == HOT]
        if len(hot_after) + 1 > self.max_resident:
            if not self._evict_one(allow_fresh=True):
                raise WorkerError(
                    "resident_limit",
                    f"常驻模型数上限 {self.max_resident} 已满且无法淘汰",
                    "调大 WHITEN_POOL_MAX_RESIDENT，或 unpin 一个模型",
                )

    def warmup_plan(self, count: int = 3) -> list[str]:
        """按当前评分挑出该预热的模型（PLAN 7.2：分数前 3）。

        - 基础分为 0 的懒加载模型（GroundingDINO / SlimSAM / GPEN）不参与预热；
        - 从未用过的模型也能凭阶段基础分入选，用过的按 7 天频率往前排；
        - 同分时用 7 天次数、再按名字定序，保证每次启动的选择可复现。
        """
        candidates: list[Entry] = []
        for name, spec in self._specs.items():
            if spec.base_score <= 0:
                continue
            entry = self._entries.get(name)
            if entry is None:
                # 没历史记录的模型也要能参与排名：临时造一个冷条目算分，不写进池。
                entry = Entry(name=name, size_mb=spec.size_mb, state=COLD)
            candidates.append(entry)
        candidates.sort(key=lambda e: (-self.score(e), -e.uses_7d, e.name))
        return [e.name for e in candidates[: max(0, count)]]

    def _spec(self, name: str) -> ModelSpec:
        from ..protocol import WorkerError

        try:
            return self._specs[name]
        except KeyError:
            raise WorkerError("unknown_model", f"未知模型：{name}", "见 registry.MODEL_SPECS") from None

    # ---------- 状态 ----------

    def status(self) -> dict[str, Any]:
        now = self._clock()
        models = []
        for name, spec in self._specs.items():
            e = self._entries.get(name)
            if e is None:
                models.append(
                    {
                        "name": name,
                        "state": COLD,
                        "size_mb": spec.size_mb,
                        "pinned": name in self._pinned,
                        "score": 0.0,
                        "idle_seconds": None,
                        "uses": 0,
                    }
                )
            else:
                models.append(
                    {
                        "name": name,
                        "state": e.state,
                        "size_mb": e.size_mb,
                        "pinned": name in self._pinned,
                        "score": round(self.score(e), 4),
                        # 冷的条目没有"闲置时长"可谈：上次使用到现在的间隔没有意义。
                        "idle_seconds": None
                        if e.state != HOT
                        else round(now - e.last_used, 1),
                        "uses": e.uses,
                    }
                )
        models.sort(key=lambda m: (m["state"] != HOT, -m["score"]))
        return {
            "budget_mb": self.budget_mb,
            "used_mb": self.used_mb(),
            "max_resident": self.max_resident,
            "ttl_seconds": self.ttl_seconds,
            "hot": self.hot_names(),
            "stats": {
                "hits": self._stats.hits,
                "misses": self._stats.misses,
                "evictions": self._stats.evictions,
                "loads": self._stats.loads,
                "ttl_unloads": self._stats.ttl_unloads,
                "load_seconds": round(self._stats.load_seconds, 3),
            },
            "models": models,
        }

    # ---------- 用量持久化 ----------

    def _load_usage(self) -> None:
        path = self._usage_path
        if path is None or not path.exists():
            return
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except Exception as exc:  # 坏文件不能让 worker 起不来
            log(f"usage.json 读取失败，忽略：{exc}")
            return
        for name, item in data.items():
            if not isinstance(item, dict):
                continue
            uses = int(item.get("uses_7d", 0) or 0)
            total = int(item.get("uses", 0) or 0)
            self._entries.setdefault(
                name,
                Entry(
                    name=name,
                    size_mb=self._specs[name].size_mb if name in self._specs else 0,
                    state=COLD,
                ),
            )
            # 只恢复计数，不恢复"已加载"状态：重启后权重一定是冷的。
            self._entries[name].uses_7d = uses
            self._entries[name].uses = total

    def _save_usage(self) -> None:
        path = self._usage_path
        if path is None:
            return
        payload = {
            name: {"uses_7d": e.uses_7d, "uses": e.uses}
            for name, e in self._entries.items()
        }
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = path.with_suffix(".json.tmp")
            tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
            os.replace(tmp, path)
        except Exception as exc:
            log(f"usage.json 写入失败（不影响主流程）：{exc}")
