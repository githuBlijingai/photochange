"""常驻池的门禁逻辑测试。

池的行为是纯逻辑，不需要 torch，也不需要真权重：loader 用假的，时钟用手调的。
"""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from whiten_worker.models.pool import COLD, HOT, Pool
from whiten_worker.protocol import WorkerError
from whiten_worker.registry import ModelSpec


class FakeClock:
    def __init__(self) -> None:
        self.now = 1000.0

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


def make_pool(specs: list[ModelSpec], **kwargs) -> tuple[Pool, FakeClock]:
    clock = FakeClock()
    loaded: list[str] = []

    def loader(spec: ModelSpec):
        loaded.append(spec.name)
        return {"name": spec.name, "loaded": loaded}

    pool = Pool(specs={s.name: s for s in specs}, loader=loader, clock=clock, **kwargs)
    return pool, clock


def specs(*pairs) -> list[ModelSpec]:
    return [ModelSpec(name, size, base) for name, size, base in pairs]


class PoolTest(unittest.TestCase):
    def test_load_then_hit(self) -> None:
        pool, _ = make_pool(specs(("a", 100, 1.0)))
        pool.ensure("a")
        self.assertTrue(pool.is_hot("a"))
        pool.ensure("a")
        status = pool.status()
        self.assertEqual(status["stats"]["loads"], 1)
        self.assertEqual(status["stats"]["hits"], 1)

    def test_unknown_model(self) -> None:
        pool, _ = make_pool(specs(("a", 100, 1.0)))
        with self.assertRaises(WorkerError) as ctx:
            pool.ensure("nope")
        self.assertEqual(ctx.exception.code, "unknown_model")

    def test_budget_evicts_lowest_score(self) -> None:
        pool, clock = make_pool(
            specs(("big", 3000, 1.0), ("small", 2000, 0.0)),
            budget_mb=4096,
            min_residency_seconds=0,
        )
        pool.ensure("big")
        clock.advance(1)
        pool.ensure("small")
        self.assertFalse(pool.is_hot("big"), "预算不够时应淘汰 big")
        self.assertTrue(pool.is_hot("small"))
        self.assertEqual(pool.status()["stats"]["evictions"], 1)

    def test_pinned_is_never_evicted(self) -> None:
        pool, clock = make_pool(
            specs(("core", 3000, 0.0), ("other", 2000, 1.0)),
            budget_mb=4096,
            min_residency_seconds=0,
        )
        pool.ensure("core")
        pool.pin("core", True)
        with self.assertRaises(WorkerError) as ctx:
            pool.ensure("other")
        self.assertEqual(ctx.exception.code, "budget_exhausted")
        self.assertTrue(pool.is_hot("core"))

    def test_min_residency_blocks_eviction(self) -> None:
        pool, clock = make_pool(
            specs(("a", 3000, 1.0), ("b", 2000, 1.0)),
            budget_mb=4096,
            min_residency_seconds=180,
        )
        pool.ensure("a")
        clock.advance(10)  # 还没过最短驻留
        with self.assertRaises(WorkerError) as ctx:
            pool.ensure("b")
        self.assertEqual(ctx.exception.code, "budget_exhausted")

        clock.advance(200)  # 过驻留期了
        pool.ensure("b")
        self.assertFalse(pool.is_hot("a"))

    def test_ttl_unloads_idle(self) -> None:
        pool, clock = make_pool(specs(("a", 100, 1.0)), ttl_seconds=900)
        pool.ensure("a")
        clock.advance(500)
        self.assertEqual(pool.poll_ttl(), [])
        clock.advance(500)
        self.assertEqual(pool.poll_ttl(), ["a"])
        self.assertFalse(pool.is_hot("a"))

    def test_ttl_skips_pinned(self) -> None:
        pool, clock = make_pool(specs(("arc", 13, 0.6)), ttl_seconds=10)
        pool.ensure("arc")
        pool.pin("arc", True)
        clock.advance(10_000)
        self.assertEqual(pool.poll_ttl(), [])

    def test_max_resident(self) -> None:
        pool, clock = make_pool(
            specs(*[(f"m{i}", 10, 1.0) for i in range(5)]),
            budget_mb=4096,
            max_resident=2,
            min_residency_seconds=0,
        )
        for i in range(2):
            pool.ensure(f"m{i}")
            clock.advance(1)
        pool.ensure("m2")
        self.assertEqual(len(pool.hot_names()), 2)

    def test_release(self) -> None:
        pool, _ = make_pool(specs(("a", 100, 1.0)))
        pool.ensure("a")
        self.assertTrue(pool.release("a"))
        self.assertFalse(pool.is_hot("a"))
        self.assertFalse(pool.release("a"))

    # ---------- 卸载只清 handle，条目与统计必须留下 ----------

    def test_release_keeps_entry_and_counts(self) -> None:
        pool, _ = make_pool(specs(("a", 100, 1.0)))
        pool.ensure("a")
        pool.ensure("a")
        pool.ensure("a")
        self.assertTrue(pool.release("a"))

        entry = pool.get("a")
        self.assertIsNotNone(entry, "卸载后条目必须还在，统计不能跟着消失")
        self.assertEqual(entry.state, COLD)
        self.assertIsNone(entry.handle)
        self.assertEqual(entry.uses, 3)
        self.assertEqual(pool.used_mb(), 0, "权重没释放干净")

    def test_ttl_unload_keeps_counts(self) -> None:
        pool, clock = make_pool(specs(("a", 100, 1.0)), ttl_seconds=900)
        pool.ensure("a")
        pool.ensure("a")
        clock.advance(901)
        self.assertEqual(pool.poll_ttl(), ["a"])

        entry = pool.get("a")
        self.assertEqual(entry.state, COLD)
        self.assertIsNone(entry.handle)
        self.assertEqual(entry.uses, 2)
        self.assertEqual(pool.status()["stats"]["ttl_unloads"], 1)

    def test_eviction_keeps_counts(self) -> None:
        pool, clock = make_pool(
            specs(("big", 3000, 1.0), ("small", 2000, 0.0)),
            budget_mb=4096,
            min_residency_seconds=0,
        )
        pool.ensure("big")
        pool.ensure("big")
        clock.advance(1)
        pool.ensure("small")  # 预算不够，淘汰 low score 的 big

        entry = pool.get("big")
        self.assertIsNotNone(entry, "淘汰后条目必须还在")
        self.assertEqual(entry.state, COLD)
        self.assertIsNone(entry.handle)
        self.assertEqual(entry.uses, 2)
        self.assertEqual(pool.used_mb(), 2000)

    def test_reload_continues_counts(self) -> None:
        pool, _ = make_pool(specs(("a", 100, 1.0)))
        pool.ensure("a")
        pool.ensure("a")
        pool.release("a")
        reused = pool.ensure("a")
        self.assertEqual(reused.uses, 3, "重新加载不能把历史次数清零")
        self.assertEqual(pool.status()["stats"]["loads"], 2)

    def test_load_failure_keeps_counts(self) -> None:
        def bad_loader(spec):
            raise RuntimeError("权重文件缺失")

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "usage.json"
            path.write_text(json.dumps({"a": {"uses_7d": 7, "uses": 9}}), encoding="utf-8")
            clock = FakeClock()
            pool = Pool(
                specs={"a": ModelSpec("a", 100, 1.0)},
                loader=bad_loader,
                clock=clock,
                usage_path=path,
            )
            with self.assertRaises(WorkerError) as ctx:
                pool.ensure("a")
            self.assertEqual(ctx.exception.code, "load_failed")
            entry = pool.get("a")
            self.assertIsNotNone(entry, "加载失败也不能丢掉历史计数")
            self.assertEqual(entry.state, COLD)
            self.assertIsNone(entry.handle)
            self.assertEqual(entry.uses, 9)
            self.assertFalse(pool.is_hot("a"))

    def test_usage_persisted_but_not_hot(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "usage.json"
            path.write_text(json.dumps({"a": {"uses_7d": 7, "uses": 9}}), encoding="utf-8")
            pool, _ = make_pool(specs(("a", 100, 1.0)), usage_path=path)
            # 恢复的是计数，不是"已加载"
            entry = pool.get("a")
            self.assertIsNotNone(entry)
            self.assertEqual(entry.state, COLD)
            self.assertEqual(entry.uses_7d, 7)
            self.assertEqual(entry.uses, 9, "总次数也要恢复")
            self.assertEqual(pool.used_mb(), 0)

            pool.ensure("a")
            saved = json.loads(path.read_text(encoding="utf-8"))
            self.assertEqual(saved["a"]["uses_7d"], 8)

    def test_warmup_plan_is_score_ranked(self) -> None:
        pool, _ = make_pool(
            specs(
                ("sr", 180, 1.0),
                ("retouch", 200, 1.0),
                ("face", 60, 0.6),
                ("dino", 690, 0.0),
                ("gpen", 1070, 0.0),
            )
        )
        plan = pool.warmup_plan(3)
        self.assertEqual(set(plan), {"sr", "retouch", "face"})
        self.assertNotIn("dino", plan, "懒加载模型不参与预热")
        self.assertNotIn("gpen", plan)

    def test_warmup_plan_follows_usage(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "usage.json"
            # face 被用了 20 次：7 天频率项拉满，应排到最前
            path.write_text(json.dumps({"face": {"uses_7d": 20, "uses": 40}}), encoding="utf-8")
            pool, _ = make_pool(
                specs(("sr", 180, 1.0), ("retouch", 200, 1.0), ("face", 60, 0.6)),
                usage_path=path,
            )
            self.assertEqual(pool.warmup_plan(1), ["face"])

    def test_warmup_plan_respects_count_and_empty(self) -> None:
        pool, _ = make_pool(specs(("dino", 690, 0.0)))
        self.assertEqual(pool.warmup_plan(3), [], "没有可预热的模型时返回空")
        pool2, _ = make_pool(specs(*[(f"m{i}", 10, 1.0) for i in range(5)]))
        self.assertEqual(len(pool2.warmup_plan(2)), 2)

    def test_single_flight_reentry_is_detected(self) -> None:
        holder: dict = {}

        def loader(spec):
            # 模拟同一模型并发加载：加载过程中再次 ensure 必须被挡住（single-flight）
            try:
                holder["pool"].ensure(spec.name)
            except WorkerError as exc:
                holder["code"] = exc.code
            return {"name": spec.name}

        pool = Pool(
            specs={"a": ModelSpec("a", 100, 1.0)},
            loader=loader,
            clock=FakeClock(),
        )
        holder["pool"] = pool
        self.assertEqual(pool.ensure("a").state, HOT)
        self.assertEqual(holder["code"], "pool_reentry", "同模型并发加载必须只触发一次")
        self.assertTrue(pool.is_hot("a"))

    def test_status_shape(self) -> None:
        pool, _ = make_pool(specs(("a", 100, 1.0), ("b", 50, 0.0)))
        pool.ensure("a")
        status = pool.status()
        for key in ("budget_mb", "used_mb", "max_resident", "ttl_seconds", "hot", "stats", "models"):
            self.assertIn(key, status)
        states = {m["name"]: m["state"] for m in status["models"]}
        self.assertEqual(states["a"], HOT)
        self.assertEqual(states["b"], COLD)
        # hot 排前面
        self.assertEqual(status["models"][0]["name"], "a")


if __name__ == "__main__":
    unittest.main()
