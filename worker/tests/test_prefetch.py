"""权重预下载表的验收测试（不联网）。

真下载依赖网络与 600MB 磁盘，放到 whiten-setup prefetch 的人工冒烟里；
这里只盯表本身与"缺什么/大小不对"的判断。
"""

from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path

from whiten_worker import prefetch

ROOT = Path(__file__).resolve().parents[2]


class TableTest(unittest.TestCase):
    def test_names_are_unique(self) -> None:
        names = [w.name for w in prefetch.WEIGHTS + prefetch.GROUND_WEIGHTS]
        self.assertEqual(len(names), len(set(names)))

    def test_external_weights_have_url_and_hash(self) -> None:
        for weight in prefetch.WEIGHTS:
            if weight.url:
                self.assertTrue(weight.url.startswith("http"), weight.name)
                self.assertEqual(len(weight.sha256 or ""), 64, weight.name)
                self.assertGreater(weight.size, 0, weight.name)

    def test_bundled_weights_exist_in_repo(self) -> None:
        for name in ("retouch", "facemesh", "yunet", "face_parsing", "arcface"):
            weight = next(w for w in prefetch.WEIGHTS if w.name == name)
            self.assertEqual(prefetch.status_of(weight, ROOT), "ok", name)

    def test_missing_and_size_mismatch(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            weight = next(w for w in prefetch.WEIGHTS if w.name == "gpen")
            self.assertEqual(prefetch.status_of(weight, root), "missing")
            target = root / weight.path
            target.parent.mkdir(parents=True)
            target.write_bytes(b"x")
            self.assertEqual(prefetch.status_of(weight, root), "size_mismatch")

    def test_hf_cache_is_detected(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            weight = next(w for w in prefetch.WEIGHTS if w.name == "sr_swin2sr")
            self.assertEqual(prefetch.status_of(weight, root), "missing")
            snapshot = (
                root
                / "models"
                / "hf"
                / "hub"
                / "models--caidas--swin2SR-realworld-sr-x4-64-bsrgan-psnr"
                / "snapshots"
                / "abc"
            )
            snapshot.mkdir(parents=True)
            (snapshot / "pytorch_model.bin").write_bytes(b"x")
            self.assertEqual(prefetch.status_of(weight, root), "ok")


class CheckModeTest(unittest.TestCase):
    def test_check_returns_nonzero_when_required_missing(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            code = prefetch.main(["--root", tmp, "--check", "--only", "gpen"])
        self.assertEqual(code, 1)

    def test_check_returns_nonzero_when_hf_missing(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            code = prefetch.main(["--root", tmp, "--check", "--only", "sr_swin2sr"])
        self.assertEqual(code, 1)

    def test_unknown_only_is_rejected(self) -> None:
        with self.assertRaises(SystemExit):
            prefetch.main(["--root", str(ROOT), "--check", "--only", "nope"])

    def test_human_size(self) -> None:
        self.assertEqual(prefetch._human(512), "512B")
        self.assertEqual(prefetch._human(1024 * 1024), "1.0MB")


if __name__ == "__main__":
    unittest.main()
