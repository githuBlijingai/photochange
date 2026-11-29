"""线程数配置的回归测试。

这条曾经踩过：磨皮模块自己用 os.cpu_count()（逻辑核）设线程，超分用物理核，
谁后加载谁覆盖。4C8T 的机器上会变成 8 线程抢缓存。
"""

from __future__ import annotations

import os
import unittest

from whiten_worker import hardware


class HardwareTest(unittest.TestCase):
    def test_physical_cores_is_sane(self) -> None:
        cores = hardware.physical_cores()
        self.assertGreaterEqual(cores, 1)
        self.assertLessEqual(cores, os.cpu_count() or 1, "物理核不该超过逻辑核")

    def test_configure_is_idempotent(self) -> None:
        first = hardware.configure_torch_threads()
        second = hardware.configure_torch_threads()
        self.assertEqual(first, second)

    def test_torch_gets_the_configured_value(self) -> None:
        try:
            import torch
        except ImportError:
            self.skipTest("没有 torch")
        cores = hardware.configure_torch_threads()
        self.assertEqual(torch.get_num_threads(), cores)

    def test_no_module_guesses_half_the_cores(self) -> None:
        """守住"不要再出现 cpu_count()//2 这种猜法"。"""
        from pathlib import Path

        root = Path(__file__).resolve().parent.parent / "whiten_worker"
        offenders = []
        for path in root.rglob("*.py"):
            if path.name == "hardware.py":
                continue
            text = path.read_text(encoding="utf-8")
            if "cpu_count() // 2" in text or "cpu_count()//2" in text:
                offenders.append(str(path.relative_to(root)))
        self.assertEqual(offenders, [], f"这些文件还在猜线程数：{offenders}")


if __name__ == "__main__":
    unittest.main()
