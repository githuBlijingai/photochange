"""硬件相关的小工具：物理核数、torch 线程数。

为什么要单独一个模块：磨皮和超分各自设线程，谁后加载谁覆盖，最后用哪个数说不清。
统一在这里算一次，worker 启动时调 `configure_torch_threads()`。

为什么不用 `os.cpu_count() // 2` 猜：这个公式只在"4C8T"这种机器上碰巧对；
6C12T 会被算成 6（碰巧对），但 8C16T 算成 8（对），4C4T 算成 2（错一半），
2C4T 算成 1（错）。**猜不如问**：有 psutil 就用 psutil，Linux 还能读
/proc/cpuinfo，实在拿不到才退回逻辑核。
"""

from __future__ import annotations

import os
from pathlib import Path


def physical_cores() -> int:
    """物理核数；拿不到精确值时才退回逻辑核（并在日志里说明）。"""
    try:
        import psutil

        cores = psutil.cpu_count(logical=False)
        if cores:
            return int(cores)
    except Exception:
        pass

    # Linux：/proc/cpuinfo 里 (physical id, core id) 去重
    proc = Path("/proc/cpuinfo")
    if proc.exists():
        try:
            seen: set[tuple[str, str]] = set()
            physical = "0"
            for line in proc.read_text(encoding="utf-8", errors="ignore").splitlines():
                if line.startswith("physical id"):
                    physical = line.split(":", 1)[1].strip()
                elif line.startswith("core id"):
                    seen.add((physical, line.split(":", 1)[1].strip()))
            if seen:
                return len(seen)
        except OSError:
            pass

    return max(1, os.cpu_count() or 1)


def configure_torch_threads() -> int:
    """给 torch 设线程数并返回设置值。重复调用是幂等的。"""
    cores = physical_cores()
    try:
        import torch

        # 超线程对卷积类推理通常没帮助，反而抢缓存
        torch.set_num_threads(cores)
        try:
            torch.set_num_interop_threads(max(1, min(2, cores)))
        except RuntimeError:
            # 已经被设置过会报错，忽略即可
            pass
    except ImportError:
        pass
    return cores
