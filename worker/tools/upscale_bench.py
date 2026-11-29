"""超分验收/基准脚本。

用法：
    HF_HOME=models/hf python -m tools.upscale_bench --input path.png --target 2048

输出：尺寸、耗时分段、峰值内存、接缝检查结果。Windows / Linux 都能直接跑，
不依赖 shell 特性（PLAN 约定的"无脚本胶水"，这里是 Python 工具，不是编排）。
"""

from __future__ import annotations

import argparse
import json
import os
import resource
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from whiten_worker import imageio, qc  # noqa: E402
from whiten_worker.models import sr_swin2sr  # noqa: E402


def peak_mb() -> float | None:
    try:
        usage = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    except Exception:
        return None
    if sys.platform == "darwin":
        return round(usage / 1024 / 1024, 1)
    return round(usage / 1024, 1)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", default=None)
    parser.add_argument("--target", type=int, default=2048)
    parser.add_argument("--tile", type=int, default=sr_swin2sr.DEFAULT_TILE)
    parser.add_argument("--overlap", type=int, default=sr_swin2sr.DEFAULT_OVERLAP)
    parser.add_argument("--skip-seam", action="store_true")
    args = parser.parse_args()

    started = time.monotonic()
    handle = sr_swin2sr.load(None)
    load_sec = time.monotonic() - started

    src = imageio.imread(args.input)
    started = time.monotonic()
    result = sr_swin2sr.upscale(
        handle,
        src,
        target_long_side=args.target,
        tile=args.tile,
        overlap=args.overlap,
    )
    infer_sec = time.monotonic() - started

    out = args.output or os.path.splitext(args.input)[0] + f"_{result['width']}.png"
    imageio.imwrite(out, result["image"])

    report = {
        "input": args.input,
        "output": out,
        "size": [result["width"], result["height"]],
        "input_size": [result["input_width"], result["input_height"]],
        "pre_scale": result["pre_scale"],
        "tiles": [len(result["tiles"]["xs"]), len(result["tiles"]["ys"])],
        "load_seconds": round(load_sec, 1),
        "upscale_seconds": round(infer_sec, 1),
        "peak_memory_mb": peak_mb(),
        "threads": sr_swin2sr.physical_cores(),
    }

    if not args.skip_seam:
        seam = qc.check_seam(result["image"], result["tiles"])
        report["seam"] = {"status": seam["status"], "value": seam["value"]}

    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
