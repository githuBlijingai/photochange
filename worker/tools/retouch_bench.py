"""磨皮基准/验收脚本。

用法：
    WHITEN_MODELS_DIR=models python -m tools.retouch_bench --input a.png --bbox 100,100,300,300 --degree 0.7

输出：尺寸、耗时、ROI 外改动像素数、细节保留比例、覆盖率。Windows / Linux 通用。
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from whiten_worker import imageio, metrics  # noqa: E402
from whiten_worker.models import retouch as retouch_model  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", default=None)
    parser.add_argument("--bbox", default=None, help="x1,y1,x2,y2；不给就用画面正中 60%")
    parser.add_argument("--degree", type=float, default=retouch_model.DEFAULT_DEGREE)
    parser.add_argument("--detect", action="store_true", help="用 Haar 检测人脸")
    args = parser.parse_args()

    src = imageio.imread(args.input)

    if args.bbox:
        x1, y1, x2, y2 = [int(v) for v in args.bbox.split(",")]
        faces = [{"bbox": [x1, y1, x2 - x1, y2 - y1], "score": 1.0}]
    elif args.detect:
        from whiten_worker import faces as face_detect

        faces = face_detect.detect(src)
        if not faces:
            print(json.dumps({"error": "no_face"}, ensure_ascii=False))
            return 2
    else:
        h, w = src.shape[:2]
        size = int(min(h, w) * 0.6)
        faces = [{"bbox": [w // 2 - size // 2, h // 2 - size // 2, size, size], "score": 1.0}]

    handle = retouch_model.load(None)
    started = time.monotonic()
    result = retouch_model.retouch(handle, src, faces, degree=args.degree)
    elapsed = time.monotonic() - started

    out = result["image"]
    roi_mask = np.zeros(src.shape[:2], bool)
    for x, y, w, h in result["regions"]:
        roi_mask[y : y + h, x : x + w] = True

    changed = (np.abs(out.astype(np.int16) - src.astype(np.int16)).max(axis=2) > 0) & ~roi_mask

    def detail(img: np.ndarray) -> float:
        return metrics.laplacian_var(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY))

    before, after = detail(src), detail(out)
    report = {
        "size": [result["width"], result["height"]],
        "size_unchanged": src.shape == out.shape,
        "degree": result["degree"],
        "mask_coverage": result["mask_coverage"],
        "outside_changed_px": int(changed.sum()),
        "detail_ratio": round(after / max(before, 1e-6), 4),
        "seconds": round(elapsed, 2),
    }

    if args.output:
        imageio.imwrite(args.output, out)
        report["output"] = args.output

    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
