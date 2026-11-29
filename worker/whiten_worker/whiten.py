"""美白算子：肤色区提亮 + 轻微降饱和 + 光源估计。

只做算法，不负责建掩膜、不读写文件——肤色/五官掩膜在 `ops.py` 里统一生成，
这样 `region=skin` 和 `/whiten` 端点不会各写一套肤色检测。

关键取舍（详见 docs/08-whiten-ops.md）：

- 提亮用 gamma 曲线 `t' = t^gamma`，锚定 0 与 100，高光不推爆；
- 高频细节单独保留，避免提亮把毛孔/噪点一起放大；
- 暖光/混合光自动降强度：肤色本身就暖，所以主判据是高光白片的 r/b 比；
- 默认强度 0.35、满强度降饱和 20%（0.35 时正好保留 93%）。
"""

from __future__ import annotations

from typing import Any

import cv2
import numpy as np

from .imageio import from_lab_float, to_lab_float

DEFAULT_WHITEN_STRENGTH = 0.35
# 满强度时色度保留 0.80；0.35 强度对应 0.93（降饱和 7%）。
WHITEN_DESAT_AT_FULL = 0.20
# 满强度 gamma=0.75；0.35 强度约 0.9125。
WHITEN_GAMMA_AT_FULL = 0.25
# 暖光下最强把有效强度压到 60%。
LIGHT_MIN_FACTOR = 0.60
# 高光白片 r/b 超过它视为偏暖；典型正脸样片在 1.18~1.25。
WARM_HIGHLIGHT_RATIO = 1.32
# 四象限肤色暖度极差超过它视为混合光。
MIXED_SPREAD = 0.22


def _region_mean(img: np.ndarray, mask: np.ndarray) -> tuple[float, float, float] | None:
    if not mask.any():
        return None
    b, g, r = [float(img[..., i][mask].mean()) for i in range(3)]
    return b, g, r


def _warmth(bgr: tuple[float, float, float]) -> float:
    b, _g, r = bgr
    return (r - b) / (r + b + 1e-6)


def estimate_light(img: np.ndarray, mask: np.ndarray) -> dict[str, Any]:
    """gray-world + 高光白片，估"偏暖 / 偏冷 / 混合光"，并给强度折扣。

    只统计 mask 内的肤色；高光白片用来区分"肤色暖"和"灯光暖"。
    """
    selected = mask > 0.5
    mean = _region_mean(img, selected)
    if mean is None:
        return {
            "cast": "unknown",
            "factor": 1.0,
            "warmth": 0.0,
            "highlight_ratio": 1.0,
            "warnings": [],
        }

    warmth = _warmth(mean)
    height, width = img.shape[:2]

    # 高光白片：先取近白低饱和像素，不够就退到最亮 1%。
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    v = hsv[..., 2].astype(np.float32)
    s = hsv[..., 1].astype(np.float32)
    hi = (v >= 235) & (s <= 45)
    if int(hi.sum()) < max(64, int(height * width * 0.002)):
        threshold = float(np.percentile(v, 99))
        hi = v >= threshold
    hi_bgr = _region_mean(img, hi)
    highlight_ratio = 1.0
    if hi_bgr is not None:
        highlight_ratio = (hi_bgr[2] + 1.0) / (hi_bgr[0] + 1.0)

    # 四象限：只统计肤色像素足够的象限。
    quadrants: list[float] = []
    for yy in range(2):
        for xx in range(2):
            offset_y, offset_x = yy * height // 2, xx * width // 2
            chunk = selected[
                offset_y : (yy + 1) * height // 2,
                offset_x : (xx + 1) * width // 2,
            ]
            if int(chunk.sum()) < 200:
                continue
            q_mean = _region_mean(
                img[
                    offset_y : (yy + 1) * height // 2,
                    offset_x : (xx + 1) * width // 2,
                ],
                chunk,
            )
            if q_mean is not None:
                quadrants.append(_warmth(q_mean))
    spread = (max(quadrants) - min(quadrants)) if len(quadrants) >= 2 else 0.0

    warnings: list[str] = []
    factor = 1.0
    if spread >= MIXED_SPREAD:
        cast = "mixed"
        factor = 0.75
        warnings.append(
            f"混合光（四象限肤色暖度极差 {spread:.2f}），美白强度自动降到 {factor * 100:.0f}%"
        )
    elif highlight_ratio >= WARM_HIGHLIGHT_RATIO and warmth >= 0.18:
        cast = "warm"
        excess = min(1.0, (highlight_ratio - WARM_HIGHLIGHT_RATIO) / 0.25)
        factor = max(LIGHT_MIN_FACTOR, 1.0 - 0.40 * excess)
        warnings.append(
            f"暖光（高光 r/b={highlight_ratio:.2f}），美白强度自动降到 {factor * 100:.0f}%，避免假面"
        )
    elif highlight_ratio <= 0.92:
        cast = "cool"
        factor = 0.85
        warnings.append(
            f"冷光（高光 r/b={highlight_ratio:.2f}），美白强度自动降到 {factor * 100:.0f}%"
        )
    else:
        cast = "neutral"

    return {
        "cast": cast,
        "factor": round(float(factor), 3),
        "warmth": round(warmth, 3),
        "highlight_ratio": round(float(highlight_ratio), 3),
        "quadrant_spread": round(float(spread), 3),
        "warnings": warnings,
    }


def guided_filter(guide: np.ndarray, src: np.ndarray, radius: int, eps: float) -> np.ndarray:
    """自导向滤波（He et al.）。用 boxFilter 实现，不依赖 opencv-contrib。"""
    ksize = (2 * radius + 1, 2 * radius + 1)
    mean_i = cv2.boxFilter(guide, -1, ksize)
    mean_p = cv2.boxFilter(src, -1, ksize)
    corr_i = cv2.boxFilter(guide * guide, -1, ksize)
    corr_ip = cv2.boxFilter(guide * src, -1, ksize)
    var_i = corr_i - mean_i * mean_i
    cov_ip = corr_ip - mean_i * mean_p
    a = cov_ip / (var_i + eps)
    b = mean_p - a * mean_i
    return cv2.boxFilter(a, -1, ksize) * guide + cv2.boxFilter(b, -1, ksize)


def apply_whiten(
    img: np.ndarray, strength: float, mask: np.ndarray
) -> tuple[np.ndarray, dict[str, Any]]:
    """返回 (float32 BGR 0..255, 说明)。合成与掩膜由调用方负责。"""
    light = estimate_light(img, mask)
    s_eff = strength * float(light["factor"])
    light["applied_strength"] = round(float(s_eff), 4)

    lab = to_lab_float(img)
    work = lab.copy()
    L = lab[..., 0]

    height, width = img.shape[:2]
    radius = max(4, int(round(min(height, width) / 90)))
    base = guided_filter(L, L, radius, (6.0 * 0.01) ** 2)
    detail = L - base

    t = np.clip(base / 100.0, 0.0, 1.0)
    gamma = max(0.75, 1.0 - WHITEN_GAMMA_AT_FULL * s_eff)
    lifted = 100.0 * np.power(t, gamma)
    # 细节保留但略收一点，避免提亮后噪点/毛孔被放大。
    work[..., 0] = np.clip(lifted + detail * (1.0 - 0.15 * s_eff), 0.0, 100.0)

    keep = 1.0 - WHITEN_DESAT_AT_FULL * s_eff
    work[..., 1] *= keep
    work[..., 2] *= keep

    meta = {
        "light": light,
        "warnings": list(light["warnings"]),
        "guided_radius": radius,
        "desat_keep": round(float(keep), 4),
        "gamma": round(float(gamma), 4),
    }
    return from_lab_float(work), meta
