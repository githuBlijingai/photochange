"""牙齿美白 / 眼白亮眼 / 嘴唇区域的几何 mask。

不加模型：几何全部来自 FaceMesh 478 点（阶段 7 引入的 `landmarks.py`），
颜色全部来自 HSV/cv2。原则是**宁可少改，也不乱涂**：

- 牙齿：内唇多边形外扩 15% 再裁掉下唇（底部 30%），区内取低饱和高亮像素，
  形态学开闭 + 连通域过滤；牙缝/唇线不会被当成牙齿。
- 眼白：眼睑多边形减去虹膜圆环，环内取低饱和高亮像素；虹膜、睫毛、
  眼线都在候选区外。
- 嘴唇：外唇多边形减去内唇多边形，不做颜色筛选。

为什么不是计划里写的"内唇向内缩 15%"：实测窄笑时内唇多边形只有十几像素高，
再缩 15% 会把整排牙齿裁掉，只剩最亮的下唇被选中（见 docs/09 的对比图）。
所以改成"外扩 15% + 裁掉下唇"，既保留牙齿又避开下唇高光。

所有函数只返回 0/1 mask 与统计，羽化和合成由 `ops.py` 统一做，
保证 `strength=0` / 掩膜外零改动的硬验收仍然成立。
"""

from __future__ import annotations

from typing import Any

import cv2
import numpy as np

# MediaPipe 478 点的常用索引。
INNER_LIPS = [78, 95, 88, 178, 87, 14, 317, 402, 318, 324, 308, 415, 310, 311, 312, 13, 82, 81, 80, 191]
OUTER_LIPS = [61, 146, 91, 181, 84, 17, 314, 405, 321, 375, 291, 409, 270, 269, 267, 0, 37, 39, 40, 185]
EYE_LEFT = [33, 7, 163, 144, 145, 153, 154, 155, 133, 173, 157, 158, 159, 160, 161, 246]
EYE_RIGHT = [263, 249, 390, 373, 374, 380, 381, 382, 362, 398, 384, 385, 386, 387, 388, 466]
IRIS_LEFT = 468
IRIS_RIGHT = 473
EYE_CONTOURS = [(EYE_LEFT, IRIS_LEFT), (EYE_RIGHT, IRIS_RIGHT)]

# 牙齿：外扩 15%，裁掉下唇 30%。
TEETH_EXPAND = 1.15
TEETH_BOTTOM_CUT = 0.30
TEETH_S_MAX = 110
TEETH_V_MIN = 100
TEETH_MIN_PX = 12
TEETH_MIN_COVERAGE = 0.02

# 眼白：虹膜圆半径放大 30% 后再排除。
EYE_S_MAX = 90
EYE_V_MIN = 90
EYE_IRIS_PAD = 1.30
EYE_MIN_PX = 6
EYE_MIN_COVERAGE = 0.02


def _fill(shape: tuple[int, int], poly: np.ndarray) -> np.ndarray:
    mask = np.zeros(shape, np.uint8)
    cv2.fillPoly(mask, [poly.astype(np.int32)], 255)
    return mask


def _components(mask: np.ndarray, min_area: int, wide: float | None = None) -> np.ndarray:
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask, 8)
    keep = np.zeros_like(mask)
    for i in range(1, count):
        _x, _y, w, h, area = stats[i]
        if area < min_area:
            continue
        if wide is not None and w < max(2.0, wide * h):
            continue
        keep[labels == i] = 255
    return keep


def build_teeth_mask(img: np.ndarray, points: np.ndarray) -> dict[str, Any]:
    """返回 {"mask": 0/1 float32, "pixels", "coverage", "region_px"}。"""
    height, width = img.shape[:2]
    poly = points[INNER_LIPS, :2]
    center = poly.mean(axis=0)
    expanded = center + (poly - center) * TEETH_EXPAND
    region = _fill((height, width), expanded)

    rows = np.where(region.any(axis=1))[0]
    if rows.size == 0:
        return _empty((height, width), "牙齿区域为空")
    y0, y1 = int(rows[0]), int(rows[-1])
    mouth_h = y1 - y0 + 1
    # 下唇：裁掉区域底部 30%，那里是最容易被误判为"牙齿"的高光。
    region[y0 + int(mouth_h * (1.0 - TEETH_BOTTOM_CUT)) : y1 + 1, :] = 0
    region = cv2.erode(region, np.ones((3, 3), np.uint8))

    region_px = int((region > 0).sum())
    if region_px == 0:
        return _empty((height, width), "牙齿候选区为空")

    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    s = hsv[..., 1].astype(np.float32)
    v = hsv[..., 2].astype(np.float32)
    candidate = ((s <= TEETH_S_MAX) & (v >= TEETH_V_MIN) & (region > 0)).astype(np.uint8)
    candidate = cv2.morphologyEx(candidate, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
    candidate = cv2.morphologyEx(candidate, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    # 牙齿是横向条带：太窄/太方的连通域多半是唇线高光。
    keep = _components(candidate, TEETH_MIN_PX, wide=1.5)

    pixels = int((keep > 0).sum())
    coverage = pixels / float(region_px)
    mask = (keep > 0).astype(np.float32)
    ok = pixels >= TEETH_MIN_PX and coverage >= TEETH_MIN_COVERAGE
    return {
        "mask": mask if ok else np.zeros((height, width), np.float32),
        "pixels": pixels,
        "coverage": round(float(coverage), 4),
        "region_px": region_px,
        "ok": ok,
        "note": None if ok else "牙齿像素太少（可能是闭嘴、侧脸或被嘴唇挡住）",
    }


def build_eye_white_mask(img: np.ndarray, points: np.ndarray) -> dict[str, Any]:
    """双眼 sclera 的并集。任一眼白足够就返回，另一只眼允许没有。"""
    height, width = img.shape[:2]
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    s = hsv[..., 1].astype(np.float32)
    v = hsv[..., 2].astype(np.float32)

    union = np.zeros((height, width), np.uint8)
    per_eye: list[dict[str, Any]] = []
    for contour, iris_index in EYE_CONTOURS:
        region = _fill((height, width), points[contour, :2])
        region = cv2.erode(region, np.ones((3, 3), np.uint8))
        center = points[iris_index, :2]
        radius = float(
            np.mean(
                [
                    np.linalg.norm(points[iris_index + k, :2] - center)
                    for k in range(1, 5)
                ]
            )
        )
        iris = np.zeros((height, width), np.uint8)
        cv2.circle(
            iris,
            (int(round(center[0])), int(round(center[1]))),
            max(1, int(round(radius * EYE_IRIS_PAD))),
            255,
            -1,
        )
        ring = (region > 0) & (iris == 0)
        ring_px = int(ring.sum())
        if ring_px == 0:
            per_eye.append({"iris": iris_index, "pixels": 0, "coverage": 0.0})
            continue

        candidate = ((s <= EYE_S_MAX) & (v >= EYE_V_MIN) & ring).astype(np.uint8)
        candidate = cv2.morphologyEx(candidate, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
        candidate = cv2.morphologyEx(candidate, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
        keep = _components(candidate, 4)
        union = np.maximum(union, keep)
        per_eye.append(
            {
                "iris": iris_index,
                "pixels": int((keep > 0).sum()),
                "coverage": round(float((keep > 0).sum()) / ring_px, 4),
            }
        )

    pixels = int((union > 0).sum())
    # 覆盖率用最好的一只眼衡量：微笑时另一只眼可能眯成一条缝。
    best = max((eye["coverage"] for eye in per_eye), default=0.0)
    ok = pixels >= EYE_MIN_PX and best >= EYE_MIN_COVERAGE
    return {
        "mask": (union > 0).astype(np.float32) if ok else np.zeros((height, width), np.float32),
        "pixels": pixels,
        "coverage": round(float(best), 4),
        "eyes": per_eye,
        "ok": ok,
        "note": None if ok else "眼白像素太少（可能闭眼、侧脸或眼白被遮挡）",
    }


def build_lips_mask(img: np.ndarray, points: np.ndarray) -> dict[str, Any]:
    """可见唇部：外唇多边形减内唇多边形。不做颜色筛选。"""
    height, width = img.shape[:2]
    outer = _fill((height, width), points[OUTER_LIPS, :2])
    inner = _fill((height, width), points[INNER_LIPS, :2])
    mask = (outer > 0) & (inner == 0)
    pixels = int(mask.sum())
    return {
        "mask": mask.astype(np.float32),
        "pixels": pixels,
        "coverage": round(float(pixels) / max(1, height * width), 5),
        "ok": pixels > 0,
        "note": None if pixels > 0 else "嘴唇区域为空",
    }


def _empty(shape: tuple[int, int], note: str) -> dict[str, Any]:
    return {
        "mask": np.zeros(shape, np.float32),
        "pixels": 0,
        "coverage": 0.0,
        "region_px": 0,
        "ok": False,
        "note": note,
    }
