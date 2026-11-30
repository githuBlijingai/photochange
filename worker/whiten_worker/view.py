"""给 agent 看的两种小图：预览（整图缩到 1024）与 100% 局部裁片。

它们**不产生产物**、不碰会话指针，只写文件并回报尺寸。VLM 自检看的是裁片：
整图缩到 1024 会把磨皮过度、接缝、色斑都抹平，裁片不会。
"""

from __future__ import annotations

import time
from typing import Any

import cv2
import numpy as np

from . import imageio
from .protocol import WorkerError


def _imread(path: str) -> np.ndarray:
    try:
        return imageio.imread(path)
    except FileNotFoundError as exc:
        raise WorkerError("not_found", str(exc)) from None
    except Exception as exc:
        raise WorkerError("view_failed", f"读取图片失败：{exc}") from None


def preview(input_path: str, output_path: str, max_side: int = 1024) -> dict[str, Any]:
    """整图缩到长边 max_side（只缩不放），写 JPEG，给终端/日志看。"""
    started = time.perf_counter()
    img = _imread(input_path)
    height, width = img.shape[:2]
    longest = max(width, height)
    max_side = int(max(64, min(max_side, 4096)))
    scale = min(1.0, max_side / float(longest)) if longest else 1.0
    if scale < 1.0:
        resized = cv2.resize(
            img,
            (max(1, int(round(width * scale))), max(1, int(round(height * scale)))),
            interpolation=cv2.INTER_AREA,
        )
    else:
        resized = img
    try:
        imageio.imwrite(output_path, resized)
    except Exception as exc:
        raise WorkerError("view_failed", f"写预览失败：{exc}") from None
    return {
        "path": output_path,
        "width": int(resized.shape[1]),
        "height": int(resized.shape[0]),
        "scale": round(scale, 4),
        "elapsed_ms": int(round((time.perf_counter() - started) * 1000)),
    }


def _clamp_box(box: list[float], width: int, height: int, margin: float) -> tuple[int, int, int, int]:
    x, y, w, h = [float(v) for v in box[:4]]
    if w <= 0 or h <= 0:
        raise WorkerError("bad_request", "裁片区域必须是正的 x/y/w/h")
    pad_x = w * margin
    pad_y = h * margin
    left = max(0, int(round(x - pad_x)))
    top = max(0, int(round(y - pad_y)))
    right = min(width, int(round(x + w + pad_x)))
    bottom = min(height, int(round(y + h + pad_y)))
    if right - left < 8 or bottom - top < 8:
        raise WorkerError("empty_region", "裁片区域太小（不足 8px）")
    return left, top, right, bottom


def crop(
    input_path: str,
    output_path: str,
    box: list[float],
    margin: float = 0.35,
    size: int = 512,
) -> dict[str, Any]:
    """按人脸框裁一块，再缩放到长边 size（可放大），返回 scale。

    `size=0` 表示保持原始像素（真正的 100% 裁片，不缩放）。
    """
    started = time.perf_counter()
    img = _imread(input_path)
    height, width = img.shape[:2]
    margin = float(min(1.5, max(0.0, margin)))
    left, top, right, bottom = _clamp_box(box, width, height, margin)
    piece = img[top:bottom, left:right]
    crop_h, crop_w = piece.shape[:2]

    size = int(size)
    scale = 1.0
    if size > 0:
        scale = size / float(max(crop_w, crop_h))
        target_w = max(1, int(round(crop_w * scale)))
        target_h = max(1, int(round(crop_h * scale)))
        interpolation = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_CUBIC
        piece = cv2.resize(piece, (target_w, target_h), interpolation=interpolation)

    try:
        imageio.imwrite(output_path, piece)
    except Exception as exc:
        raise WorkerError("view_failed", f"写裁片失败：{exc}") from None
    return {
        "path": output_path,
        "width": int(piece.shape[1]),
        "height": int(piece.shape[0]),
        "scale": round(scale, 4),
        "box": [left, top, right - left, bottom - top],
        "elapsed_ms": int(round((time.perf_counter() - started) * 1000)),
    }
