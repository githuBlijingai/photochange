"""图片读写。

Windows 中文路径：`np.fromfile + cv2.imdecode` / `cv2.imencode + tofile`，
不直接给 cv2 传路径（PLAN 6.1 的约定）。
"""

from __future__ import annotations

import os

import cv2
import numpy as np


def imread(path: str, flags: int = cv2.IMREAD_COLOR) -> np.ndarray:
    buf = np.fromfile(path, dtype=np.uint8)
    if buf.size == 0:
        raise FileNotFoundError(f"文件为空或不存在：{path}")
    img = cv2.imdecode(buf, flags)
    if img is None:
        raise ValueError(f"无法解码图片：{path}")
    return img


def imwrite(path: str, img: np.ndarray) -> None:
    ext = os.path.splitext(path)[1].lower() or ".png"
    params = []
    if ext in (".jpg", ".jpeg"):
        params = [int(cv2.IMWRITE_JPEG_QUALITY), 95]
    ok, buf = cv2.imencode(ext, img, params)
    if not ok:
        raise ValueError(f"编码失败：{path}")
    parent = os.path.dirname(path)
    if parent:
        os.makedirs(parent, exist_ok=True)
    buf.tofile(path)


def to_gray(img: np.ndarray) -> np.ndarray:
    if img.ndim == 2:
        return img
    return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)


def to_lab(img: np.ndarray) -> np.ndarray:
    """返回 float32 的 L*a*b*（OpenCV 的 0..255 标度）。"""
    return cv2.cvtColor(img, cv2.COLOR_BGR2LAB).astype(np.float32)


def to_lab_float(img: np.ndarray) -> np.ndarray:
    """float32 色彩空间：输入 BGR 0..255，返回 Lab 的 L∈[0,100]、a/b∈[-127,127]。

    注意这和 uint8 的 `to_lab` 不是一个标度；算法里统一用这个浮点版本，
    避免"L 是 0..255 还是 0..100"这种静默错。
    """
    return cv2.cvtColor(np.asarray(img, np.float32) / 255.0, cv2.COLOR_BGR2LAB)


def from_lab_float(lab: np.ndarray) -> np.ndarray:
    bgr = cv2.cvtColor(np.asarray(lab, np.float32), cv2.COLOR_LAB2BGR)
    return np.clip(bgr * 255.0, 0.0, 255.0)


def to_hsv_float(img: np.ndarray) -> np.ndarray:
    """float32 HSV：H∈[0,360)、S/V∈[0,1]。"""
    return cv2.cvtColor(np.asarray(img, np.float32) / 255.0, cv2.COLOR_BGR2HSV)


def from_hsv_float(hsv: np.ndarray) -> np.ndarray:
    bgr = cv2.cvtColor(np.asarray(hsv, np.float32), cv2.COLOR_HSV2BGR)
    return np.clip(bgr * 255.0, 0.0, 255.0)
