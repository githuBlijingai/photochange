"""感知哈希指纹。

只算哈希，不存图：记忆库里不应该出现像素。pHash 对调色、轻度压缩稳定，
对裁剪与结构变化敏感，正好用来判断"是不是同一张图"。
"""

from __future__ import annotations

import numpy as np

try:  # pragma: no cover - 没有 cv2 时给明确错误，不要静默降级
    import cv2
except Exception:  # pragma: no cover
    cv2 = None  # type: ignore[assignment]


def _imread(path: str) -> "np.ndarray":
    """Windows 下中文路径安全读取（PLAN 6.1 的约定）。"""
    if cv2 is None:
        raise RuntimeError("缺少 opencv，无法计算指纹")
    buf = np.fromfile(path, dtype=np.uint8)
    if buf.size == 0:
        raise ValueError(f"文件为空：{path}")
    img = cv2.imdecode(buf, cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise ValueError(f"无法解码图片：{path}")
    return img


def phash(path: str, hash_size: int = 8, highfreq_factor: int = 4) -> str:
    """返回 64bit 感知哈希的 16 进制串。"""
    img = _imread(path)
    size = hash_size * highfreq_factor
    small = cv2.resize(img, (size, size), interpolation=cv2.INTER_AREA)
    dct = cv2.dct(np.float32(small))
    low = dct[:hash_size, :hash_size]
    # 均值包含 DC 会让整体亮度影响结果，单独排除
    flat = low.flatten()[1:]
    median = float(np.median(flat))
    bits = (low.flatten() > median).astype(np.uint8)
    bits[0] = 0  # DC 位固定为 0，不参与比较
    value = 0
    for bit in bits:
        value = (value << 1) | int(bit)
    return f"{value:016x}"


def dimensions(path: str) -> tuple[int, int]:
    img = _imread(path)
    return int(img.shape[1]), int(img.shape[0])


def hamming(a: str, b: str) -> int:
    """两个 phash 的汉明距离；不一致时返回大数。"""
    try:
        x = int(a, 16)
        y = int(b, 16)
    except (TypeError, ValueError):
        return 64
    return bin(x ^ y).count("1")


def fingerprint_of(path: str) -> dict:
    w, h = dimensions(path)
    return {
        "phash": phash(path),
        "width": w,
        "height": h,
        "aspect": round(w / h, 4) if h else 0.0,
    }
