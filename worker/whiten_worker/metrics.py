"""底层指标原语。不加载任何模型，纯 numpy + cv2。

这些函数是 QC 的零件：清晰度、噪声、截断、肤色掩膜、色差、SSIM/PSNR。
每个都单独可测，别把业务判断写进来。
"""

from __future__ import annotations

import cv2
import numpy as np


def laplacian_var(gray: np.ndarray) -> float:
    """Laplacian 方差：清晰度/高频能量的常用代理指标。"""
    if gray.size == 0:
        return 0.0
    return float(cv2.Laplacian(gray, cv2.CV_32F).var())


def high_freq_energy(gray: np.ndarray, mask: np.ndarray | None = None) -> float:
    """掩膜内平均 |Laplacian|。比方差更抗离群点，用来判"磨糊了没有"。"""
    lap = np.abs(cv2.Laplacian(gray, cv2.CV_32F))
    if mask is not None and mask.any():
        return float(lap[mask].mean())
    return float(lap.mean())


def noise_sigma(gray: np.ndarray) -> float:
    """MAD 估计噪声标准差。只作建议，不参与通过/不通过。"""
    if gray.size == 0:
        return 0.0
    med = cv2.medianBlur(gray, 3).astype(np.float32)
    residual = gray.astype(np.float32) - med
    mad = float(np.median(np.abs(residual)))
    return 1.4826 * mad


def clipping_ratio(img: np.ndarray, high: int = 250, low: int = 5) -> float:
    """高光/暗部截断像素占比（任一通道）。"""
    if img.size == 0:
        return 0.0
    if img.ndim == 2:
        img = img[..., None]
    bad = ((img >= high) | (img <= low)).any(axis=2)
    return float(bad.mean())


def skin_mask(img: np.ndarray) -> np.ndarray:
    """肤色掩膜：YCrCb ∩ HSV 的保守交集，再做开闭运算去噪。

    只是统计用的近似，不是精修用的分割——真正的部件 mask 走 face-parsing。
    """
    if img.ndim == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    ycrcb = cv2.cvtColor(img, cv2.COLOR_BGR2YCrCb)
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)

    y, cr, cb = cv2.split(ycrcb)
    h, s, v = cv2.split(hsv)

    ycc = (cr > 133) & (cr < 180) & (cb > 77) & (cb < 130) & (y > 40)
    hsv_ok = ((h < 25) | (h > 160)) & (s > 30) & (s < 210) & (v > 50)

    mask = (ycc & hsv_ok).astype(np.uint8) * 255
    kernel = np.ones((5, 5), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    return mask.astype(bool)


def delta_e00(lab1: np.ndarray, lab2: np.ndarray) -> np.ndarray:
    """CIEDE2000 色差，逐像素数组。输入是 OpenCV 的 Lab（0..255 标度）。

    这是"假面"判断的尺子：两种肤色之间的肉眼可辨差异大约 2~3。
    """
    L1 = lab1[..., 0].astype(np.float64)
    a1 = lab1[..., 1].astype(np.float64)
    b1 = lab1[..., 2].astype(np.float64)
    L2 = lab2[..., 0].astype(np.float64)
    a2 = lab2[..., 1].astype(np.float64)
    b2 = lab2[..., 2].astype(np.float64)

    c1 = np.hypot(a1, b1)
    c2 = np.hypot(a2, b2)
    c_bar = (c1 + c2) / 2.0
    g = 0.5 * (1 - np.sqrt(c_bar**7 / (c_bar**7 + 25.0**7 + 1e-12)))
    a1p = (1 + g) * a1
    a2p = (1 + g) * a2
    c1p = np.hypot(a1p, b1)
    c2p = np.hypot(a2p, b2)

    h1p = np.degrees(np.arctan2(b1, a1p)) % 360.0
    h2p = np.degrees(np.arctan2(b2, a2p)) % 360.0

    d_lp = L2 - L1
    d_cp = c2p - c1p
    chroma_zero = (c1p * c2p) == 0
    d_hp = np.where(chroma_zero, 0.0, h2p - h1p)
    d_hp = np.where(d_hp > 180.0, d_hp - 360.0, np.where(d_hp < -180.0, d_hp + 360.0, d_hp))
    d_hp_big = 2.0 * np.sqrt(c1p * c2p) * np.sin(np.radians(d_hp / 2.0))

    l_bar = (L1 + L2) / 2.0
    c_bar_p = (c1p + c2p) / 2.0
    h_sum = h1p + h2p
    h_bar = np.where(
        chroma_zero,
        h_sum,
        np.where(
            np.abs(h1p - h2p) <= 180.0,
            h_sum / 2.0,
            np.where(h_sum < 360.0, (h_sum + 360.0) / 2.0, (h_sum - 360.0) / 2.0),
        ),
    )

    t = (
        1
        - 0.17 * np.cos(np.radians(h_bar - 30.0))
        + 0.24 * np.cos(np.radians(2.0 * h_bar))
        + 0.32 * np.cos(np.radians(3.0 * h_bar + 6.0))
        - 0.20 * np.cos(np.radians(4.0 * h_bar - 63.0))
    )
    d_theta = 30.0 * np.exp(-(((h_bar - 275.0) / 25.0) ** 2))
    rc = 2.0 * np.sqrt(c_bar_p**7 / (c_bar_p**7 + 25.0**7 + 1e-12))
    sl = 1.0 + (0.015 * (l_bar - 50.0) ** 2) / np.sqrt(20.0 + (l_bar - 50.0) ** 2)
    sc = 1.0 + 0.045 * c_bar_p
    sh = 1.0 + 0.015 * c_bar_p * t
    rt = -np.sin(np.radians(2.0 * d_theta)) * rc

    term = (d_lp / sl) ** 2 + (d_cp / sc) ** 2 + (d_hp_big / sh) ** 2
    term = term + rt * (d_cp / sc) * (d_hp_big / sh)
    return np.sqrt(np.maximum(term, 0.0))


def psnr(a: np.ndarray, b: np.ndarray) -> float:
    if a.shape != b.shape:
        return 0.0
    mse = float(np.mean((a.astype(np.float32) - b.astype(np.float32)) ** 2))
    if mse <= 1e-10:
        return 99.0
    return float(10.0 * np.log10(255.0**2 / mse))


def ssim(a: np.ndarray, b: np.ndarray) -> float:
    """全局 SSIM（高斯窗），够用且快；不追求论文级实现。"""
    if a.shape != b.shape:
        return 0.0
    if a.ndim == 3:
        a = cv2.cvtColor(a, cv2.COLOR_BGR2GRAY)
        b = cv2.cvtColor(b, cv2.COLOR_BGR2GRAY)
    a = a.astype(np.float64)
    b = b.astype(np.float64)
    c1 = (0.01 * 255) ** 2
    c2 = (0.03 * 255) ** 2
    mu_a = cv2.GaussianBlur(a, (11, 11), 1.5)
    mu_b = cv2.GaussianBlur(b, (11, 11), 1.5)
    mu_a2 = mu_a * mu_a
    mu_b2 = mu_b * mu_b
    mu_ab = mu_a * mu_b
    sigma_a2 = cv2.GaussianBlur(a * a, (11, 11), 1.5) - mu_a2
    sigma_b2 = cv2.GaussianBlur(b * b, (11, 11), 1.5) - mu_b2
    sigma_ab = cv2.GaussianBlur(a * b, (11, 11), 1.5) - mu_ab
    num = (2 * mu_ab + c1) * (2 * sigma_ab + c2)
    den = (mu_a2 + mu_b2 + c1) * (sigma_a2 + sigma_b2 + c2)
    return float(np.mean(num / den))
