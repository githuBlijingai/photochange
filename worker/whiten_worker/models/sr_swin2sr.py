"""Swin2SR 4x 超分（分块推理）。

为什么分块：2048 级输出直接整图跑，CPU 上内存和耗时都不可控。分块 + 重叠羽化
是本项目的默认做法，tile 网格会随结果返回，供 QC 的 seam 检查直接复用。

平台无关：torch CPU 在 Windows 与 Linux x86 上行为一致，路径走 imageio。
"""

from __future__ import annotations

import os
import time

import cv2
import numpy as np

MODEL_ID = "caidas/swin2SR-realworld-sr-x4-64-bsrgan-psnr"
SCALE = 4
DEFAULT_TILE = 256
DEFAULT_OVERLAP = 32
# Swin2SR 的窗口是 8，输入边长需要是 64 的倍数
SIZE_MULTIPLE = 64


def physical_cores() -> int:
    """保留这个名字给旧调用方；真正的实现统一在 hardware 模块。"""
    from ..hardware import physical_cores as impl

    return impl()


def load(spec) -> dict:
    """由常驻池调用。只加载权重，不做任何推理。"""
    import torch
    from transformers import Swin2SRForImageSuperResolution

    from ..hardware import configure_torch_threads

    configure_torch_threads()
    model = Swin2SRForImageSuperResolution.from_pretrained(MODEL_ID)
    model.eval()
    return {"model": model, "scale": SCALE, "model_id": MODEL_ID, "stub": False}


def _positions(length: int, tile: int) -> list[int]:
    if length <= tile:
        return [0]
    stride = tile
    starts = list(range(0, length - tile + 1, stride))
    if starts[-1] != length - tile:
        starts.append(length - tile)
    return starts


def _fit_tile(patch: np.ndarray, tile: int) -> np.ndarray:
    """补到 tile×tile：优先反射填充，边界不足时退回复制。"""
    h, w = patch.shape[:2]
    if h >= tile and w >= tile:
        return patch[:tile, :tile]
    pad_h = max(0, tile - h)
    pad_w = max(0, tile - w)
    mode = cv2.BORDER_REFLECT_101 if (h > 1 and w > 1) else cv2.BORDER_REPLICATE
    return cv2.copyMakeBorder(patch, 0, pad_h, 0, pad_w, mode)


def _axis_weight(start: int, size_out: int, total_out: int, overlap_out: int) -> np.ndarray:
    """一条边上的羽化权重。

    只有"这一侧还有邻居块"时才降权；图像最外层边界必须保持权重 1，
    否则边缘会被压成黑边——这是分块拼接最常见的坑。
    """
    w = np.ones(size_out, np.float32)
    if overlap_out <= 0 or size_out <= 0:
        return w
    ramp = np.linspace(0.0, 1.0, overlap_out, endpoint=False, dtype=np.float32)
    n = min(overlap_out, size_out)
    if start > 0:
        w[:n] *= ramp[:n]
    if start + size_out < total_out:
        w[-n:] *= ramp[::-1][:n]
    return w


def _run_tile(handle: dict, patch_bgr: np.ndarray):
    import torch

    rgb = patch_bgr[:, :, ::-1].astype(np.float32) / 255.0
    tensor = torch.from_numpy(np.ascontiguousarray(rgb)).permute(2, 0, 1).unsqueeze(0)
    model = handle["model"]
    with torch.inference_mode():
        out = model(tensor).reconstruction
    arr = out.squeeze(0).permute(1, 2, 0).clamp(0.0, 1.0).numpy()
    return (arr[:, :, ::-1] * 255.0).round().astype(np.uint8)


def prepare_input(bgr: np.ndarray, target_long_side: int | None) -> tuple[np.ndarray, float]:
    """把输入压到 target/4 以内。只降不升：小图放大交给模型做 4x。"""
    if not target_long_side:
        return bgr, 1.0
    h, w = bgr.shape[:2]
    long_side = max(h, w)
    want = max(1, int(round(target_long_side / SCALE)))
    if long_side <= want:
        return bgr, 1.0
    ratio = want / long_side
    resized = cv2.resize(
        bgr, (max(1, int(round(w * ratio))), max(1, int(round(h * ratio)))),
        interpolation=cv2.INTER_AREA,
    )
    return resized, ratio


def upscale(
    handle: dict,
    bgr: np.ndarray,
    *,
    target_long_side: int | None = 2048,
    tile: int = DEFAULT_TILE,
    overlap: int = DEFAULT_OVERLAP,
    on_progress=None,
) -> dict:
    started = time.monotonic()
    tile = max(SIZE_MULTIPLE, int(tile))
    overlap = max(0, min(int(overlap), tile // 2))
    stride = max(1, tile - overlap)

    src, pre_scale = prepare_input(bgr, target_long_side)
    height, width = src.shape[:2]
    xs = list(range(0, max(1, width - overlap), stride)) or [0]
    ys = list(range(0, max(1, height - overlap), stride)) or [0]
    if xs[-1] + tile > width:
        xs[-1] = max(0, min(xs[-1], width - 1))
    if ys[-1] + tile > height:
        ys[-1] = max(0, min(ys[-1], height - 1))
    # 收敛成"每次都能盖住 tile"的起点集合
    xs = _positions(width, tile) if width >= tile else [0]
    ys = _positions(height, tile) if height >= tile else [0]

    out_h, out_w = height * SCALE, width * SCALE
    accum = np.zeros((out_h, out_w, 3), np.float32)
    weight = np.zeros((out_h, out_w, 1), np.float32)

    overlap_out = overlap * SCALE
    total = len(xs) * len(ys)
    done = 0

    for yi, y in enumerate(ys):
        for xi, x in enumerate(xs):
            patch = _fit_tile(src[y : y + tile, x : x + tile], tile)
            out = _run_tile(handle, patch)

            # 只把真实区域（不是补出来的）写回画布
            real_h = min(tile, height - y) * SCALE
            real_w = min(tile, width - x) * SCALE
            out = out[:real_h, :real_w]
            oy, ox = y * SCALE, x * SCALE

            wy = _axis_weight(oy, real_h, out_h, overlap_out)
            wx = _axis_weight(ox, real_w, out_w, overlap_out)
            w2d = np.outer(wy, wx)[..., None]
            accum[oy : oy + real_h, ox : ox + real_w] += out.astype(np.float32) * w2d
            weight[oy : oy + real_h, ox : ox + real_w] += w2d

            done += 1
            if on_progress is not None:
                on_progress(done / total, f"tile {done}/{total}")

    weight = np.maximum(weight, 1e-6)
    merged = np.clip(accum / weight, 0, 255).round().astype(np.uint8)

    return {
        "image": merged,
        "width": int(merged.shape[1]),
        "height": int(merged.shape[0]),
        "scale": SCALE,
        "input_width": int(width),
        "input_height": int(height),
        "pre_scale": round(float(pre_scale), 4),
        "tiles": {"xs": [int(v) * SCALE for v in xs], "ys": [int(v) * SCALE for v in ys]},
        "timings": {"sec": round(time.monotonic() - started, 2)},
    }
