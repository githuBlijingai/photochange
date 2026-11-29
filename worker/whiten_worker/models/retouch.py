"""磨皮（Swin 前时代的 UNet 混合图方案）。

原理：网络预测一张 0~1 的"混合图" `mg`，然后用
    out = (1 - 2*mg) * x^2 + 2*mg * x        (x ∈ [0,1])
把每个像素往"更平滑的亮度曲线"上推。mg=0.5 表示不动，mg 越大越强。

所以 degree 的作用是让 mg 向 0.5 收缩：
    mg' = (mg - 0.5) * degree + 0.5

只在人脸 ROI 内写回，ROI 外逐像素不动——这是硬验收。
"""

from __future__ import annotations

import os
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from ..protocol import WorkerError
from .vendor.skin_retouch import (
    UNet,
    gen_diffuse_mask,
    get_crop_bbox,
    get_roi_without_padding,
    preprocess_roi,
    roi_to_tensor,
    smooth_border_mg,
)

def _write_mask(path: str, mask: np.ndarray) -> None:
    from .. import imageio

    imageio.imwrite(path, mask)


GENERATOR_FILE = "pytorch_model.pt"
INPUT_SIZE = 512
# 训练时的默认强度是 0.7；更接近 1 会明显过磨，QC 的 oversmooth 会先报出来。
DEFAULT_DEGREE = 0.7


def models_root() -> Path:
    raw = os.environ.get("WHITEN_MODELS_DIR")
    if not raw:
        raise WorkerError("config_error", "缺少 WHITEN_MODELS_DIR，无法定位磨皮权重")
    return Path(raw) / "retouch"


def load(spec) -> dict:
    root = models_root()
    ckpt_path = root / GENERATOR_FILE
    if not ckpt_path.exists():
        raise WorkerError(
            "model_missing",
            f"找不到磨皮权重：{ckpt_path}",
            "运行 whiten-setup prefetch 下载模型",
        )

    from ..hardware import configure_torch_threads

    # 线程数统一由 hardware 决定：这里再设一次会覆盖超分留下的值。
    configure_torch_threads()

    try:
        ckpt = torch.load(str(ckpt_path), map_location="cpu", weights_only=True)
    except TypeError:  # 老版本 torch 没有 weights_only
        ckpt = torch.load(str(ckpt_path), map_location="cpu")

    state = ckpt.get("generator") if isinstance(ckpt, dict) else None
    if state is None:
        raise WorkerError("model_invalid", f"{ckpt_path} 里没有 generator 权重")

    generator = UNet(3, 3)
    generator.load_state_dict(state)
    generator.eval()

    diffuse = torch.from_numpy(gen_diffuse_mask()).float().permute(2, 0, 1)[None, ...]

    return {
        "generator": generator,
        "diffuse_mask": diffuse,
        "stub": False,
        "model_id": "iic/cv_unet_skin_retouching_torch",
    }


def _predict_roi(handle: dict, roi: torch.Tensor, degree: float, smooth_border: bool):
    """返回 (pred_bgr_uint8, coverage)。入参 roi 是 [-1,1] 的 BGR 张量。

    模型吃的是 **RGB**（ModelScope 原实现里变量名叫 rgb_image，最后才 `[:, :, ::-1]`
    转成 BGR 返回）。通道顺序搞错不会报错，只会让混合图几乎恒等于 0.5——也就是
    "看着跑通了，其实什么都没改"。实测 RGB 与 BGR 的 mg 标准差差 4 倍。
    """
    generator = handle["generator"]
    roi_rgb = roi[:, [2, 1, 0], :, :]
    with torch.inference_mode():
        image = F.interpolate(roi_rgb, (INPUT_SIZE, INPUT_SIZE), mode="bilinear")
        mg = generator(image)
        mg = (mg - 0.5) * degree + 0.5
        mg = mg.clamp(0.0, 1.0)
        mg = F.interpolate(mg, roi.shape[2:], mode="bilinear")
        mg = mg[0].permute(1, 2, 0)
        if mg.dim() == 2:
            mg = mg[..., None]

        if smooth_border:
            mg = smooth_border_mg(handle["diffuse_mask"], mg)

        coverage = float((mg - 0.5).abs().mean() * 2.0)

        image01 = (roi_rgb[0].permute(1, 2, 0) + 1.0) / 2.0
        pred_rgb = (1 - 2 * mg) * image01 * image01 + 2 * mg * image01
        pred_bgr = pred_rgb[:, :, [2, 1, 0]]
        pred_bgr = (pred_bgr * 255.0).clamp(0, 255).byte()
        return pred_bgr.numpy(), coverage


def retouch(
    handle: dict,
    bgr: np.ndarray,
    faces: list[dict],
    *,
    degree: float = DEFAULT_DEGREE,
    smooth_border: bool = True,
    mask_output: str | None = None,
) -> dict:
    if not faces:
        raise WorkerError(
            "no_face",
            "未检测到人脸，无法执行磨皮",
            "换一张包含正脸的照片，或先用超分把脸放大",
        )

    started = time.monotonic()
    degree = max(0.0, min(1.0, float(degree)))

    # 我们的 API 里 bbox 一律是 [x, y, w, h]；ModelScope 的 get_crop_bbox 要 xyxy，
    # 在这里转一次，别把两种约定混着传（坐标系混用是最难查的 bug 之一）。
    results = []
    for face in faces:
        box = face.get("bbox")
        if not box:
            continue
        x, y, w, h = [float(v) for v in box]
        results.append(
            {"bbox": [x, y, x + w, y + h], "score": float(face.get("score", 1.0))}
        )
    if not results:
        raise WorkerError("bad_request", "faces 里没有可用的 bbox")

    output = bgr.copy()
    coverages: list[float] = []
    regions: list[list[int]] = []

    for bbox in get_crop_bbox(results):
        roi, _, (top, bottom, left, right) = get_roi_without_padding(bgr, bbox)
        if roi.size == 0 or roi.shape[0] < 16 or roi.shape[1] < 16:
            continue

        tensor = preprocess_roi(roi_to_tensor(roi))
        pred, coverage = _predict_roi(handle, tensor, degree, smooth_border)
        output[top:bottom, left:right] = pred
        coverages.append(coverage)
        regions.append([int(left), int(top), int(right - left), int(bottom - top)])

    if not regions:
        raise WorkerError("no_face", "人脸框太小或落在画面外，无法执行磨皮")

    # 把 ROI 落成 mask：QC 的 roi_outside_identical 要靠它区分"该变的"和"不该变的"，
    # 也供后续局部算子复用。没有 mask 的话 QC 只能比全图，必然误报越界。
    if mask_output:
        mask = np.zeros(output.shape[:2], np.uint8)
        for x, y, w, h in regions:
            mask[y : y + h, x : x + w] = 255
        _write_mask(mask_output, mask)

    return {
        "image": output,
        "width": int(output.shape[1]),
        "height": int(output.shape[0]),
        "faces": len(regions),
        "regions": regions,
        "mask_coverage": round(float(np.mean(coverages)), 4),
        "degree": degree,
        "timings": {"sec": round(time.monotonic() - started, 2)},
    }
