"""人脸修复（GPEN 512，生成式，由 agent 显式调用）。

只做"把人脸 ROI 变清楚"这一件事：检测人脸 → 5 点对齐裁到 512 → GPEN 生成 →
按羽化 mask 贴回原图。**不改画布尺寸、不动人脸以外的像素**，是否该修由 agent
按 PLAN 7.6 判断，身份闸门与配额在 Rust 侧。

模型：ModelScope `iic/cv_gpen_image-portrait-enhancement` 的 `pytorch_model.pt`
（271MB，超 GitHub 单文件上限，不入库）。网络结构 vendor 在
`models/vendor/gpen/`，只依赖 torch，不引 basicsr / facexlib。

CPU 实测：加载 14s、512×512 前向约 34s/张（4 核）。所以它不进常驻池：
worker 每次调用 `ensure` 后立刻 `release`，内存峰值不留在池里。
"""

from __future__ import annotations

import os
import threading
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from . import faces, imageio
from .identity import similarity_transform
from .protocol import WorkerError

MODEL_DIR = "gpen"
MODEL_FILE = "pytorch_model.pt"
SIZE = 512
STYLE_DIM = 512
N_MLP = 8
CHANNEL_MULTIPLIER = 2
NARROW = 1

# GPEN 训练/推理用的 5 点模板：112 模板先补成正方形、四周再加 25% 内边距，
# 最后缩放到 512。与 ModelScope `align_faces.get_reference_facial_points((512,512),0.25)` 一致。
_REFERENCE_5PT_112 = np.array(
    [
        [30.29459953, 51.69630051],
        [65.53179932, 51.50139999],
        [48.02519989, 71.73660278],
        [33.54930115, 92.3655014],
        [62.72990036, 92.20410156],
    ],
    dtype=np.float64,
)


def reference_points(size: int = SIZE) -> np.ndarray:
    base = _REFERENCE_5PT_112 + (112 - 96) / 2.0  # default_square
    base = base + 112 * 0.25  # inner_padding_factor
    return base * (size / 168.0)


def _paste_mask(size: int = SIZE) -> np.ndarray:
    """贴回时用的 512 羽化 mask：矩形 (26,26)-(486,486)，两次高斯。"""
    mask = np.zeros((size, size, 3), np.float32)
    cv2.rectangle(mask, (26, 26), (486, 486), (1, 1, 1), -1, cv2.LINE_AA)
    mask = cv2.GaussianBlur(mask, (101, 101), 4)
    mask = cv2.GaussianBlur(mask, (101, 101), 4)
    return mask


_LOCK = threading.Lock()
_GENERATOR: Any | None = None


def _model_path() -> Path | None:
    raw = os.environ.get("WHITEN_MODELS_DIR")
    if not raw:
        return None
    path = Path(raw) / MODEL_DIR / MODEL_FILE
    return path if path.exists() else None


def available() -> bool:
    return _model_path() is not None


def _load_generator() -> Any:
    global _GENERATOR
    with _LOCK:
        if _GENERATOR is not None:
            return _GENERATOR
        path = _model_path()
        if path is None:
            raise WorkerError(
                "model_unavailable",
                "GPEN 权重未安装",
                f"把 {MODEL_FILE} 放到 models/{MODEL_DIR}/（271MB，见 docs/15-restore.md）",
            )
        try:
            import torch
        except ImportError as exc:  # pragma: no cover
            raise WorkerError("model_unavailable", f"缺少 torch：{exc}") from None

        from .models.vendor.gpen import FullGenerator

        try:
            generator = FullGenerator(SIZE, STYLE_DIM, N_MLP, CHANNEL_MULTIPLIER, narrow=NARROW)
            state = torch.load(str(path), map_location="cpu", weights_only=True)
            generator.load_state_dict(state, strict=True)
            generator.eval()
        except Exception as exc:
            raise WorkerError("model_unavailable", f"GPEN 权重无法加载：{exc}") from None
        _GENERATOR = generator
        return generator


def load(_spec: Any = None) -> dict[str, Any]:
    """模型池加载器：句柄只持有 generator，池负责持有/释放。"""
    return {"name": "gpen", "generator": _load_generator(), "stub": False}


def _generator_from(handle: dict[str, Any] | None) -> Any:
    if handle and handle.get("generator") is not None:
        return handle["generator"]
    return _load_generator()


def _enhance(generator: Any, face_bgr: np.ndarray) -> np.ndarray:
    """512×512 BGR → GPEN → 512×512 BGR。"""
    import torch

    rgb = cv2.cvtColor(face_bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    tensor = torch.from_numpy(rgb).permute(2, 0, 1).unsqueeze(0)
    tensor = (tensor - 0.5) / 0.5
    with torch.inference_mode():
        out, _ = generator(tensor)
    out = out.clamp(-1, 1)[0].permute(1, 2, 0).float().cpu().numpy()
    out = np.clip(out * 0.5 + 0.5, 0, 1) * 255.0
    return cv2.cvtColor(out.round().astype(np.uint8), cv2.COLOR_RGB2BGR)


def restore(
    input_path: str,
    output_path: str,
    mask_path: str | None = None,
    strength: float = 1.0,
    faces_given: list[dict] | None = None,
    handle: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """修复 `input_path` 里所有人脸，写到 `output_path`。

    返回的 `mask` 是"允许变化"的区域（0/255），QC 的 roi_outside_identical 用它；
    人脸以外保持逐字节不变（强度混合用四舍五入，mask=0 处原样返回）。
    """
    started = time.perf_counter()
    strength = float(min(1.0, max(0.0, strength)))
    try:
        bgr = imageio.imread(input_path)
    except FileNotFoundError as exc:
        raise WorkerError("not_found", str(exc)) from None
    except Exception as exc:
        raise WorkerError("restore_failed", f"读取图片失败：{exc}") from None

    height, width = bgr.shape[:2]
    detected = faces_given if faces_given else faces.detect(bgr)
    if not detected:
        raise WorkerError(
            "no_face",
            "没有检测到人脸，无法修复",
            "换一张包含正脸的照片；或先做超分/裁剪",
        )

    generator = _generator_from(handle)
    template = reference_points(SIZE)
    paste = _paste_mask(SIZE)
    full_mask = np.zeros((height, width), np.float32)
    full_img = np.zeros((height, width, 3), np.uint8)
    restored_faces: list[dict] = []

    for index, face in enumerate(detected):
        keypoints = face.get("landmarks")
        if not keypoints or len(keypoints) != 5:
            continue
        keypoints = np.asarray(keypoints, np.float64)
        try:
            matrix = similarity_transform(keypoints, template)
        except ValueError:
            continue

        crop = cv2.warpAffine(
            bgr, matrix, (SIZE, SIZE), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE
        )
        enhanced = _enhance(generator, crop)
        inverse = cv2.invertAffineTransform(matrix)

        tmp_mask = cv2.warpAffine(paste, inverse, (width, height), flags=cv2.INTER_LINEAR)
        tmp_mask = np.clip(tmp_mask[..., 0], 0.0, 1.0)
        tmp_img = cv2.warpAffine(enhanced, inverse, (width, height), flags=cv2.INTER_LINEAR)

        # 多张脸重叠时，先到的人脸保留自己的羽化边界，避免 mask 叠加成 >1。
        fresh = np.clip(tmp_mask - full_mask, 0, 1)
        hit = fresh > 0
        full_mask[hit] = tmp_mask[hit]
        full_img[hit] = tmp_img[hit]

        box = face.get("bbox") or [0, 0, 0, 0]
        restored_faces.append(
            {
                "index": index,
                "bbox": [int(v) for v in box[:4]],
                "area_px": int(hit.sum()),
            }
        )

    if not restored_faces:
        raise WorkerError(
            "no_face",
            "检测到人脸但缺少可用的 5 点关键点",
            "YuNet 的 5 点没拿到；换一张更清晰的正脸",
        )

    alpha = (full_mask * strength)[..., None]
    blended = bgr.astype(np.float32) * (1.0 - alpha) + full_img.astype(np.float32) * alpha
    out = np.where(alpha > 0, np.clip(blended + 0.5, 0, 255), bgr.astype(np.float32))
    out = out.astype(np.uint8)

    try:
        imageio.imwrite(output_path, out)
    except Exception as exc:
        raise WorkerError("restore_failed", f"写出产物失败：{exc}") from None

    if mask_path:
        try:
            # QC 把 mask 当"允许变化"的二值区域（>127）；用羽化 alpha 存会把
            # 0.3 的过渡带判成"mask 外被改了"，所以这里存二值。
            imageio.imwrite(mask_path, np.where(full_mask > 0, 255, 0).astype(np.uint8))
        except Exception as exc:
            raise WorkerError("restore_failed", f"写出 mask 失败：{exc}") from None

    changed = float((full_mask > 0).mean())
    return {
        "width": width,
        "height": height,
        "strength": round(strength, 3),
        "faces_restored": len(restored_faces),
        "faces": restored_faces,
        "mask_ratio": round(changed, 4),
        "mask_path": mask_path,
        "elapsed_ms": int(round((time.perf_counter() - started) * 1000)),
    }
