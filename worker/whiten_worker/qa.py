"""质量评估：MUSIQ（可选）+ 手工指标兜底。

两条规矩（PLAN 6.2）：

1. **MUSIQ 只是参考分，不做通过/不通过闸门**——它是自然图像质量模型，
   对"磨皮过度"这类局部问题不敏感；
2. 模型不可用时**降级而不是报错**：手工指标照样给分，只是标注 `degraded` 与原因。

手工分是我们自己的经验公式，和 MUSIQ 的 0–100 不是同一个尺度，阈值不能混用。
"""

from __future__ import annotations

import time
from typing import Any

import numpy as np

from . import metrics
from .imageio import imread, to_gray
from .protocol import WorkerError

# 手工综合分的权重与归一化点（写死、可解释，不做"拍脑袋调参"）
WEIGHTS = {
    "sharpness": 0.40,
    "noise": 0.25,
    "clipping": 0.20,
    "contrast": 0.15,
}
# 拉普拉斯方差到 250 视为"足够清晰"，再高也不加分
SHARPNESS_FULL = 250.0
# 噪声 sigma 4 以下不扣分，到 20 扣光
NOISE_FREE = 4.0
NOISE_ZERO = 20.0
# 截断 2% 扣光
CLIPPING_ZERO = 0.02
# 灰度标准差 70 视为对比度充足
CONTRAST_FULL = 70.0


def _sat(value: float) -> float:
    return float(max(0.0, min(1.0, value)))


def manual_score(img: np.ndarray, gray: np.ndarray, faces: list[dict] | None = None) -> dict:
    """纯 numpy/cv2 的质量画像 + 0–100 手工分。"""
    sharpness = float(metrics.laplacian_var(gray))
    noise = float(metrics.noise_sigma(gray))
    clipping = float(metrics.clipping_ratio(img))
    contrast = float(gray.std())

    s_sharp = _sat(sharpness / SHARPNESS_FULL)
    s_noise = _sat(1.0 - (noise - NOISE_FREE) / (NOISE_ZERO - NOISE_FREE))
    s_clip = _sat(1.0 - clipping / CLIPPING_ZERO)
    s_contrast = _sat(contrast / CONTRAST_FULL)

    score = 100.0 * (
        WEIGHTS["sharpness"] * s_sharp
        + WEIGHTS["noise"] * s_noise
        + WEIGHTS["clipping"] * s_clip
        + WEIGHTS["contrast"] * s_contrast
    )

    face_info = None
    if faces:
        box = max(
            (f.get("bbox") or [0, 0, 0, 0] for f in faces),
            key=lambda b: float(b[2]) * float(b[3]),
        )
        h, w = gray.shape[:2]
        short = min(float(box[2]), float(box[3]))
        face_info = {
            "short_side": round(short, 1),
            "ratio": round(short / max(1, max(w, h)), 4),
        }

    return {
        "score": round(score, 1),
        "components": {
            "sharpness": round(sharpness, 2),
            "noise_sigma": round(noise, 2),
            "clipping": round(clipping, 5),
            "contrast": round(contrast, 2),
        },
        "normalized": {
            "sharpness": round(s_sharp, 3),
            "noise": round(s_noise, 3),
            "clipping": round(s_clip, 3),
            "contrast": round(s_contrast, 3),
        },
        "weights": WEIGHTS,
        "face": face_info,
    }


def load(spec: Any = None, models_dir: Any = None) -> dict[str, Any]:
    """池加载器：MUSIQ（pyiqa）。装不上就让调用方降级，不要拖垮主流程。"""
    try:
        import pyiqa  # 可选依赖
    except Exception as exc:  # noqa: BLE001 - 任何导入失败都意味着"不可用"
        raise WorkerError(
            "model_unavailable",
            f"pyiqa 不可用，MUSIQ 无法加载：{exc}",
            "MUSIQ 是可选增强；手工质量分仍然可用（见 docs/13-quality-gate.md）",
        ) from exc

    try:
        metric = pyiqa.create_metric("musiq", device="cpu", as_loss=False)
    except Exception as exc:  # noqa: BLE001
        raise WorkerError(
            "model_unavailable",
            f"MUSIQ 权重加载失败：{exc}",
            "检查 models/ 下的缓存或网络；MUSIQ 只是参考分",
        ) from exc
    return {"metric": metric}


def _musiq_score(handle: dict[str, Any], img: np.ndarray) -> float:
    import torch

    metric = handle.get("metric")
    if metric is None:
        raise RuntimeError("MUSIQ 句柄为空")
    rgb = img[:, :, ::-1].astype(np.float32) / 255.0
    tensor = torch.from_numpy(rgb).permute(2, 0, 1).unsqueeze(0)
    with torch.inference_mode():
        value = metric(tensor)
    return float(np.asarray(value.detach().cpu()).reshape(-1)[0])


def assess(
    image_path: str,
    faces: list[dict] | None = None,
    musiq: dict[str, Any] | None = None,
    degraded_reason: str | None = None,
) -> dict[str, Any]:
    """质量画像。有 MUSIQ 就给参考分，没有就降级为手工分（带原因）。"""
    started = time.monotonic()
    img = imread(image_path)
    gray = to_gray(img)
    manual = manual_score(img, gray, faces)
    # 没给 MUSIQ 又没给原因：也要如实标注降级，不能假装"分数就是最终分"。
    if musiq is None and degraded_reason is None:
        degraded_reason = "MUSIQ 未启用，仅返回手工分"

    result: dict[str, Any] = {
        # score 与 score_source 一起看：MUSIQ 和手工分不是同一把尺子。
        "score": manual["score"],
        "score_source": "manual",
        "manual": manual,
        "musiq": None,
        "degraded": degraded_reason is not None,
        "width": int(img.shape[1]),
        "height": int(img.shape[0]),
    }
    if degraded_reason:
        result["degraded_reason"] = degraded_reason

    if musiq is not None:
        try:
            value = _musiq_score(musiq, img)
            result["musiq"] = {"score": round(value, 2)}
            result["score"] = round(value, 2)
            result["score_source"] = "musiq"
            result["degraded"] = False
            result.pop("degraded_reason", None)
        except Exception as exc:  # noqa: BLE001 - MUSIQ 失败不影响手工分
            result["degraded"] = True
            result["degraded_reason"] = f"MUSIQ 推理失败，已降级为手工分：{exc}"

    result["timings"] = {"sec": round(time.monotonic() - started, 3)}
    return result
