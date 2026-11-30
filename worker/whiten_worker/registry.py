"""设备选择与模型清单。

没有 torch 时整个 worker 仍然要能启动：QC / gate / 确定性算子不依赖模型，
降级比崩溃好。
"""

from __future__ import annotations

from dataclasses import dataclass


def has_torch() -> bool:
    try:
        import torch  # noqa: F401
    except Exception:
        return False
    return True


def detect_device(requested: str) -> str:
    """auto -> 有 CUDA 用 cuda，否则 cpu。没有 torch 时一律 cpu。"""
    if requested == "cpu":
        return "cpu"
    try:
        import torch
    except Exception:
        return "cpu"
    if requested == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    return requested


@dataclass(frozen=True)
class ModelSpec:
    name: str
    size_mb: int
    base_score: float = 0.0
    pinned: bool = False
    note: str = ""


# 与 PLAN 第 4 节的模型清单一致；体积用于预算计算。
MODEL_SPECS: dict[str, ModelSpec] = {
    s.name: s
    for s in [
        ModelSpec("sr_swin2sr", 180, 1.0, note="Swin2SR 4x 超分"),
        ModelSpec("retouch", 200, 1.0, note="皮肤磨皮 / 去瑕疵"),
        ModelSpec("retinaface", 100, 1.0, note="人脸检测"),
        ModelSpec("face_parsing", 60, 0.6, note="人脸部件 19 类"),
        ModelSpec("grounding_dino", 690, 0.0, note="开放词汇定位，懒加载不预热"),
        ModelSpec("sam", 300, 0.0, note="SlimSAM 开放词汇分割，懒加载不预热"),
        ModelSpec("musiq", 104, 0.5, note="MUSIQ 质量评估，只作参考分"),
        ModelSpec("facemesh", 10, 0.5, note="468 点 + 虹膜"),
        ModelSpec("arcface", 13, 0.6, pinned=True, note="身份一致性闸门，始终热"),
        ModelSpec("gpen", 1070, 0.0, note="生成式人脸修复，agent 决定"),
    ]
}


def spec(name: str) -> ModelSpec:
    from .protocol import WorkerError

    try:
        return MODEL_SPECS[name]
    except KeyError:
        raise WorkerError("unknown_model", f"未知模型：{name}", "见 registry.MODEL_SPECS") from None
