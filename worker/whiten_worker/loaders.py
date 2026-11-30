"""模型加载器注册表。

阶段 2 全部是桩：没有 torch 也能把协议、池、队列跑通。真模型在阶段 4+ 逐步填进来，
每个加载器返回一个"句柄"，池只负责持有与淘汰，不关心句柄内部。
"""

from __future__ import annotations

import time
from typing import Any, Callable

from .registry import ModelSpec

Loader = Callable[[ModelSpec], Any]


def stub_loader(spec: ModelSpec) -> dict[str, Any]:
    """桩：模拟一次加载耗时，返回可辨识的句柄。"""
    time.sleep(0.002)
    return {"name": spec.name, "stub": True}


def build_loaders() -> dict[str, Loader]:
    """按阶段补：sr_swin2sr（阶段 4）/ retouch（5）/ facemesh（7）/ retinaface（10）...

    FaceMesh 走 cv2.dnn，不依赖 torch，所以无条件注册；torch 模型没有 torch 时
    安静跳过，协议与 QC 仍然可用。
    """
    from . import registry
    from .protocol import log

    loaders: dict[str, Loader] = {}

    try:
        from . import landmarks

        loaders["facemesh"] = landmarks.load
    except ImportError as exc:
        log(f"FaceMesh 加载器不可用（{exc}），将使用桩")

    try:
        from . import parse as face_parse

        loaders["face_parsing"] = face_parse.load
    except ImportError as exc:
        log(f"部件定位加载器不可用（{exc}），将使用桩")

    # ArcFace 走 onnxruntime，不依赖 torch；阶段 11 的身份闸门需要它常驻。
    try:
        from . import identity

        loaders["arcface"] = identity.load
    except ImportError as exc:
        log(f"身份一致性加载器不可用（{exc}），identity 将报模型不可用")

    if not registry.has_torch():
        return loaders

    try:
        from .models import sr_swin2sr

        loaders["sr_swin2sr"] = sr_swin2sr.load
    except ImportError as exc:  # transformers 没装
        log(f"超分加载器不可用（{exc}），将使用桩")

    try:
        from .models import retouch

        loaders["retouch"] = retouch.load
    except ImportError as exc:
        log(f"磨皮加载器不可用（{exc}），将使用桩")

    # MUSIQ 是可选增强：import 失败就让 quality 降级为手工指标（PLAN 6.2）。
    try:
        from . import qa

        loaders["musiq"] = qa.load
    except ImportError as exc:
        log(f"质量模型加载器不可用（{exc}），quality 将降级为手工指标")
    return loaders
