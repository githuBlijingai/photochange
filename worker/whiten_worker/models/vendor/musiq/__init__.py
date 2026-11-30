"""MUSIQ（多尺度图像质量 Transformer）的本地化实现。

代码来自 IQA-PyTorch（`pyiqa`，Apache-2.0）：
- `arch.py`       ← pyiqa/archs/musiq_arch.py（去掉 registry 与权重 URL 表，改成显式 load）
- `padding.py`    ← pyiqa/matlab_utils/padding.py
- `multiscale.py` ← pyiqa/data/multiscale_trans_util.py
- `util.py`       ← pyiqa/archs/arch_util.py 里的 `dist_to_mos`

为什么 vendor 而不是 `pip install pyiqa`：pyiqa 的依赖会拉 `opencv-python`（非 headless，
和项目的 headless 版抢 `cv2`）以及 torchvision（与当前 torch 构建二进制不兼容）。
这里只保留纯 PyTorch 的部分，权重单独放在 `models/musiq/`。

模型输入：**0–1 的 BGR→RGB 张量 (1,3,H,W)**，forward 内部自己归一化到 [-1,1]。
输出：MOS 分数（KonIQ-10k 尺度，约 0–100，越高越好；不是闸门，只作参考）。
"""

from __future__ import annotations

import os
import threading
from pathlib import Path
from typing import Any

import numpy as np

WEIGHT_NAME = "musiq_koniq_ckpt-e95806b9.pth"
WEIGHT_URL = (
    "https://huggingface.co/chaofengc/IQA-PyTorch-Weights/resolve/main/"
    "musiq_koniq_ckpt-e95806b9.pth"
)
_LOCK = threading.Lock()


def weight_path(models_dir: str | Path | None = None) -> Path:
    raw = models_dir or os.environ.get("WHITEN_MODELS_DIR")
    if not raw:
        raise RuntimeError("MUSIQ 需要 WHITEN_MODELS_DIR（Rust 启动 worker 时注入）")
    return Path(raw) / "musiq" / WEIGHT_NAME


def load(models_dir: str | Path | None = None) -> dict[str, Any]:
    """加载权重并返回句柄。缺权重时抛 WorkerError，让 qa 走降级分支。"""
    import torch

    from ....protocol import WorkerError

    from .arch import MUSIQ

    path = weight_path(models_dir)
    if not path.exists():
        raise WorkerError(
            "model_unavailable",
            f"MUSIQ 权重不存在：{path}",
            f"下载 {WEIGHT_URL} 到 models/musiq/（约 104MB，未入库）",
        )
    with _LOCK:
        model = MUSIQ(pretrained=False, pretrained_model_path=None)
        state = torch.load(str(path), map_location="cpu", weights_only=True)
        if isinstance(state, dict) and "params" in state:
            state = state["params"]
        model.load_state_dict(state, strict=True)
        model.eval()
    return {"model": model, "path": str(path), "weight_mb": round(path.stat().st_size / 1048576)}


def score(handle: dict[str, Any], image_bgr: np.ndarray) -> float:
    """对一张 BGR uint8 图打分（KonIQ 尺度）。"""
    import torch

    model = handle["model"]
    rgb = image_bgr[:, :, ::-1].astype(np.float32) / 255.0
    tensor = torch.from_numpy(np.ascontiguousarray(rgb)).permute(2, 0, 1).unsqueeze(0)
    with torch.inference_mode():
        value = model(tensor)
    return float(np.asarray(value.detach().cpu()).reshape(-1)[0])
