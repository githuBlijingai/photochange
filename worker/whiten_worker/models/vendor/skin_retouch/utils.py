"""ROI 与混合图的辅助函数。

vendored from ModelScope `skin_retouching/utils.py`（Apache-2.0）。
`gen_diffuse_mask` 原版是 500×500 的 Python 双循环，这里改成向量化，结果等价。

`whiten_img` 没有搬过来：美白由我们自己实现（PLAN 6.2），不走这条 TF 来源的分支。
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F


def get_crop_bbox(detecting_results, enlarge_ratio: float = 1.5) -> list[dict]:
    """人脸框扩成正方形 ROI。detecting_results 里每条至少要有 bbox。"""
    boxes = []
    for anno in detecting_results:
        if anno.get("score") == -1:
            break
        boxes.append(
            {"x1": anno["bbox"][0], "y1": anno["bbox"][1], "x2": anno["bbox"][2], "y2": anno["bbox"][3]}
        )

    suitable = []
    for face in boxes:
        width = abs(face["x2"] - face["x1"])
        height = abs(face["y2"] - face["y1"])
        cx = (face["x1"] + face["x2"]) / 2
        cy = (face["y1"] + face["y2"]) / 2
        side = int(enlarge_ratio * max(width, height))
        suitable.append(
            {
                "x1": int(cx - side / 2),
                "x2": int(cx + side / 2),
                "y1": int(cy - side / 2),
                "y2": int(cy + side / 2),
            }
        )
    return suitable


def get_roi_without_padding(img: np.ndarray, bbox: dict):
    crop_t = max(bbox["y1"], 0)
    crop_b = min(bbox["y2"], img.shape[0])
    crop_l = max(bbox["x1"], 0)
    crop_r = min(bbox["x2"], img.shape[1])
    roi = img[crop_t:crop_b, crop_l:crop_r]
    return roi, 0, [crop_t, crop_b, crop_l, crop_r]


def roi_to_tensor(img: np.ndarray) -> torch.Tensor:
    return torch.from_numpy(img.transpose((2, 0, 1)))[None, ...]


def preprocess_roi(img: torch.Tensor) -> torch.Tensor:
    """[0,255] -> [-1,1]"""
    img = img.float() / 255.0
    return (img - 0.5) * 2


def smooth_border_mg(diffuse_mask: torch.Tensor, mg: torch.Tensor) -> torch.Tensor:
    """边缘扩散：把混合图在 ROI 边界上渐变到 0.5（等于不改），避免贴回去出现方块边。"""
    mg = mg - 0.5
    diffuse = F.interpolate(diffuse_mask, mg.shape[:2], mode="bilinear")[0].permute(1, 2, 0)
    mg = mg * diffuse
    return mg + 0.5


def gen_diffuse_mask(out_channels: int = 3, mask_size: int = 500, diffuse_width: int = 20) -> np.ndarray:
    """500×500 的边缘渐变掩膜，向量化实现（与原版逐像素结果一致）。"""
    axis = np.ones(mask_size, dtype=np.float32)

    ramp = np.arange(mask_size, dtype=np.float32) / float(diffuse_width)
    ramp = np.clip(ramp, 0.0, 1.0)
    axis = np.minimum(axis, ramp)
    axis = np.minimum(axis, ramp[::-1])

    mask = np.minimum(axis[None, :], axis[:, None])
    return np.dstack([mask] * out_channels)
