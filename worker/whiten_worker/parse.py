"""人脸部件定位（BiSeNet 19 类 ONNX，走 cv2.dnn）。

为什么不按 PLAN 用 `jonathandinu/face-parsing`（SegFormer）：

- 实测权重 338MB（PLAN 估的 60MB 只是 b0 量级），512 输入在 4 核 CPU 上 9–13s；
- 它还需要 torchvision 的预处理路径，本环境没装，只能用 PIL 后备实现；
- 同类的 BiSeNet 19 类 ONNX 只有 53MB，512 输入 0.3–1.0s，`cv2.dnn` 直接跑，
  和 FaceMesh / YuNet 一样零新运行时依赖，权重也放得进 git。

类别表沿用 zllrunning/face-parsing 的 19 类顺序（BiSeNet 固定顺序，**不能按名字索引**）：

0 background 1 skin 2 l_brow 3 r_brow 4 l_eye 5 r_eye 6 eye_g(眼镜)
7 l_ear 8 r_ear 9 ear_r 10 nose 11 mouth(口腔) 12 u_lip 13 l_lip
14 neck 15 neck_l 16 cloth 17 hair 18 hat

部件是把类别合并出来的（`face` 由多个部件合成，见 PLAN 6.2）。
"""

from __future__ import annotations

import time
from typing import Any, Iterable

import cv2
import numpy as np

from .imageio import imread, imwrite

LABELS: tuple[str, ...] = (
    "background",
    "skin",
    "l_brow",
    "r_brow",
    "l_eye",
    "r_eye",
    "eye_g",
    "l_ear",
    "r_ear",
    "ear_r",
    "nose",
    "mouth",
    "u_lip",
    "l_lip",
    "neck",
    "neck_l",
    "cloth",
    "hair",
    "hat",
)

# 部件 -> 合并哪些类别。eye_g 是眼镜，单独留出来，不算进眼睛。
PARTS: dict[str, tuple[str, ...]] = {
    "skin": ("skin", "nose", "neck", "neck_l"),
    "face": (
        "skin",
        "nose",
        "l_eye",
        "r_eye",
        "l_brow",
        "r_brow",
        "u_lip",
        "l_lip",
        "mouth",
        "l_ear",
        "r_ear",
    ),
    "eyes": ("l_eye", "r_eye"),
    "brows": ("l_brow", "r_brow"),
    "lips": ("u_lip", "l_lip"),
    # 口腔：牙齿就在里面，但精细的牙齿 mask 仍用 landmarks 的内唇多边形（阶段 7）。
    "teeth": ("mouth",),
    "ears": ("l_ear", "r_ear", "ear_r"),
    "hair": ("hair",),
    "neck": ("neck", "neck_l"),
    "cloth": ("cloth",),
}

DEFAULT_PARTS = ("skin", "face", "eyes", "brows", "lips", "teeth", "hair", "neck")

_INPUT_SIZE = 512
_MEAN = np.array([0.485, 0.456, 0.406], np.float32) * 255.0
_STD = np.array([0.229, 0.224, 0.225], np.float32) * 255.0

_INDEX = {name: i for i, name in enumerate(LABELS)}


def load(spec: Any = None, models_dir: Any = None) -> dict[str, Any]:
    """池加载器：读 ONNX 并做一次预热（首次前向有 0.2s 左右的一次性开销）。"""
    import os
    from pathlib import Path

    raw = models_dir or os.environ.get("WHITEN_MODELS_DIR")
    if not raw:
        from .protocol import WorkerError

        raise WorkerError(
            "model_missing",
            "部件定位需要 WHITEN_MODELS_DIR",
            "Rust 侧启动 worker 时会注入该变量",
        )
    path = Path(raw) / "face_parsing" / "face_parser_bisenet.onnx"
    if not path.exists():
        from .protocol import WorkerError

        raise WorkerError(
            "model_missing",
            f"部件定位权重不存在：{path}",
            "放到 models/face_parsing/face_parser_bisenet.onnx（见 docs/11）",
        )
    net = cv2.dnn.readNetFromONNX(str(path))
    net.setPreferableBackend(cv2.dnn.DNN_BACKEND_OPENCV)
    net.setPreferableTarget(cv2.dnn.DNN_TARGET_CPU)
    # 预热：让第一次真实请求不背 OpenCV 的层初始化开销。
    blank = np.zeros((_INPUT_SIZE, _INPUT_SIZE, 3), np.uint8)
    _forward(net, blank)
    return {"net": net, "path": str(path)}


def _blob(image_bgr: np.ndarray) -> np.ndarray:
    resized = cv2.resize(image_bgr, (_INPUT_SIZE, _INPUT_SIZE), interpolation=cv2.INTER_LINEAR)
    rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB).astype(np.float32)
    return ((rgb - _MEAN) / _STD).transpose(2, 0, 1)[None]


def _forward(net: Any, image_bgr: np.ndarray) -> np.ndarray:
    net.setInput(_blob(image_bgr))
    out = net.forward()
    out = np.asarray(out)
    if out.ndim != 4 or out.shape[1] != len(LABELS):
        raise ValueError(f"部件定位输出形状异常：{out.shape}")
    return out


def predict(handle: dict[str, Any], image_bgr: np.ndarray) -> np.ndarray:
    """返回与输入同尺寸的类别图（uint8，值就是 LABELS 的下标）。"""
    h, w = image_bgr.shape[:2]
    logits = _forward(handle["net"], image_bgr)[0]
    labels = logits.argmax(0).astype(np.uint8)
    return cv2.resize(labels, (w, h), interpolation=cv2.INTER_NEAREST)


def _largest_component(mask: np.ndarray) -> np.ndarray:
    """去掉零星噪点：只留最大连通域（PLAN 6.2 的 parse 要求）。"""
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    if count <= 1:
        return mask
    # 0 是背景，跳过
    areas = stats[1:, cv2.CC_STAT_AREA]
    keep = int(np.argmax(areas)) + 1
    return np.where(labels == keep, 255, 0).astype(np.uint8)


def part_mask(labels: np.ndarray, part: str, *, feather: bool = True) -> np.ndarray:
    """部件二值 mask：合并类别 → 最大连通域 → 膨胀 3px → 羽化。"""
    names = PARTS.get(part)
    if names is None:
        raise KeyError(part)
    raw = np.zeros(labels.shape, np.uint8)
    for name in names:
        raw[labels == _INDEX[name]] = 255
    if not raw.any():
        return raw
    raw = _largest_component(raw)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    raw = cv2.dilate(raw, kernel, iterations=1)
    if feather:
        # 羽化只影响边缘取值；QC 用 >127 判定，所以不会把 ROI 撑大很多。
        raw = cv2.GaussianBlur(raw, (0, 0), 1.5)
    return raw


def parse_parts(
    handle: dict[str, Any],
    image_path: str,
    mask_dir: str,
    parts: Iterable[str] | None = None,
) -> dict[str, Any]:
    """跑一次定位，写出各部件 mask，返回覆盖率与路径。

    文件名格式 `parse_<part>.png`，不带产物序号——它不是某个产物的派生物，
    而是这张图当前内容的一份标注。
    """
    import os

    requested = list(parts) if parts else list(DEFAULT_PARTS)
    unknown = [p for p in requested if p not in PARTS]
    if unknown:
        raise ValueError(f"未知部件：{', '.join(unknown)}；可用：{', '.join(PARTS)}")

    started = time.monotonic()
    image = imread(image_path)
    labels = predict(handle, image)
    total = labels.size

    label_ratio = {}
    counts = np.bincount(labels.reshape(-1), minlength=len(LABELS))
    for i, name in enumerate(LABELS):
        ratio = float(counts[i]) / total if i < len(counts) else 0.0
        if ratio > 0:
            label_ratio[name] = round(ratio, 4)

    os.makedirs(mask_dir, exist_ok=True)
    result: dict[str, Any] = {}
    for part in requested:
        mask = part_mask(labels, part)
        pixels = int((mask > 127).sum())
        path = os.path.join(mask_dir, f"parse_{part}.png")
        imwrite(path, mask)
        result[part] = {
            "path": path,
            "coverage": round(pixels / total, 4),
            "pixels": pixels,
        }

    return {
        "parts": result,
        "labels": label_ratio,
        "width": int(image.shape[1]),
        "height": int(image.shape[0]),
        "timings": {"sec": round(time.monotonic() - started, 3)},
    }
