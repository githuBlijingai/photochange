"""FaceMesh 478 点 + 虹膜（ONNX，OpenCV DNN）。

阶段 7 的牙齿/眼白需要部件几何，而 YuNet 的 5 点不够（没有内唇轮廓和虹膜）。
这里接 MediaPipe Face Landmarker 的 ONNX 版本：

- 模型：`face_landmarker_Nx3x256x256.onnx`，478 点（468 网格 + 10 个虹膜点）；
- 来源：Google MediaPipe（Apache-2.0），ONNX 由 yakhyo/mediapipe-face-mesh-onnx
  导出并验证与官方实现一致；权重放在 `models/facemesh/`；
- 运行时：`cv2.dnn`，不装 onnxruntime，不装 mediapipe（后者会拉
  opencv-contrib-python，和 headless 版冲突）。Windows / Linux 同一套代码。

ROI 用 MediaPipe 的配方：以人脸框长边 ×1.5 的正方形、按双眼连线旋转，
直接 warp 到 256×256。这里的人脸框来自 YuNet；实测与 MediaPipe 自带
BlazeFace 的框有差异，但网格落点仍在 6% 脸宽内，够牙齿/眼白使用。

坐标约定：模型输出是 256 裁剪图的像素坐标；这里映射回整图像素，
`z` 也缩放到同一像素尺度。人脸存在分数是 logit，必须过 sigmoid。
"""

from __future__ import annotations

import math
import os
import threading
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from .protocol import WorkerError

MODEL_DIR = "facemesh"
MODEL_FILE = "face_landmarker_478.onnx"
INPUT_SIZE = 256
MARGIN = 0.25
LANDMARK_COUNT = 478
MIN_SCORE = 0.5

_LOCK = threading.Lock()
_NET: cv2.dnn.Net | None = None


def _model_path() -> Path | None:
    raw = os.environ.get("WHITEN_MODELS_DIR")
    if not raw:
        return None
    path = Path(raw) / MODEL_DIR / MODEL_FILE
    return path if path.exists() else None


def available() -> bool:
    return _model_path() is not None


def _load_net() -> cv2.dnn.Net:
    global _NET
    with _LOCK:
        if _NET is None:
            path = _model_path()
            if path is None:
                raise WorkerError(
                    "model_unavailable",
                    "FaceMesh 权重未安装",
                    f"把 {MODEL_FILE} 放到 models/{MODEL_DIR}/（见 docs/09-teeth-eyes.md）",
                )
            try:
                _NET = cv2.dnn.readNetFromONNX(str(path))
            except cv2.error as exc:
                raise WorkerError(
                    "model_unavailable", f"FaceMesh 权重无法加载：{exc}"
                ) from None
        return _NET


def load(_spec: Any = None) -> dict[str, Any]:
    """模型池加载器：返回句柄，池负责持有/淘汰。"""
    return {"name": "facemesh", "net": _load_net(), "stub": False}


def _net_from(handle: dict[str, Any] | None) -> cv2.dnn.Net:
    if handle and handle.get("net") is not None:
        return handle["net"]
    return _load_net()


def _roi_from_box(
    bbox_xyxy: tuple[float, float, float, float],
    keypoints: np.ndarray | None,
    margin: float = MARGIN,
) -> tuple[float, float, float, float]:
    x1, y1, x2, y2 = bbox_xyxy
    side = (1.0 + 2.0 * margin) * max(x2 - x1, y2 - y1)
    angle = 0.0
    if keypoints is not None and len(keypoints) >= 2:
        dx = float(keypoints[1][0] - keypoints[0][0])
        dy = float(keypoints[1][1] - keypoints[0][1])
        if abs(dx) + abs(dy) > 1e-6:
            angle = math.degrees(math.atan2(dy, dx))
    return (x1 + x2) / 2.0, (y1 + y2) / 2.0, side, angle


def _warp_roi(
    img: np.ndarray, roi: tuple[float, float, float, float], size: int = INPUT_SIZE
) -> tuple[np.ndarray, np.ndarray]:
    cx, cy, side, angle = roi
    side = max(1.0, side)
    matrix = cv2.getRotationMatrix2D((cx, cy), angle, size / side)
    matrix[0, 2] += size / 2.0 - cx
    matrix[1, 2] += size / 2.0 - cy
    crop = cv2.warpAffine(img, matrix, (size, size))
    return crop, cv2.invertAffineTransform(matrix)


def pose_from_points(points: np.ndarray) -> dict[str, float]:
    """从 478 点估 roll / yaw / 眼开合。够 gate 用，精度不如专门的姿态模型。"""
    left_iris = points[468, :2]
    right_iris = points[473, :2]
    dx, dy = right_iris[0] - left_iris[0], right_iris[1] - left_iris[1]
    roll = math.degrees(math.atan2(dy, dx))
    eye_distance = float(math.hypot(dx, dy)) or 1.0

    def dist(a: int, b: int) -> float:
        return float(np.linalg.norm(points[a, :2] - points[b, :2]))

    eye_open_a = dist(159, 145) / max(1e-6, dist(33, 133))
    eye_open_b = dist(386, 374) / max(1e-6, dist(263, 362))

    nose = points[1, :2]
    cheek_l = points[234, :2]
    cheek_r = points[454, :2]
    half_width = max(1e-6, abs(float(cheek_r[0] - cheek_l[0])) / 2.0)
    yaw = math.degrees(math.atan2(float(nose[0] - (cheek_l[0] + cheek_r[0]) / 2.0), half_width))

    return {
        "yaw": round(yaw, 1),
        "roll": round(roll, 1),
        "eye_open": round(min(eye_open_a, eye_open_b), 3),
        "eye_distance": round(eye_distance, 2),
    }


def predict_faces(
    img: np.ndarray,
    faces: list[dict],
    handle: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """对每张脸跑一次 FaceMesh，返回 478 点（整图像素坐标）+ 姿态。"""
    net = _net_from(handle)
    height, width = img.shape[:2]
    results: list[dict[str, Any]] = []

    for face in faces:
        box = face.get("bbox") or []
        if len(box) < 4:
            continue
        x, y, w, h = [float(v) for v in box[:4]]
        keypoints = face.get("landmarks")
        kp = np.asarray(keypoints, np.float32) if keypoints else None
        if kp is not None and len(kp) < 2:
            kp = None

        roi = _roi_from_box((x, y, x + w, y + h), kp)
        crop, inverse = _warp_roi(img, roi)
        rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        blob = np.transpose(rgb, (2, 0, 1))[None]

        net.setInput(blob)
        outputs = net.forward(net.getUnconnectedOutLayersNames())
        landmarks = np.asarray(outputs[0], np.float64)
        if landmarks.ndim != 3 or landmarks.shape[1] != LANDMARK_COUNT:
            raise WorkerError(
                "landmark_failed",
                f"FaceMesh 输出形状异常：{landmarks.shape}",
                "确认权重是 478 点的 face_landmarker",
            )
        logit = float(np.asarray(outputs[1]).ravel()[0])
        score = 1.0 / (1.0 + math.exp(-max(-60.0, min(60.0, logit))))

        points = landmarks[0]
        points[:, :2] = points[:, :2] @ inverse[:, :2].T + inverse[:, 2]
        points[:, 2] *= roi[2] / INPUT_SIZE
        points = points.astype(np.float32)

        if score < MIN_SCORE:
            continue
        # 极少数情况下模型会给出画面外的点；直接跳过，避免后续 mask 乱涂。
        if (
            float(points[:, 0].min()) < -width * 0.5
            or float(points[:, 0].max()) > width * 1.5
            or float(points[:, 1].min()) < -height * 0.5
            or float(points[:, 1].max()) > height * 1.5
        ):
            continue

        results.append(
            {
                "bbox": [int(round(x)), int(round(y)), int(round(w)), int(round(h))],
                "score": round(float(score), 4),
                "pose": pose_from_points(points),
                "points": points,
            }
        )

    if not results:
        raise WorkerError(
            "landmark_failed",
            "FaceMesh 没有产出可用的人脸关键点",
            "换一张正脸、清晰、无遮挡的照片；或先做超分",
        )
    return results
