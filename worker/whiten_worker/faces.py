"""人脸检测（临时方案：OpenCV YuNet）。

正式方案是 RetinaFace（PLAN 表里的人脸检测模型），属于阶段 10。但磨皮从阶段 5
开始就需要人脸框，所以先接一个**体积 230KB 的 YuNet** 把链路跑通：
接口保持一致，阶段 10 换成 RetinaFace 时只替换本模块，调用方不用改。

为什么不用 Haar：OpenCV 5 已经把 `CascadeClassifier` 移除（`opencv 5.1` 实测没有
这个符号），而 YuNet 由 `cv2.FaceDetectorYN` 提供，两个平台一样能用，还能顺带
给出 5 点关键点（喂给 gate 的姿态/开眼判断）。

原则：检测不到就返回空列表，由上层报 `no_face`，绝不瞎猜一个框。
"""

from __future__ import annotations

import os
import threading
from pathlib import Path

import cv2
import numpy as np

MODEL_FILE = "face_detection_yunet_2023mar.onnx"
SCORE_THRESHOLD = 0.6

_LOCK = threading.Lock()
_DETECTOR: cv2.FaceDetectorYN | None = None
_DETECTOR_SIZE: tuple[int, int] | None = None


def _model_path() -> Path | None:
    raw = os.environ.get("WHITEN_MODELS_DIR")
    if not raw:
        return None
    path = Path(raw) / "face_detection" / MODEL_FILE
    return path if path.exists() else None


def available() -> bool:
    return _model_path() is not None and hasattr(cv2, "FaceDetectorYN")


def _detector(width: int, height: int):
    global _DETECTOR, _DETECTOR_SIZE
    with _LOCK:
        if _DETECTOR is None:
            path = _model_path()
            if path is None:
                return None
            _DETECTOR = cv2.FaceDetectorYN.create(
                str(path), "", (width, height), SCORE_THRESHOLD, 0.3, 50
            )
            _DETECTOR_SIZE = None
        if _DETECTOR_SIZE != (width, height):
            _DETECTOR.setInputSize((width, height))
            _DETECTOR_SIZE = (width, height)
        return _DETECTOR


def detect(bgr: np.ndarray, min_size: int = 40) -> list[dict]:
    """返回 [{"bbox": [x, y, w, h], "score", "landmarks"}]，按面积从大到小。"""
    if bgr.ndim == 2:
        bgr = cv2.cvtColor(bgr, cv2.COLOR_GRAY2BGR)
    height, width = bgr.shape[:2]

    detector = _detector(width, height)
    if detector is None:
        return []

    _, raw = detector.detect(bgr)
    if raw is None or len(raw) == 0:
        return []

    found: list[dict] = []
    for row in raw:
        x, y, w, h = [float(v) for v in row[:4]]
        score = float(row[-1])
        if score < SCORE_THRESHOLD or min(w, h) < min_size:
            continue
        landmarks = [[float(px), float(py)] for px, py in row[4:14].reshape(5, 2)]
        found.append(
            {
                "bbox": [int(round(x)), int(round(y)), int(round(w)), int(round(h))],
                "score": round(score, 4),
                "landmarks": landmarks,
                "source": "yunet",
            }
        )

    found.sort(key=lambda f: f["bbox"][2] * f["bbox"][3], reverse=True)
    return found


def pose_from_landmarks(landmarks: list[list[float]]) -> dict:
    """用 5 点估姿态：roll 来自眼睛连线，yaw 用鼻尖相对双眼中点的偏移近似。

    这是低成本的粗估，够 gate 判断"偏得太狠就别修"。精度不如 FaceMesh。
    """
    if not landmarks or len(landmarks) < 5:
        return {}
    left_eye, right_eye, nose, left_mouth, _right_mouth = landmarks[:5]

    dx = right_eye[0] - left_eye[0]
    dy = right_eye[1] - left_eye[1]
    roll = float(np.degrees(np.arctan2(dy, dx))) if (dx or dy) else 0.0

    eye_distance = float(np.hypot(dx, dy)) or 1.0
    mid_x = (left_eye[0] + right_eye[0]) / 2
    yaw_ratio = (nose[0] - mid_x) / (eye_distance / 2)
    yaw = float(np.degrees(np.arctan(yaw_ratio))) * 0.6

    mouth_width = abs(right_eye[0] - left_eye[0])
    return {
        "yaw": round(yaw, 1),
        "roll": round(roll, 1),
        "eye_distance": round(eye_distance, 2),
        "mouth_width": round(float(mouth_width), 2),
    }
