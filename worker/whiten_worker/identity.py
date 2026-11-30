"""身份一致性：ArcFace ONNX（`w600k_mbf`，13MB）。

用途是把"还是不是同一个人"变成可核对的数字：同一人不同图余弦高，不同人低。
它本身**不做通过/不通过**的业务判断，只给 `cosine` 与 `aligned`；阈值由调用方
（Rust 的 restore 闸门、rt CLI、记忆层）决定。

为什么是 ONNX 而不是 `insightface` 包：后者带 C 扩展，在 Windows + numpy 2 上
编译坑多。这里只下 13MB 的 `w600k_mbf.onnx`，用 `onnxruntime` 跑；5 点相似变换
（Umeyama）用 numpy 自己实现，不引入 scipy / skimage。

对齐流程：
1. YuNet 取最大人脸与 5 点；
2. FaceMesh 估 yaw；偏侧过度或 FaceMesh 不可用时判 `aligned:false`，
   **绝不假报通过**（PLAN 第 11 节风险表）；
3. 5 点 → ArcFace 标准 112×112 模板的相似变换，`cv2.warpAffine`；
4. RGB、`(x-127.5)/127.5`、NCHW → ONNX → 512 维 embedding，L2 归一化；
5. 取点积即余弦。
"""

from __future__ import annotations

import os
import threading
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from . import faces, imageio, landmarks
from .protocol import WorkerError

MODEL_DIR = "arcface"
MODEL_FILE = "w600k_mbf.onnx"
INPUT_SIZE = 112
EMBEDDING_DIM = 512

# ArcFace 官方 112×112 模板（5 点：左眼、右眼、鼻尖、左嘴角、右嘴角，图像坐标）。
ARCFACE_TEMPLATE = np.array(
    [
        [38.2946, 51.6963],
        [73.5318, 51.5014],
        [56.0252, 71.7366],
        [41.5493, 92.3655],
        [70.7299, 92.2041],
    ],
    dtype=np.float64,
)

# 同一人的余弦下限。PLAN 7.6：restore 之后 identity < 0.72 自动回退指针。
DEFAULT_PASS_THRESHOLD = 0.72


def pass_threshold() -> float:
    """业务阈值只留一处：默认 0.72，阶段 16 回标时可用环境变量覆盖。

    Rust 侧不重复写死阈值，直接用 identity 返回的 `pass` / `threshold`。
    """
    raw = os.environ.get("WHITEN_IDENTITY_THRESHOLD", "").strip()
    try:
        value = float(raw) if raw else DEFAULT_PASS_THRESHOLD
    except ValueError:
        value = DEFAULT_PASS_THRESHOLD
    if not (0.0 <= value <= 1.0):
        return DEFAULT_PASS_THRESHOLD
    return value


PASS_THRESHOLD = DEFAULT_PASS_THRESHOLD

# 偏侧超过这个角度时，5 点本身已经不可靠，宁可不给结论。
MAX_YAW_DEG = 45.0
# 112 的裁片来自小于这个短边的人脸时，等于放大糊图，不可信。
MIN_FACE_PX = 48

_LOCK = threading.Lock()
_SESSION: Any | None = None
_INPUT_NAME: str | None = None


def _model_path() -> Path | None:
    raw = os.environ.get("WHITEN_MODELS_DIR")
    if not raw:
        return None
    path = Path(raw) / MODEL_DIR / MODEL_FILE
    return path if path.exists() else None


def available() -> bool:
    return _model_path() is not None


def _load_session() -> Any:
    global _SESSION, _INPUT_NAME
    with _LOCK:
        if _SESSION is not None:
            return _SESSION
        path = _model_path()
        if path is None:
            raise WorkerError(
                "model_unavailable",
                "ArcFace 权重未安装",
                f"把 {MODEL_FILE} 放到 models/{MODEL_DIR}/（13MB，仓库里已带）",
            )
        try:
            import onnxruntime as ort
        except ImportError as exc:  # pragma: no cover - 依赖缺失时给明确提示
            raise WorkerError(
                "model_unavailable",
                f"缺少 onnxruntime：{exc}",
                "cd worker && ../.venv/bin/pip install onnxruntime",
            ) from None

        options = ort.SessionOptions()
        options.log_severity_level = 3
        options.intra_op_num_threads = max(1, min(4, _physical_cores()))
        try:
            session = ort.InferenceSession(
                str(path), sess_options=options, providers=["CPUExecutionProvider"]
            )
        except Exception as exc:
            raise WorkerError("model_unavailable", f"ArcFace 权重无法加载：{exc}") from None
        _SESSION = session
        _INPUT_NAME = session.get_inputs()[0].name
        return session


def _physical_cores() -> int:
    """只用于 ONNX 线程数；拿不到就退回 1，不做平台专属探测。"""
    try:
        import psutil

        return int(psutil.cpu_count(logical=False) or 1)
    except Exception:
        return 1


def load(_spec: Any = None) -> dict[str, Any]:
    """模型池加载器：返回句柄，池负责持有/淘汰。"""
    session = _load_session()
    return {"name": "arcface", "session": session, "stub": False}


def _session_from(handle: dict[str, Any] | None) -> Any:
    if handle and handle.get("session") is not None:
        return handle["session"]
    return _load_session()


def similarity_transform(src: np.ndarray, dst: np.ndarray = ARCFACE_TEMPLATE) -> np.ndarray:
    """Umeyama 相似变换：把 5 点 `src` 映射到 `dst`，返回 2×3 仿射矩阵。

    只做旋转 + 等比缩放 + 平移（4 自由度），不引入剪切——人脸对齐用仿射会把
    轻微的 3D 偏转放大成五官拉伸。
    """
    src = np.asarray(src, dtype=np.float64)
    dst = np.asarray(dst, dtype=np.float64)
    if src.shape != dst.shape or src.ndim != 2 or src.shape[1] != 2 or src.shape[0] < 3:
        raise ValueError(f"相似变换需要同形状的二维点集，实际 {src.shape} vs {dst.shape}")

    count = src.shape[0]
    src_mean = src.mean(axis=0)
    dst_mean = dst.mean(axis=0)
    src_d = src - src_mean
    dst_d = dst - dst_mean

    cov = dst_d.T @ src_d / count
    u, s, vt = np.linalg.svd(cov)
    d = float(np.sign(np.linalg.det(u @ vt)))
    d_mat = np.diag([1.0, d])
    rotation = u @ d_mat @ vt

    variance = float((src_d**2).sum() / count)
    scale = float((s * np.diag(d_mat)).sum() / variance) if variance > 1e-12 else 1.0
    translation = dst_mean - scale * rotation @ src_mean

    matrix = np.eye(3, dtype=np.float64)
    matrix[:2, :2] = scale * rotation
    matrix[:2, 2] = translation
    return matrix[:2]


def align(bgr: np.ndarray, keypoints: np.ndarray) -> np.ndarray:
    """按 5 点把脸校正成 112×112（BGR），返回裁片。"""
    matrix = similarity_transform(keypoints)
    return cv2.warpAffine(
        bgr,
        matrix,
        (INPUT_SIZE, INPUT_SIZE),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REPLICATE,
    )


def embed(crop: np.ndarray, handle: dict[str, Any] | None = None) -> np.ndarray:
    """112×112 BGR 裁片 → 512 维 L2 归一化 embedding。"""
    if crop.ndim == 2:
        crop = cv2.cvtColor(crop, cv2.COLOR_GRAY2BGR)
    rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB).astype(np.float32)
    blob = (rgb - 127.5) / 127.5
    blob = np.transpose(blob, (2, 0, 1))[None]

    session = _session_from(handle)
    input_name = _INPUT_NAME or session.get_inputs()[0].name
    output = session.run(None, {input_name: blob})[0]
    vector = np.asarray(output, dtype=np.float32).reshape(-1)
    if vector.size != EMBEDDING_DIM:
        raise WorkerError(
            "identity_failed",
            f"ArcFace 输出维度异常：{vector.size}（期望 {EMBEDDING_DIM}）",
            "确认权重是 w600k_mbf.onnx",
        )
    norm = float(np.linalg.norm(vector))
    if not np.isfinite(norm) or norm < 1e-6:
        raise WorkerError("identity_failed", "ArcFace embedding 范数异常")
    return vector / norm


def face_hash(vector: np.ndarray, bits: int = 512) -> str:
    """把 embedding 的符号位打包成十六进制串。

    只用于"同一人不同照片"的近似索引：**不存图，也不存 embedding 本身**。
    比精确哈希宽松，Hamming 距离可比较；实际阈值等记忆层接入时再标。
    """
    vector = np.asarray(vector, dtype=np.float32).reshape(-1)
    if vector.size < bits:
        raise ValueError(f"embedding 只有 {vector.size} 维，不够 {bits} 位")
    signs = vector[:bits] >= 0
    return np.packbits(signs).tobytes().hex()


def _pose(bgr: np.ndarray, face: dict, facemesh_handle: dict | None) -> tuple[float | None, float | None, str | None]:
    """用 FaceMesh 估 yaw / roll。失败时返回原因，不猜。"""
    try:
        predicted = landmarks.predict_faces(bgr, [face], handle=facemesh_handle)
    except WorkerError as exc:
        return None, None, exc.message
    except Exception as exc:  # 关键点模型的问题不能把 identity 整体带崩
        return None, None, f"{type(exc).__name__}: {exc}"
    if not predicted:
        return None, None, "FaceMesh 没有给出该人脸的姿态"
    pose = predicted[0].get("pose") or {}
    return pose.get("yaw"), pose.get("roll"), None


def _analyze_side(
    bgr: np.ndarray,
    facemesh_handle: dict | None,
    handle: dict | None,
) -> dict[str, Any]:
    detected = faces.detect(bgr)
    if not detected:
        return {"aligned": False, "reason": "no_face"}

    face = detected[0]
    bbox = face.get("bbox") or [0, 0, 0, 0]
    face_px = int(min(bbox[2], bbox[3])) if len(bbox) >= 4 else 0
    if face_px < MIN_FACE_PX:
        return {
            "aligned": False,
            "reason": "too_small",
            "bbox": bbox,
            "det_score": face.get("score"),
            "face_px": face_px,
        }

    yaw, roll, pose_error = _pose(bgr, face, facemesh_handle)
    if pose_error is not None:
        return {
            "aligned": False,
            "reason": "pose_unavailable",
            "detail": pose_error,
            "bbox": bbox,
            "det_score": face.get("score"),
            "face_px": face_px,
        }
    if abs(float(yaw or 0.0)) > MAX_YAW_DEG:
        return {
            "aligned": False,
            "reason": "pose",
            "bbox": bbox,
            "det_score": face.get("score"),
            "face_px": face_px,
            "yaw": yaw,
            "roll": roll,
        }

    keypoints = np.asarray(face.get("landmarks"), dtype=np.float32)
    if keypoints.shape != (5, 2):
        return {
            "aligned": False,
            "reason": "landmark_bad",
            "bbox": bbox,
            "det_score": face.get("score"),
            "face_px": face_px,
            "yaw": yaw,
            "roll": roll,
        }

    try:
        vector = embed(align(bgr, keypoints), handle)
    except WorkerError:
        raise
    except Exception as exc:
        raise WorkerError("identity_failed", f"ArcFace 推理失败：{exc}") from None

    return {
        "aligned": True,
        "reason": None,
        "bbox": bbox,
        "det_score": face.get("score"),
        "face_px": face_px,
        "yaw": yaw,
        "roll": roll,
        "face_hash": face_hash(vector),
        "embedding_dim": int(vector.size),
        "_vector": vector,
    }


def compare(
    a_path: str,
    b_path: str,
    handle: dict[str, Any] | None = None,
    facemesh_handle: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """两张图的身份余弦。

    任一侧无法对齐时 `aligned:false`、`cosine:null`、`verdict:"degraded"`，
    调用方必须把它当"没有结论"，不能当通过。
    """
    started = time.perf_counter()
    try:
        a_image = imageio.imread(a_path)
        b_image = imageio.imread(b_path)
    except FileNotFoundError as exc:
        raise WorkerError("not_found", str(exc)) from None
    except Exception as exc:
        raise WorkerError("identity_failed", f"读取图片失败：{exc}") from None

    side_a = _analyze_side(a_image, facemesh_handle, handle)
    side_b = _analyze_side(b_image, facemesh_handle, handle)

    vector_a = side_a.pop("_vector", None)
    vector_b = side_b.pop("_vector", None)
    both_aligned = bool(side_a["aligned"] and side_b["aligned"])

    cosine: float | None = None
    if both_aligned and vector_a is not None and vector_b is not None:
        cosine = float(np.dot(vector_a, vector_b))

    if not both_aligned:
        failing = "a" if not side_a["aligned"] else "b"
        reason = side_a["reason"] if failing == "a" else side_b["reason"]
        verdict = "degraded"
        passed = False
    else:
        failing = None
        reason = None
        threshold = pass_threshold()
        passed = bool(cosine is not None and cosine >= threshold)
        verdict = "pass" if passed else "fail"

    result: dict[str, Any] = {
        "cosine": None if cosine is None else round(cosine, 4),
        "pass": passed,
        "aligned": both_aligned,
        "degraded": not both_aligned,
        "verdict": verdict,
        "threshold": pass_threshold(),
        "reason": reason,
        "failing_side": failing,
        "model": f"{MODEL_DIR}/{MODEL_FILE}",
        "elapsed_ms": int(round((time.perf_counter() - started) * 1000)),
        "a": side_a,
        "b": side_b,
    }
    return result
