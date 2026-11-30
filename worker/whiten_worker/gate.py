"""出图前的门禁：在动手之前判断"这张脸能不能修"。

不检测人脸（检测属于阶段 10），只做策略判断：人脸框与姿态由上游给，清晰度与
占比本地算。三档结论：

- `pass`：照常走；
- `warn`：照常走，但带 warnings（例如偏侧 18°，部件 mask 可能偏移）；
- `reject`：直接拒绝，给出替代建议——这一步省下的时间比事后返工多得多。
"""

from __future__ import annotations

import cv2
import numpy as np

from . import metrics
from .imageio import imread, to_gray

DEFAULTS = {
    # 人脸框短边低于这个像素数，磨皮会把五官一起糊掉
    "min_face_short_side": 120,
    # 短边 / 画面长边，低于 3% 的图先别修，去超分或者换图
    "min_face_ratio": 0.03,
    "max_yaw_deg": 25.0,
    "max_roll_deg": 20.0,
    "min_eye_open": 0.35,
    # 人脸 ROI 的 Laplacian 方差，糊到一定程度修出来也是糊的
    "min_sharpness": 60.0,
}


def _check(name: str, status: str, value=None, threshold=None, hint=None) -> dict:
    return {
        "name": name,
        "status": status,
        "value": value,
        "threshold": threshold,
        "hint": hint,
    }


def _largest(faces: list[dict]) -> dict:
    def area(f: dict) -> float:
        bbox = f.get("bbox") or [0, 0, 0, 0]
        return float(bbox[2]) * float(bbox[3])

    return max(faces, key=area)


def evaluate(
    image_path: str,
    faces: list[dict] | None = None,
    thresholds: dict | None = None,
    pose: dict | None = None,
) -> dict:
    cfg = {**DEFAULTS, **(thresholds or {})}
    img = imread(image_path)
    height, width = img.shape[:2]
    long_side = max(width, height)
    checks: list[dict] = []
    warnings: list[str] = []

    faces = faces or []
    if not faces:
        checks.append(
            _check(
                "face_present",
                "fail",
                value=0,
                threshold=1,
                hint="没有提供人脸框；人脸检测模型属于阶段 10，当前需要上游传入",
            )
        )
        return {
            "verdict": "reject",
            "warnings": ["未检测到人脸，拒绝执行人脸相关操作"],
            "checks": checks,
            "width": width,
            "height": height,
        }

    checks.append(_check("face_present", "pass", value=len(faces), threshold=1))

    face = _largest(faces)
    x, y, w, h = [int(round(v)) for v in (face.get("bbox") or [0, 0, 0, 0])]
    x = max(0, min(x, width - 1))
    y = max(0, min(y, height - 1))
    w = max(1, min(w, width - x))
    h = max(1, min(h, height - y))

    short_side = min(w, h)
    ratio = short_side / float(long_side) if long_side else 0.0
    area_ok = short_side >= cfg["min_face_short_side"] and ratio >= cfg["min_face_ratio"]
    checks.append(
        _check(
            "face_area",
            "pass" if area_ok else "fail",
            value={"short_side": short_side, "ratio": round(ratio, 4)},
            threshold={
                "min_short_side": cfg["min_face_short_side"],
                "min_ratio": cfg["min_face_ratio"],
            },
            hint=None
            if area_ok
            else f"人脸短边 {short_side}px、占长边 {ratio * 100:.1f}%，太小，先超分或换图",
        )
    )
    if not area_ok:
        warnings.append("人脸太小，磨皮/美白只会糊成一片")

    # 清晰度：人脸 ROI 的 Laplacian 方差
    crop = to_gray(img[y : y + h, x : x + w])
    sharpness = metrics.laplacian_var(crop)
    sharp_ok = sharpness >= cfg["min_sharpness"]
    checks.append(
        _check(
            "sharpness",
            "pass" if sharp_ok else "warn",
            value=round(sharpness, 2),
            threshold=cfg["min_sharpness"],
            hint=None if sharp_ok else "人脸偏糊；要不要修由 agent 决定，修之前先考虑 restore",
        )
    )
    if not sharp_ok:
        warnings.append("人脸清晰度偏低，修复类操作可能写上不存在的细节")

    # 姿态与开合：优先用调用方传进来的 FaceMesh 结果，其次看人脸字典上的字段。
    pose = pose or face.get("pose") or {}
    yaw = pose.get("yaw")
    roll = pose.get("roll")
    if yaw is None and roll is None:
        checks.append(_check("pose", "skipped", hint="没有姿态数据（FaceMesh 未接入）"))
    else:
        yaw = float(yaw or 0.0)
        roll = float(roll or 0.0)
        pose_ok = abs(yaw) <= cfg["max_yaw_deg"] and abs(roll) <= cfg["max_roll_deg"]
        checks.append(
            _check(
                "pose",
                "pass" if pose_ok else "warn",
                value={"yaw": round(yaw, 1), "roll": round(roll, 1)},
                threshold={"max_yaw": cfg["max_yaw_deg"], "max_roll": cfg["max_roll_deg"]},
                hint=None if pose_ok else f"偏侧 {yaw:.0f}°，部件 mask 可能偏移",
            )
        )
        if not pose_ok:
            warnings.append(f"人脸偏侧 {yaw:.0f}°，牙齿/眼白定位会偏")

    # 眼开合跟 pose 一起来自 FaceMesh；也允许直接挂在人脸字典上。
    eye_open = pose.get("eye_open")
    if eye_open is None:
        eye_open = face.get("eye_open")
    if eye_open is None:
        checks.append(_check("eye_open", "skipped", hint="没有开合数据（FaceMesh 未接入）"))
    else:
        eye_ok = float(eye_open) >= cfg["min_eye_open"]
        checks.append(
            _check(
                "eye_open",
                "pass" if eye_ok else "warn",
                value=round(float(eye_open), 3),
                threshold=cfg["min_eye_open"],
                hint=None if eye_ok else "眼睛偏闭，亮眼功能效果会打折",
            )
        )

    hard_fail = any(c["status"] == "fail" for c in checks)
    soft_warn = any(c["status"] == "warn" for c in checks)
    verdict = "reject" if hard_fail else ("warn" if soft_warn else "pass")

    return {
        "verdict": verdict,
        "warnings": warnings,
        "checks": checks,
        "width": width,
        "height": height,
    }

def face_sharpness(image_path: str, bbox: list[float]) -> float:
    img = imread(image_path)
    height, width = img.shape[:2]
    x, y, w, h = [int(round(v)) for v in bbox]
    x = max(0, min(x, width - 1))
    y = max(0, min(y, height - 1))
    w = max(1, min(w, width - x))
    h = max(1, min(h, height - y))
    return metrics.laplacian_var(cv2.cvtColor(img[y : y + h, x : x + w], cv2.COLOR_BGR2GRAY))
