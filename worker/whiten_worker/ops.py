"""影调 / 色彩 / 美白算子的统一入口。纯 numpy + cv2，不加载任何模型。

统一签名（PLAN 5.2）：`out = img*(1-m) + op(img)*m`，`m` 是羽化后的区域掩膜。
实现上把 `strength` 做进算子内部，`m` 只负责"改哪里"，两部分互不干扰：
`strength=0` 必须逐像素等于原图，`m=0` 的区域也必须逐像素等于原图。

两个容易踩的坑，这里都按硬规矩处理：

1. **OpenCV 浮点色彩约定**：`cv2.cvtColor` 对 float32 输入要求 BGR 在 0..1，
   输出的 Lab 是 L∈[0,100]、a/b∈[-127,127]；uint8 则是 0..255。两者不能混。
2. **浮点色彩往返有 ±1 误差**：即使掩膜外权重为 0，`BGR→Lab→BGR` 也会让个别
   像素差 1。所以最终合成用"掩膜内取结果、掩膜外整像素拷贝原图"，
   保证 `roi_outside_identical` 硬断言成立。

阶段 7 后开放 18 个算子（含牙齿/眼白）；`blemish_remove` 依赖 RetouchNet 的
inpaint，`crop` / `rotate` 是几何算子，留到后续阶段，现在明确报
`not_implemented`，不静默空转。
"""

from __future__ import annotations

import math
import time
from typing import Any

import cv2
import numpy as np

from . import landmarks, metrics, teeth, whiten
from .imageio import (
    from_hsv_float,
    from_lab_float,
    imread,
    imwrite,
    to_hsv_float,
    to_lab_float,
)
from .protocol import WorkerError

# 默认参数在 whiten.py 里，这里只做转发，避免两处各写一份。
DEFAULT_WHITEN_STRENGTH = whiten.DEFAULT_WHITEN_STRENGTH

SIGNED_OPS = {"temperature", "tint"}

SUPPORTED = {
    "brighten",
    "curve",
    "levels",
    "contrast",
    "dodge",
    "burn",
    "saturate",
    "temperature",
    "tint",
    "hsl",
    "whiten",
    "teeth_whiten",
    "eye_brighten",
    "clarity",
    "texture",
    "sharpen",
    "denoise",
    "smooth",
}

# 参数拼错不能静默不生效——这类"跑通但什么都没干"的 bug 最难查。
ALLOWED_OPTIONS: dict[str, set[str]] = {
    "hsl": {"hue", "width", "shift"},
}

DEFAULT_CURVE = [(0.0, 0.0), (0.35, 0.40), (0.7, 0.75), (1.0, 1.0)]


# ---------- 基础工具 ----------


def _clamp01(v: float) -> float:
    if not math.isfinite(v):
        return 0.0
    return min(1.0, max(0.0, v))


def _signed(v: float) -> float:
    if not math.isfinite(v):
        return 0.0
    return min(1.0, max(-1.0, v))


def _feather(mask: np.ndarray, sigma: float) -> np.ndarray:
    """羽化，并把小到不可能产生可见变化的权重清成 0，保持改动范围紧致。"""
    if sigma > 0:
        mask = cv2.GaussianBlur(mask.astype(np.float32), (0, 0), sigma)
    mask = mask.astype(np.float32)
    mask[mask < 0.002] = 0.0
    return np.clip(mask, 0.0, 1.0)


def _default_feather(img: np.ndarray) -> float:
    return max(1.5, min(img.shape[:2]) * 0.004)


def _blend(img: np.ndarray, op_bgr: np.ndarray, mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """掩膜内混合、掩膜外整像素拷贝。

    返回 (结果图, 实际被触碰的像素布尔掩膜)。掩膜外逐位等于原图，
    不是"误差小于 1"，而是真的没碰过。
    """
    sel = mask > 0
    out = img.copy()
    if sel.any():
        layer = img.astype(np.float32) * (1.0 - mask[..., None]) + op_bgr * mask[..., None]
        out[sel] = np.clip(np.rint(layer[sel]), 0, 255).astype(np.uint8)
    return out, sel


# ---------- 区域掩膜 ----------


def _bbox_area(face: dict) -> float:
    box = face.get("bbox") or [0, 0, 0, 0]
    return float(box[2]) * float(box[3]) if len(box) >= 4 else 0.0


def select_faces(faces: list[dict] | None, selector: str = "auto") -> list[dict]:
    faces = list(faces or [])
    raw = (selector or "auto").strip().lower()
    if raw in ("", "auto"):
        return [max(faces, key=_bbox_area)] if faces else []
    if raw == "all":
        return faces
    try:
        index = int(raw)
    except ValueError:
        raise WorkerError(
            "bad_request",
            f"人脸选择参数不合法：{selector}",
            "可用：auto（默认，最大脸）/ all / 序号 0,1,2...",
        ) from None
    if index < 0 or index >= len(faces):
        raise WorkerError(
            "no_face",
            f"人脸序号 {index} 超出范围（共 {len(faces)} 张脸）",
            "先用 analyze 确认 faces 列表",
        )
    return [faces[index]]


def _rect_mask(img: np.ndarray, x: float, y: float, w: float, h: float) -> np.ndarray:
    height, width = img.shape[:2]
    x0 = max(0, min(width, int(round(x * width))))
    y0 = max(0, min(height, int(round(y * height))))
    x1 = max(0, min(width, int(round((x + w) * width))))
    y1 = max(0, min(height, int(round((y + h) * height))))
    mask = np.zeros((height, width), np.float32)
    if x1 > x0 and y1 > y0:
        mask[y0:y1, x0:x1] = 1.0
    return mask


def _face_ellipse_mask(img: np.ndarray, faces: list[dict]) -> np.ndarray:
    height, width = img.shape[:2]
    mask = np.zeros((height, width), np.uint8)
    for face in faces:
        box = face.get("bbox") or []
        if len(box) < 4:
            continue
        x, y, w, h = [float(v) for v in box[:4]]
        center = (int(round(x + w / 2)), int(round(y + h * 0.48)))
        axes = (max(1, int(round(w * 0.48))), max(1, int(round(h * 0.52))))
        cv2.ellipse(mask, center, axes, 0, 0, 360, 255, -1)
    return mask.astype(np.float32) / 255.0


def _expanded_face_mask(img: np.ndarray, faces: list[dict], pad: float = 0.40) -> np.ndarray:
    """人脸框外扩，用来把脖子/耳朵也纳入肤色候选，同时挡住背景。"""
    height, width = img.shape[:2]
    mask = np.zeros((height, width), np.uint8)
    for face in faces:
        box = face.get("bbox") or []
        if len(box) < 4:
            continue
        x, y, w, h = [float(v) for v in box[:4]]
        x0 = max(0, int(round(x - pad * w)))
        y0 = max(0, int(round(y - pad * h)))
        x1 = min(width, int(round(x + w + pad * w)))
        y1 = min(height, int(round(y + h + pad * h)))
        if x1 > x0 and y1 > y0:
            mask[y0:y1, x0:x1] = 255
    return mask.astype(np.float32) / 255.0


def _part_exclusions(img: np.ndarray, faces: list[dict]) -> np.ndarray:
    """眼睛 / 眉毛 / 嘴唇。用 YuNet 5 点画椭圆，阶段 8 换成部件 mask 后接口不变。"""
    height, width = img.shape[:2]
    holes = np.zeros((height, width), np.uint8)
    for face in faces:
        landmarks = face.get("landmarks") or []
        if len(landmarks) < 5:
            continue
        left_eye, right_eye = landmarks[0], landmarks[1]
        nose = landmarks[2] if len(landmarks) > 2 else None
        mouth_l, mouth_r = landmarks[3], landmarks[4]
        eye_dist = float(np.hypot(right_eye[0] - left_eye[0], right_eye[1] - left_eye[1]))
        if eye_dist < 6:
            continue
        mouth_w = float(np.hypot(mouth_r[0] - mouth_l[0], mouth_r[1] - mouth_l[1]))
        nose_y = float(nose[1]) if nose else (left_eye[1] + right_eye[1]) / 2

        for eye in (left_eye, right_eye):
            # 眼睛：横向 0.30*眼距、纵向 0.18*眼距（半轴），略放大留安全边。
            cv2.ellipse(
                holes,
                (int(round(eye[0])), int(round(eye[1]))),
                (max(2, int(round(0.30 * eye_dist))), max(2, int(round(0.18 * eye_dist)))),
                0,
                0,
                360,
                255,
                -1,
            )
            # 眉毛：在眼睛上方，横向更宽、纵向更扁。YuNet 没有眉毛点，按比例估。
            brow_y = eye[1] - 0.30 * eye_dist
            cv2.ellipse(
                holes,
                (int(round(eye[0])), int(round(brow_y))),
                (max(2, int(round(0.34 * eye_dist))), max(2, int(round(0.13 * eye_dist)))),
                0,
                0,
                360,
                255,
                -1,
            )

        mouth_cx = (mouth_l[0] + mouth_r[0]) / 2
        mouth_cy = (mouth_l[1] + mouth_r[1]) / 2
        # 嘴唇：用嘴宽和鼻尖到嘴角的纵向距离，避免笑开时漏掉下唇。
        half_h = max(0.42 * mouth_w, abs(mouth_cy - nose_y) * 0.55)
        cv2.ellipse(
            holes,
            (int(round(mouth_cx)), int(round(mouth_cy))),
            (max(2, int(round(0.60 * mouth_w))), max(2, int(round(half_h)))),
            0,
            0,
            360,
            255,
            -1,
        )

    if holes.any():
        holes = cv2.dilate(holes, np.ones((5, 5), np.uint8), iterations=1)
    return holes.astype(bool)


def _skin_mask(img: np.ndarray, faces: list[dict]) -> tuple[np.ndarray, list[str]]:
    notes: list[str] = []
    base = metrics.skin_mask(img).astype(np.float32)

    if faces:
        allowed = _expanded_face_mask(img, faces)
        base *= allowed
    else:
        notes.append("未提供人脸框：肤色检测覆盖全图，且没有排除眼睛/嘴唇")

    if faces:
        holes = _part_exclusions(img, faces)
        base[holes] = 0.0

    coverage = float((base > 0).mean())
    if coverage < 0.005:
        # 强滤镜/异常白平衡下肤色检测会失效。退回人脸椭圆再减五官，
        # 宁可作用范围保守，也不要"点了美白什么都没发生"。
        if not faces:
            raise WorkerError(
                "no_skin",
                "未检测到肤色区域，无法执行美白",
                "换一张光照正常的照片，或用 region=face 指定人脸区域",
            )
        mask = _face_ellipse_mask(img, faces)
        holes = _part_exclusions(img, faces)
        mask[holes] = 0.0
        notes.append("肤色检测覆盖不足 0.5%，已退回人脸椭圆区域（结果偏保守）")
        return mask, notes

    return base, notes


def build_region_mask(
    img: np.ndarray,
    region: str = "all",
    faces: list[dict] | None = None,
    face: str = "auto",
    facemesh: dict | None = None,
) -> tuple[np.ndarray, dict[str, Any]]:
    """返回 (0..1 浮点掩膜, 说明)。区域解析在 Rust 侧已校验过一次，这里再严格一遍。"""
    raw = (region or "all").strip().lower()
    chosen = select_faces(faces, face) if raw in (
        "skin",
        "face",
        "teeth",
        "eye_white",
        "eyewhite",
        "lips",
    ) else []
    notes: list[str] = []

    if raw == "all":
        mask = np.ones(img.shape[:2], np.float32)
    elif raw == "skin":
        mask, notes = _skin_mask(img, chosen)
    elif raw == "face":
        if not chosen:
            raise WorkerError(
                "no_face",
                "region=face 需要人脸框，当前没有可用的人脸",
                "先调用 analyze，或改用 region=all / box:x,y,w,h",
            )
        mask = _face_ellipse_mask(img, chosen)
    elif raw in ("teeth", "eye_white", "eyewhite", "lips"):
        if not chosen:
            raise WorkerError(
                "no_face",
                f"region={region} 需要人脸框，当前没有可用的人脸",
                "先调用 analyze，或换一张包含正脸的照片",
            )
        kind = "eye_white" if raw == "eyewhite" else raw
        builder = {
            "teeth": teeth.build_teeth_mask,
            "eye_white": teeth.build_eye_white_mask,
            "lips": teeth.build_lips_mask,
        }[kind]
        union = np.zeros(img.shape[:2], np.float32)
        coverages: list[float] = []
        for one_face in chosen:
            for predicted in landmarks.predict_faces(img, [one_face], handle=facemesh):
                result = builder(img, predicted["points"])
                union = np.maximum(union, result["mask"])
                if result.get("ok"):
                    coverages.append(float(result["coverage"]))
        pixels = int((union > 0).sum())
        if pixels == 0:
            code, label = {
                "teeth": ("no_teeth", "牙齿"),
                "eye_white": ("no_sclera", "眼白"),
                "lips": ("no_lips", "嘴唇"),
            }[kind]
            raise WorkerError(
                code,
                f"没有找到足够的{label}像素，已拒绝执行（避免乱涂）",
                "换一张张嘴/睁眼的正脸照片；这一步失败时不要重试同一张图",
            )
        notes.append(f"{kind} 覆盖 {pixels} 像素")
        mask = union
    elif raw.startswith("box:"):
        nums: list[float] = []
        for part in raw[4:].split(","):
            try:
                nums.append(float(part.strip()))
            except ValueError:
                nums = []
                break
        if len(nums) != 4 or not all(math.isfinite(v) for v in nums):
            raise WorkerError(
                "bad_request",
                f"box 区域需要 4 个数字：{region}",
                "格式 box:x,y,w,h，坐标归一化到 0..1",
            )
        x, y, w, h = nums
        if w <= 0 or h <= 0 or x < 0 or y < 0 or x + w > 1.000001 or y + h > 1.000001:
            raise WorkerError(
                "bad_request",
                f"box 区域越界：{region}",
                "要求 0 <= x,y 且 x+w <= 1、y+h <= 1",
            )
        mask = _rect_mask(img, x, y, w, h)
    else:
        raise WorkerError(
            "bad_request",
            f"未知区域：{region}",
            "可用：skin / face / teeth / eye_white / lips / all / box:x,y,w,h",
        )

    if chosen and raw in ("skin", "face"):
        # 肤色的开口闭口在 metrics.skin_mask 里做过；这里的椭圆/羽化不再做形态学，
        # 免得把睫毛、唇线又糊回去。
        pass

    mask = _feather(mask, _default_feather(img))
    return mask, {"region": raw, "faces_used": len(chosen), "notes": notes}


# ---------- 影调 ----------


def _brighten(img: np.ndarray, s: float, _mask: np.ndarray, _opt: dict) -> np.ndarray:
    lab = to_lab_float(img)
    L = lab[..., 0]
    lab[..., 0] = np.clip(L + s * 18.0 * (1.0 - 0.3 * L / 100.0), 0.0, 100.0)
    return from_lab_float(lab)


def _dodge(img: np.ndarray, s: float, _mask: np.ndarray, _opt: dict) -> np.ndarray:
    lab = to_lab_float(img)
    L = lab[..., 0]
    # 只提亮偏暗部，越亮的地方越不动。
    lab[..., 0] = np.clip(L + s * 14.0 * (1.0 - L / 100.0) ** 1.5, 0.0, 100.0)
    return from_lab_float(lab)


def _burn(img: np.ndarray, s: float, _mask: np.ndarray, _opt: dict) -> np.ndarray:
    lab = to_lab_float(img)
    L = lab[..., 0]
    lab[..., 0] = np.clip(L - s * 14.0 * (L / 100.0) ** 1.5, 0.0, 100.0)
    return from_lab_float(lab)


def _contrast(img: np.ndarray, s: float, _mask: np.ndarray, _opt: dict) -> np.ndarray:
    lab = to_lab_float(img)
    L = lab[..., 0]
    lab[..., 0] = np.clip(50.0 + (L - 50.0) * (1.0 + 0.6 * s), 0.0, 100.0)
    return from_lab_float(lab)


def _levels(img: np.ndarray, s: float, mask: np.ndarray, _opt: dict) -> np.ndarray:
    lab = to_lab_float(img)
    L = lab[..., 0]
    selected = mask > 0.5
    sample = L[selected] if selected.any() else L.reshape(-1)
    if sample.size < 16:
        return from_lab_float(lab)
    lo, hi = np.percentile(sample, [0.5, 99.5])
    if hi - lo < 5.0:
        return from_lab_float(lab)
    stretched = np.clip((L - lo) / (hi - lo) * 100.0, 0.0, 100.0)
    lab[..., 0] = np.clip(L + s * (stretched - L), 0.0, 100.0)
    return from_lab_float(lab)


def _pchip_lut(points: list[tuple[float, float]]) -> np.ndarray:
    """单调三次插值（Fritsch–Carlson），返回 256 项 LUT。"""
    xs = np.array([p[0] for p in points], np.float64)
    ys = np.array([p[1] for p in points], np.float64)
    n = len(xs)
    if n == 1:
        return np.full(256, int(round(ys[0] * 255)), np.float32)
    if n == 2:
        return np.interp(np.linspace(0, 1, 256), xs, ys).astype(np.float32) * 255.0

    h = np.diff(xs)
    delta = np.diff(ys) / h
    m = np.zeros(n, np.float64)
    m[0] = delta[0]
    m[-1] = delta[-1]
    for i in range(1, n - 1):
        if delta[i - 1] * delta[i] <= 0:
            m[i] = 0.0
        else:
            w1 = 2 * h[i] + h[i - 1]
            w2 = h[i] + 2 * h[i - 1]
            m[i] = (w1 + w2) / (w1 / delta[i - 1] + w2 / delta[i])

    grid = np.linspace(0.0, 1.0, 256)
    idx = np.clip(np.searchsorted(xs, grid, side="right") - 1, 0, n - 2)
    x0, x1 = xs[idx], xs[idx + 1]
    y0, y1 = ys[idx], ys[idx + 1]
    m0, m1 = m[idx], m[idx + 1]
    dt = np.where(x1 - x0 > 1e-12, (grid - x0) / (x1 - x0), 0.0)
    t2, t3 = dt * dt, dt * dt * dt
    lut = (
        (2 * t3 - 3 * t2 + 1) * y0
        + (t3 - 2 * t2 + dt) * (x1 - x0) * m0
        + (-2 * t3 + 3 * t2) * y1
        + (t3 - t2) * (x1 - x0) * m1
    )
    return np.clip(lut, 0.0, 1.0).astype(np.float32) * 255.0


def _curve_lut(points: list[tuple[float, float]] | None) -> np.ndarray:
    pts = points or DEFAULT_CURVE
    if len(pts) < 1 or len(pts) > 8:
        raise WorkerError("bad_request", "curve 需要 1~8 个控制点")
    last_x = -1.0
    for x, y in pts:
        if not (0.0 <= x <= 1.0 and 0.0 <= y <= 1.0):
            raise WorkerError("bad_request", f"curve 控制点必须落在 [0,1]：({x}, {y})")
        if x <= last_x:
            raise WorkerError("bad_request", "curve 控制点的 x 必须严格递增")
        last_x = x
    return _pchip_lut(pts)


def _curve(img: np.ndarray, s: float, _mask: np.ndarray, opt: dict) -> np.ndarray:
    lut = _curve_lut(opt.get("points"))
    lab = to_lab_float(img)
    L = lab[..., 0]
    mapped = np.interp(L, np.linspace(0.0, 100.0, 256), lut / 255.0 * 100.0)
    lab[..., 0] = np.clip(L + s * (mapped - L), 0.0, 100.0)
    return from_lab_float(lab)


# ---------- 色彩 ----------


def _saturate(img: np.ndarray, s: float, _mask: np.ndarray, _opt: dict) -> np.ndarray:
    lab = to_lab_float(img)
    k = 1.0 + 0.6 * s
    lab[..., 1] *= k
    lab[..., 2] *= k
    return from_lab_float(lab)


def _temperature(img: np.ndarray, s: float, _mask: np.ndarray, _opt: dict) -> np.ndarray:
    # 正值偏暖（+b 黄、+a 红），负值偏冷。
    lab = to_lab_float(img)
    lab[..., 2] += s * 14.0
    lab[..., 1] += s * 3.0
    return from_lab_float(lab)


def _tint(img: np.ndarray, s: float, _mask: np.ndarray, _opt: dict) -> np.ndarray:
    # 正值偏洋红（+a），负值偏绿。
    lab = to_lab_float(img)
    lab[..., 1] += s * 12.0
    return from_lab_float(lab)


def _hsl(img: np.ndarray, s: float, _mask: np.ndarray, opt: dict) -> np.ndarray:
    shift = float(opt.get("shift", 0.0))
    if not math.isfinite(shift) or abs(shift) < 1e-9:
        raise WorkerError(
            "bad_request",
            "hsl 需要 options.shift（色相偏移角度）",
            "例如 options={\"hue\":20,\"width\":60,\"shift\":8}；只想调饱和度请用 saturate",
        )
    shift = max(-180.0, min(180.0, shift))
    center = opt.get("hue")
    try:
        width = float(opt.get("width", 60.0))
        if center is not None:
            center = float(center)
    except (TypeError, ValueError):
        raise WorkerError(
            "bad_request",
            "hsl 的 hue/width 必须是数字",
            '例如 options={"hue":20,"width":60,"shift":8}',
        ) from None
    if center is not None and not math.isfinite(center):
        raise WorkerError("bad_request", "hsl 的 hue 必须是有限数字")
    if not math.isfinite(width):
        raise WorkerError("bad_request", "hsl 的 width 必须是有限数字")
    width = max(5.0, min(180.0, width))

    hsv = to_hsv_float(img)
    H = hsv[..., 0]
    if center is None:
        weight = np.ones_like(H)
    else:
        diff = np.abs((H - float(center) + 180.0) % 360.0 - 180.0)
        x = np.clip(1.0 - diff / width, 0.0, 1.0)
        weight = x * x * (3.0 - 2.0 * x)  # smoothstep，避免色带硬边
    hsv[..., 0] = (H + shift * s * weight) % 360.0
    return from_hsv_float(hsv)


# ---------- 质感 ----------


def _unsharp_l(img: np.ndarray, sigma: float, amount: float) -> np.ndarray:
    lab = to_lab_float(img)
    L = lab[..., 0]
    blur = cv2.GaussianBlur(L, (0, 0), sigma)
    lab[..., 0] = np.clip(L + amount * (L - blur), 0.0, 100.0)
    return from_lab_float(lab)


def _clarity(img: np.ndarray, s: float, _mask: np.ndarray, _opt: dict) -> np.ndarray:
    sigma = max(1.5, min(img.shape[:2]) * 0.012)
    return _unsharp_l(img, sigma, 1.2 * s)


def _texture(img: np.ndarray, s: float, _mask: np.ndarray, _opt: dict) -> np.ndarray:
    return _unsharp_l(img, 1.0, 1.0 * s)


def _sharpen(img: np.ndarray, s: float, _mask: np.ndarray, _opt: dict) -> np.ndarray:
    return _unsharp_l(img, 0.8, 1.4 * s)


def _denoise(img: np.ndarray, s: float, _mask: np.ndarray, _opt: dict) -> np.ndarray:
    filtered = cv2.bilateralFilter(img, 7, 15.0 + 45.0 * s, 7)
    return filtered.astype(np.float32)


def _smooth(img: np.ndarray, s: float, _mask: np.ndarray, _opt: dict) -> np.ndarray:
    filtered = cv2.bilateralFilter(img, 9, 25.0 + 60.0 * s, 9).astype(np.float32)
    return img.astype(np.float32) * (1.0 - 0.8 * s) + filtered * (0.8 * s)


def _teeth_whiten(img: np.ndarray, s: float, _mask: np.ndarray, _opt: dict) -> np.ndarray:
    """提亮 + 去黄，不动色相。牙齿偏黄主要是 b* 高，所以只降 b。"""
    lab = to_lab_float(img)
    lab[..., 0] = np.clip(lab[..., 0] + 14.0 * s, 0.0, 100.0)
    lab[..., 2] = np.clip(lab[..., 2] - 6.0 * s, -127.0, 127.0)
    return from_lab_float(lab)


def _eye_brighten(img: np.ndarray, s: float, _mask: np.ndarray, _opt: dict) -> np.ndarray:
    """只提亮 L，a/b 不动——眼白不能变蓝也不能变红。"""
    lab = to_lab_float(img)
    lab[..., 0] = np.clip(lab[..., 0] + 8.0 * s, 0.0, 100.0)
    return from_lab_float(lab)


_OPS = {
    "brighten": _brighten,
    "curve": _curve,
    "levels": _levels,
    "contrast": _contrast,
    "dodge": _dodge,
    "burn": _burn,
    "saturate": _saturate,
    "temperature": _temperature,
    "tint": _tint,
    "hsl": _hsl,
    "teeth_whiten": _teeth_whiten,
    "eye_brighten": _eye_brighten,
    "clarity": _clarity,
    "texture": _texture,
    "sharpen": _sharpen,
    "denoise": _denoise,
    "smooth": _smooth,
}


# ---------- 统一入口 ----------


def _validate_options(op: str, options: dict | None) -> dict:
    options = dict(options or {})
    allowed = ALLOWED_OPTIONS.get(op, set())
    unknown = set(options) - allowed
    if unknown:
        raise WorkerError(
            "bad_request",
            f"{op} 不认识参数：{', '.join(sorted(unknown))}",
            f"{op} 可用参数：{', '.join(sorted(allowed)) or '（无）'}",
        )
    return options


def apply_op(
    img: np.ndarray,
    op: str,
    *,
    strength: float = 0.5,
    region: str = "all",
    faces: list[dict] | None = None,
    face: str = "auto",
    curve: list[list[float]] | None = None,
    options: dict | None = None,
    facemesh: dict | None = None,
) -> dict[str, Any]:
    """执行一个算子，返回结果图与统计。不写文件（写文件在 `run` 里）。"""
    name = (op or "").strip().lower()
    if name not in SUPPORTED:
        raise WorkerError(
            "not_implemented",
            f"算子 {op} 尚未实现",
            "可用算子见 PLAN 5.2；blemish_remove/crop/rotate 在后续阶段",
        )

    region = (region or "all").strip().lower()
    if name == "teeth_whiten" and region != "teeth":
        raise WorkerError(
            "bad_request",
            "teeth_whiten 只能作用于 region=teeth",
            "牙齿区域由 FaceMesh 内唇多边形生成，不能换成 all/skin",
        )
    if name == "eye_brighten" and region not in ("eye_white", "eyewhite"):
        raise WorkerError(
            "bad_request",
            "eye_brighten 只能作用于 region=eye_white",
            "眼白区域由 FaceMesh 眼睑轮廓 + 虹膜环生成",
        )

    signed = name in SIGNED_OPS
    s = _signed(float(strength)) if signed else _clamp01(float(strength))
    opt = _validate_options(name, options)
    if curve is not None:
        if name != "curve":
            raise WorkerError("bad_request", "curve 控制点只能用于 curve 算子")
        opt["points"] = [(float(p[0]), float(p[1])) for p in curve]

    height, width = img.shape[:2]
    if abs(s) < 1e-9:
        # strength=0 是硬验收：不建掩膜、不转色彩空间，逐像素原样返回。
        return {
            "image": img.copy(),
            "mask": np.zeros((height, width), np.uint8),
            "op": name,
            "strength": s,
            "applied_strength": 0.0,
            "region": region,
            "width": width,
            "height": height,
            "mask_coverage": 0.0,
            "changed_ratio": 0.0,
            "changed_px": 0,
            "notes": ["strength=0：原样返回"],
            "warnings": [],
            "light": None,
            "faces": list(faces or []),
        }

    mask, mask_meta = build_region_mask(
        img, region=region, faces=faces, face=face, facemesh=facemesh
    )
    if not (mask > 0).any():
        raise WorkerError(
            "empty_region",
            "区域掩膜为空，算子没有可作用的地方",
            "检查 region 是否落在画面内，或改用 region=all",
        )

    if name == "whiten":
        op_bgr, extra = whiten.apply_whiten(img, s, mask)
    else:
        op_bgr = _OPS[name](img, s, mask, opt)
        extra = {}

    result, sel = _blend(img, op_bgr, mask)
    changed = (result != img).any(axis=2)
    changed_px = int(changed.sum())

    out_mask = np.zeros((height, width), np.uint8)
    out_mask[sel] = 255

    meta = {
        "image": result,
        "mask": out_mask,
        "op": name,
        "strength": s,
        "applied_strength": extra.get("light", {}).get("applied_strength", s),
        "region": mask_meta["region"],
        "faces_used": mask_meta["faces_used"],
        "width": width,
        "height": height,
        "mask_coverage": round(float(sel.mean()), 5),
        "changed_ratio": round(float(changed.mean()), 5),
        "changed_px": changed_px,
        "notes": list(mask_meta["notes"]),
        "warnings": list(extra.get("warnings", [])),
        "light": extra.get("light"),
        "params": {k: v for k, v in extra.items() if k not in ("light", "warnings")},
        "faces": list(faces or []),
    }
    return meta


def run(
    input_path: str,
    output_path: str,
    op: str,
    *,
    strength: float = 0.5,
    region: str = "all",
    faces: list[dict] | None = None,
    face: str = "auto",
    curve: list[list[float]] | None = None,
    options: dict | None = None,
    mask_output: str | None = None,
    facemesh: dict | None = None,
) -> dict[str, Any]:
    """读写文件的入口：worker 只调这个。"""
    started = time.monotonic()
    img = imread(input_path)
    meta = apply_op(
        img,
        op,
        strength=strength,
        region=region,
        faces=faces,
        face=face,
        curve=curve,
        options=options,
        facemesh=facemesh,
    )
    imwrite(output_path, meta.pop("image"))
    if mask_output:
        imwrite(mask_output, meta.pop("mask"))
    else:
        meta.pop("mask")
    meta["output"] = output_path
    meta["elapsed_ms"] = round((time.monotonic() - started) * 1000.0, 1)
    return meta
