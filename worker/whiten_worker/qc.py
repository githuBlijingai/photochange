"""确定性 QC：不加载任何模型，纯 numpy + cv2。

这是全项目的"验"：小模型只负责改，改完必须过这里的数字。
每项检查独立给 status / value / threshold / hint，失败的项会映射成可执行的 suggest。

规矩：
- `roi_outside_identical` 必须是 0，这是硬断言，不做容差；
- 没有参照图就明确 `skipped`，不猜；
- 阈值集中在 THRESHOLDS，阶段 16 用真实样片回标后只改一处。
"""

from __future__ import annotations

import time

import cv2
import numpy as np

from . import metrics
from .imageio import imread, to_gray, to_lab

THRESHOLDS = {
    "oversmooth_min": 0.55,
    "seam_max": 1.35,
    "plaster_max": 4.0,
    "color_shift_max": 6.0,
    # 新增截断：0.5% 内算正常，2% 内只警告，超过 2% 才判失败。
    # 人像本来就常有大片高光，一刀切会让正常磨皮天天报错。
    "clipping_max": 0.005,
    "clipping_warn": 0.02,
    "detail_loss_min": 0.70,
    "noise_warn": 12.0,
}

# 失败 → 下一步建议。agent 不应该自己猜阈值，也不应该自己猜怎么修。
SUGGEST = {
    "oversmooth": {"op": "retouch", "degree": 0.5},
    "detail_loss": {"op": "texture", "strength": 0.4},
    "plaster_face": {"op": "whiten", "strength": 0.5},
    "color_shift": {"op": "whiten", "strength": 0.4},
    "clipping": {"op": "levels", "strength": 0.5},
    "seam": {"op": "upscale", "note": "降低 tile 或增大 overlap 后重跑"},
    "roi_outside_identical": {"op": "retouch", "note": "缩小 region 或降低 mask 羽化"},
}


def _bbox_area(face: dict) -> float:
    box = face.get("bbox") or []
    return float(box[2]) * float(box[3]) if len(box) >= 4 else 0.0


def _item(
    name: str,
    status: str,
    value: float | int | None = None,
    threshold: float | None = None,
    hint: str | None = None,
) -> dict:
    return {
        "name": name,
        "status": status,
        "value": value,
        "threshold": threshold,
        "hint": hint,
    }


# ---------- 单项检查 ----------


def check_size_match(img: np.ndarray, ref: np.ndarray) -> dict:
    same = img.shape[:2] == ref.shape[:2]
    return _item(
        "size_match",
        "pass" if same else "fail",
        value=1 if same else 0,
        threshold=1,
        hint=None if same else "尺寸变了，非几何算子不应该改画布",
    )


def check_roi_outside_identical(img: np.ndarray, ref: np.ndarray, mask: np.ndarray | None) -> dict:
    """ROI 外逐像素一致。这是本项目最硬的一条断言。"""
    if img.shape != ref.shape:
        return _item("roi_outside_identical", "skipped", hint="尺寸不一致，无法逐像素比较")
    diff = np.abs(img.astype(np.int16) - ref.astype(np.int16))
    changed = diff.max(axis=2) > 0
    if mask is not None:
        outside = ~mask
        changed_px = int(changed[outside].sum())
        scope = "mask 外"
    else:
        changed_px = int(changed.sum())
        scope = "全图（未提供 mask）"
    ok = changed_px == 0
    return _item(
        "roi_outside_identical",
        "pass" if ok else "fail",
        value=changed_px,
        threshold=0,
        hint=None if ok else f"{scope}有 {changed_px} 个像素被改动",
    )


def check_oversmooth(img: np.ndarray, ref: np.ndarray, mask: np.ndarray | None) -> dict:
    """皮肤区高频能量比：磨糊了这里会掉下去。"""
    if img.shape[:2] != ref.shape[:2]:
        return _item("oversmooth", "skipped", hint="尺寸不一致")
    gray, gray_ref = to_gray(img), to_gray(ref)
    base = metrics.high_freq_energy(gray_ref, mask)
    if base <= 1e-6:
        return _item("oversmooth", "skipped", hint="参照图皮肤区几乎没有高频，无法比较")
    ratio = metrics.high_freq_energy(gray, mask) / base
    ok = ratio >= THRESHOLDS["oversmooth_min"]
    return _item(
        "oversmooth",
        "pass" if ok else "fail",
        value=round(float(ratio), 4),
        threshold=THRESHOLDS["oversmooth_min"],
        hint=None
        if ok
        else f"皮肤区高频只剩原图的 {ratio * 100:.0f}%，磨皮过重",
    )


def _column_gradient(gray: np.ndarray, x: int) -> float:
    return float(
        np.abs(gray[:, x].astype(np.float32) - gray[:, x - 1].astype(np.float32)).mean()
    )


def _row_gradient(gray: np.ndarray, y: int) -> float:
    return float(
        np.abs(gray[y, :].astype(np.float32) - gray[y - 1, :].astype(np.float32)).mean()
    )


def seam_score(
    gray: np.ndarray,
    xs: list[int] | None = None,
    ys: list[int] | None = None,
    tile: int = 256,
    overlap: int = 32,
) -> float:
    """超分 tile 边界的梯度异常。返回最大比值；1.0 表示和无接缝一样。"""
    h, w = gray.shape[:2]
    stride = max(1, tile - overlap)
    if xs is None:
        xs = list(range(stride, w, stride))
    if ys is None:
        ys = list(range(stride, h, stride))

    best = 1.0
    for x in xs:
        if not (2 <= x < w - 1):
            continue
        edge = _column_gradient(gray, x)
        neighbours = [
            _column_gradient(gray, x + k)
            for k in list(range(-8, -1)) + list(range(2, 9))
            if 2 <= x + k < w
        ]
        if not neighbours:
            continue
        local = float(np.mean(neighbours))
        if local <= 1e-6:
            continue
        best = max(best, edge / local)
    for y in ys:
        if not (2 <= y < h - 1):
            continue
        edge = _row_gradient(gray, y)
        neighbours = [
            _row_gradient(gray, y + k)
            for k in list(range(-8, -1)) + list(range(2, 9))
            if 2 <= y + k < h
        ]
        if not neighbours:
            continue
        local = float(np.mean(neighbours))
        if local <= 1e-6:
            continue
        best = max(best, edge / local)
    return float(best)


def check_seam(img: np.ndarray, boundaries: dict | None = None) -> dict:
    gray = to_gray(img)
    xs = None
    ys = None
    if boundaries:
        xs = boundaries.get("xs")
        ys = boundaries.get("ys")
    ratio = seam_score(gray, xs=xs, ys=ys)
    ok = ratio <= THRESHOLDS["seam_max"]
    return _item(
        "seam",
        "pass" if ok else "fail",
        value=round(ratio, 4),
        threshold=THRESHOLDS["seam_max"],
        hint=None if ok else f"tile 边界梯度是邻域的 {ratio:.2f} 倍，出现可见接缝",
    )


def check_plaster_face(img: np.ndarray, ref: np.ndarray, face: dict | None) -> dict:
    """假面：脸颊与颈部的色差，相对原图有没有被拉开。"""
    if face is None or "bbox" not in face:
        return _item("plaster_face", "skipped", hint="没有提供人脸框")
    if img.shape[:2] != ref.shape[:2]:
        return _item("plaster_face", "skipped", hint="尺寸不一致")

    x, y, w, h = [int(v) for v in face["bbox"]]
    cheek = (slice(y + int(0.55 * h), y + int(0.85 * h)), slice(x + int(0.25 * w), x + int(0.75 * w)))
    neck = (slice(y + h, y + int(1.3 * h)), slice(x + int(0.3 * w), x + int(0.7 * w)))
    hh, ww = img.shape[:2]
    if neck[0].start >= hh or cheek[0].stop > hh:
        return _item("plaster_face", "skipped", hint="颈部不在画面内")

    def gap(image: np.ndarray) -> float:
        lab = to_lab(image)
        a = lab[cheek]
        b = lab[neck]
        if a.size == 0 or b.size == 0:
            return 0.0
        mean_a = a.reshape(-1, 3).mean(axis=0)
        mean_b = b.reshape(-1, 3).mean(axis=0)
        return float(metrics.delta_e00(mean_a, mean_b))

    now = gap(img)
    before = gap(ref)
    delta = abs(now - before)
    ok = delta <= THRESHOLDS["plaster_max"]
    return _item(
        "plaster_face",
        "pass" if ok else "fail",
        value=round(delta, 3),
        threshold=THRESHOLDS["plaster_max"],
        hint=None
        if ok
        else f"脸颊与颈部色差被拉大了 {delta:.2f}（原图 {before:.2f} → 现在 {now:.2f}），像假面",
    )


def check_color_shift(img: np.ndarray, ref: np.ndarray, mask: np.ndarray | None) -> dict:
    if mask is None or not mask.any():
        return _item("color_shift", "skipped", hint="没有肤色掩膜")
    if img.shape[:2] != ref.shape[:2]:
        return _item("color_shift", "skipped", hint="尺寸不一致")
    lab_now = to_lab(img)
    lab_ref = to_lab(ref)
    now = lab_now[mask].reshape(-1, 3).mean(axis=0)
    before = lab_ref[mask].reshape(-1, 3).mean(axis=0)
    delta = float(metrics.delta_e00(now, before))
    ok = delta <= THRESHOLDS["color_shift_max"]
    return _item(
        "color_shift",
        "pass" if ok else "fail",
        value=round(delta, 3),
        threshold=THRESHOLDS["color_shift_max"],
        hint=None if ok else f"肤色整体漂移 ΔE00={delta:.2f}，偏色明显",
    )


def check_clipping(img: np.ndarray, ref: np.ndarray | None = None) -> dict:
    """有参照图时看"有没有新增截断"，没有才看绝对比例。

    高调人像本来就有一大片接近 255 的背景，拿绝对比例判 fail 属于误伤——
    真正该管的是"这一步把多少像素推到截断"。
    """
    now = metrics.clipping_ratio(img)
    if ref is not None and img.shape[:2] == ref.shape[:2]:
        before = metrics.clipping_ratio(ref)
        delta = now - before
        if delta <= THRESHOLDS["clipping_max"]:
            return _item("clipping", "pass", value=round(delta, 5), threshold=THRESHOLDS["clipping_max"])
        status = "warn" if delta <= THRESHOLDS["clipping_warn"] else "fail"
        return _item(
            "clipping",
            status,
            value=round(delta, 5),
            threshold=THRESHOLDS["clipping_max"],
            hint=f"新增截断 {delta * 100:.2f}%（{before * 100:.1f}% → {now * 100:.1f}%），"
            + ("可以接受，但别再往上推" if status == "warn" else "高光或暗部糊了，考虑降强度"),
        )

    ok = now <= THRESHOLDS["clipping_max"]
    return _item(
        "clipping",
        "pass" if ok else "fail",
        value=round(now, 5),
        threshold=THRESHOLDS["clipping_max"],
        hint=None if ok else f"截断像素占 {now * 100:.2f}%，高光或暗部糊了",
    )


def check_noise(img: np.ndarray) -> dict:
    sigma = metrics.noise_sigma(to_gray(img))
    warn = sigma > THRESHOLDS["noise_warn"]
    return _item(
        "noise_sigma",
        "warn" if warn else "info",
        value=round(sigma, 3),
        threshold=THRESHOLDS["noise_warn"],
        hint="噪点偏高，可以考虑先 denoise" if warn else "弱建议项，不参与通过判定",
    )


def check_detail_loss(img: np.ndarray, ref: np.ndarray) -> dict:
    if img.shape[:2] != ref.shape[:2]:
        return _item("detail_loss", "skipped", hint="尺寸不一致")
    now = metrics.laplacian_var(to_gray(img))
    before = metrics.laplacian_var(to_gray(ref))
    if before <= 1e-6:
        return _item("detail_loss", "skipped", hint="参照图几乎没有细节")
    ratio = now / before
    ok = ratio >= THRESHOLDS["detail_loss_min"]
    return _item(
        "detail_loss",
        "pass" if ok else "fail",
        value=round(float(ratio), 4),
        threshold=THRESHOLDS["detail_loss_min"],
        hint=None if ok else f"全图细节只剩 {ratio * 100:.0f}%",
    )


# ---------- 编排 ----------


def run_checks(
    img: np.ndarray,
    ref: np.ndarray | None = None,
    mask: np.ndarray | None = None,
    faces: list[dict] | None = None,
    boundaries: dict | None = None,
) -> list[dict]:
    items: list[dict] = []
    if ref is not None:
        items.append(check_size_match(img, ref))
        if img.shape == ref.shape:
            items.append(check_roi_outside_identical(img, ref, mask))
        items.append(check_detail_loss(img, ref))
        items.append(check_oversmooth(img, ref, mask))
        items.append(check_color_shift(img, ref, mask))
        # 多脸图里"主角"一般是最大的那张；取 faces[0] 会看错对象。
        face = max(faces, key=_bbox_area) if faces else None
        items.append(check_plaster_face(img, ref, face))
    # 接缝只在超分产物上有意义：必须由 worker 回报 tile 网格才查，
    # 否则人像 ROI 的硬边会被当成接缝误报。
    if boundaries:
        items.append(check_seam(img, boundaries))
    items.append(check_clipping(img, ref))
    items.append(check_noise(img))
    return items


def run(
    image_path: str,
    ref_path: str | None = None,
    mask_path: str | None = None,
    faces: list[dict] | None = None,
    boundaries: dict | None = None,
) -> dict:
    started = time.monotonic()
    img = imread(image_path)
    ref = imread(ref_path) if ref_path else None
    mask = None
    if mask_path:
        mask = imread(mask_path, cv2.IMREAD_GRAYSCALE) > 127

    items = run_checks(img, ref=ref, mask=mask, faces=faces, boundaries=boundaries)

    failed = [i for i in items if i["status"] in ("fail", "warn")]
    suggest = None
    for item in items:
        if item["status"] == "fail" and item["name"] in SUGGEST:
            suggest = SUGGEST[item["name"]]
            break

    return {
        "pass": not any(i["status"] == "fail" for i in items),
        "checks": items,
        "suggest": suggest,
        "width": int(img.shape[1]),
        "height": int(img.shape[0]),
        "timings": {"sec": round(time.monotonic() - started, 4)},
        "fail_count": len([i for i in failed if i["status"] == "fail"]),
        "warn_count": len([i for i in failed if i["status"] == "warn"]),
    }


def diff(a_path: str, b_path: str, mask_path: str | None = None) -> dict:
    a = imread(a_path)
    b = imread(b_path)
    size_match = a.shape == b.shape
    mask = None
    if mask_path:
        mask = imread(mask_path, cv2.IMREAD_GRAYSCALE) > 127

    if not size_match:
        return {
            "size_match": False,
            "psnr": 0.0,
            "ssim": 0.0,
            "changed_ratio": 1.0,
            "outside_mask_changed_px": None,
        }

    delta = np.abs(a.astype(np.int16) - b.astype(np.int16)).max(axis=2)
    changed = delta > 0
    changed_ratio = float(changed.mean())
    outside_px = None
    if mask is not None:
        outside_px = int(changed[~mask].sum())

    return {
        "size_match": True,
        "psnr": round(metrics.psnr(a, b), 3),
        "ssim": round(metrics.ssim(a, b), 5),
        "changed_ratio": round(changed_ratio, 5),
        "outside_mask_changed_px": outside_px,
    }
