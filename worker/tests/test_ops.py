"""影调 / 色彩 / 美白算子的验收测试。

覆盖阶段 6 的四条硬要求：
1. `strength=0` 逐像素一致；
2. 掩膜外逐像素一致（不是"误差小"，是 0 个像素）；
3. 眼睛 / 嘴唇不被误伤；
4. 暖光自动降强度并给警告。

    ../.venv/bin/python -m unittest tests.test_ops
"""

from __future__ import annotations

import os
import tempfile
import unittest

import cv2
import numpy as np

from whiten_worker import ops
from whiten_worker.protocol import WorkerError


def portrait(height: int = 256, width: int = 256, grain: float = 0.0) -> np.ndarray:
    """合成人像：肤色椭圆 + 眼白/瞳孔 + 嘴唇。grain>0 时加纹理，供质感算子用。"""
    img = np.full((height, width, 3), 40, np.uint8)
    cv2.ellipse(img, (128, 120), (70, 90), 0, 0, 360, (150, 175, 225), -1)
    for cx in (100, 156):
        cv2.circle(img, (cx, 100), 12, (250, 250, 250), -1)
        cv2.circle(img, (cx, 100), 5, (40, 40, 40), -1)
    cv2.ellipse(img, (128, 162), (28, 11), 0, 0, 360, (70, 70, 200), -1)
    if grain > 0:
        rng = np.random.default_rng(7)
        noise = rng.normal(0, grain, (height, width, 1))
        img = np.clip(img.astype(np.float32) + noise, 0, 255).astype(np.uint8)
    return img


FACES = [
    {
        "bbox": [50, 25, 150, 190],
        "landmarks": [[100, 100], [156, 100], [128, 130], [104, 162], [152, 162]],
        "score": 0.99,
    }
]


class StrengthZeroTest(unittest.TestCase):
    def test_every_supported_op_is_identity_at_zero(self) -> None:
        img = portrait(grain=4)
        regions = {"whiten": "skin", "teeth_whiten": "teeth", "eye_brighten": "eye_white"}
        for op in sorted(ops.SUPPORTED):
            with self.subTest(op=op):
                # strength=0 在区域校验之后提前返回，不加载 FaceMesh。
                meta = ops.apply_op(
                    img,
                    op,
                    strength=0,
                    region=regions.get(op, "all"),
                    faces=FACES,
                )
                self.assertTrue(np.array_equal(meta["image"], img), f"{op} 在 strength=0 时改了像素")
                self.assertEqual(meta["changed_px"], 0)
                self.assertEqual(int(meta["mask"].sum()), 0)


class WhitenTest(unittest.TestCase):
    def setUp(self) -> None:
        self.img = portrait(grain=3)

    def test_default_strength_and_mask(self) -> None:
        meta = ops.apply_op(self.img, "whiten", strength=0.35, region="skin", faces=FACES)
        self.assertGreater(meta["changed_px"], 0)
        self.assertLess(meta["changed_px"], self.img.shape[0] * self.img.shape[1])
        self.assertEqual(meta["region"], "skin")
        # 肤色椭圆约 70*90*pi / 256^2 ≈ 30%，加羽化后不应超过一半。
        self.assertGreater(meta["mask_coverage"], 0.15)
        self.assertLess(meta["mask_coverage"], 0.60)

    def test_outside_mask_is_bitwise_identical(self) -> None:
        meta = ops.apply_op(self.img, "whiten", strength=0.8, region="skin", faces=FACES)
        out, mask = meta["image"], meta["mask"]
        outside = mask == 0
        self.assertTrue(np.array_equal(out[outside], self.img[outside]))
        # 掩膜覆盖的像素里确实有变化，否则"零改动"是因为什么都没做。
        inside = mask > 0
        self.assertGreater(int((out[inside] != self.img[inside]).any(axis=1).sum()), 0)

    def test_eyes_and_lips_excluded(self) -> None:
        meta = ops.apply_op(self.img, "whiten", strength=0.8, region="skin", faces=FACES)
        out, mask = meta["image"], meta["mask"]
        # 眼睛与嘴角位置必须被排除；鼻尖是皮肤，应该保留（不在这里断言 0）。
        for x, y in [FACES[0]["landmarks"][i] for i in (0, 1, 3, 4)]:
            self.assertEqual(int(mask[y, x]), 0, f"({x},{y}) 应被排除")
            self.assertTrue(np.array_equal(out[y, x], self.img[y, x]))
        nose_x, nose_y = FACES[0]["landmarks"][2]
        self.assertGreater(int(mask[nose_y, nose_x]), 0, "鼻尖是皮肤，不该被排除")
        # 眼睛/嘴唇的小邻域也保持不变。
        for cx, cy in [(100, 100), (156, 100), (128, 162)]:
            region = (slice(cy - 4, cy + 5), slice(cx - 4, cx + 5))
            self.assertTrue(np.array_equal(out[region], self.img[region]))

    def test_neutral_light_keeps_strength(self) -> None:
        meta = ops.apply_op(self.img, "whiten", strength=0.35, region="skin", faces=FACES)
        self.assertEqual(meta["light"]["cast"], "neutral")
        self.assertEqual(meta["light"]["factor"], 1.0)
        self.assertEqual(meta["warnings"], [])
        self.assertAlmostEqual(meta["applied_strength"], 0.35, places=3)

    def test_warm_light_reduces_strength_with_warning(self) -> None:
        warm = self.img.copy()
        warm[..., 0] = (warm[..., 0] * 0.72).astype(np.uint8)  # 压蓝 = 偏暖
        meta = ops.apply_op(warm, "whiten", strength=0.35, region="skin", faces=FACES)
        self.assertEqual(meta["light"]["cast"], "warm")
        self.assertLess(meta["light"]["factor"], 1.0)
        self.assertLess(meta["applied_strength"], 0.35)
        self.assertTrue(meta["warnings"])
        self.assertIn("暖光", meta["warnings"][0])

    def test_no_face_on_face_region_raises(self) -> None:
        with self.assertRaises(WorkerError) as ctx:
            ops.apply_op(self.img, "whiten", strength=0.35, region="face", faces=[])
        self.assertEqual(ctx.exception.code, "no_face")


class ToneColorTest(unittest.TestCase):
    def setUp(self) -> None:
        self.img = portrait(grain=4)

    def test_brighten_increases_lightness(self) -> None:
        before = cv2.cvtColor(self.img, cv2.COLOR_BGR2LAB)[..., 0].mean()
        meta = ops.apply_op(self.img, "brighten", strength=0.5, region="all")
        after = cv2.cvtColor(meta["image"], cv2.COLOR_BGR2LAB)[..., 0].mean()
        self.assertGreater(after, before + 2)

    def test_burn_darkens_more_than_dodge(self) -> None:
        dodge = ops.apply_op(self.img, "dodge", strength=0.5, region="all")["image"]
        burn = ops.apply_op(self.img, "burn", strength=0.5, region="all")["image"]
        self.assertGreater(dodge.mean(), burn.mean())

    def test_temperature_sign(self) -> None:
        warm = ops.apply_op(self.img, "temperature", strength=0.8, region="all")["image"]
        cool = ops.apply_op(self.img, "temperature", strength=-0.8, region="all")["image"]
        # 暖 = 蓝通道更低、b* 更大。
        self.assertLess(float(warm[..., 0].mean()), float(cool[..., 0].mean()))
        b_warm = cv2.cvtColor(warm, cv2.COLOR_BGR2LAB)[..., 2].mean()
        b_cool = cv2.cvtColor(cool, cv2.COLOR_BGR2LAB)[..., 2].mean()
        self.assertGreater(b_warm, b_cool)

    def test_tint_moves_a_channel(self) -> None:
        magenta = ops.apply_op(self.img, "tint", strength=0.8, region="all")["image"]
        green = ops.apply_op(self.img, "tint", strength=-0.8, region="all")["image"]
        a_magenta = cv2.cvtColor(magenta, cv2.COLOR_BGR2LAB)[..., 1].mean()
        a_green = cv2.cvtColor(green, cv2.COLOR_BGR2LAB)[..., 1].mean()
        self.assertGreater(a_magenta, a_green)

    def test_saturate_changes_chroma_not_lightness(self) -> None:
        out = ops.apply_op(self.img, "saturate", strength=0.6, region="all")["image"]
        lab_in = cv2.cvtColor(self.img, cv2.COLOR_BGR2LAB).astype(np.float32)
        lab_out = cv2.cvtColor(out, cv2.COLOR_BGR2LAB).astype(np.float32)
        chroma_in = np.hypot(lab_in[..., 1], lab_in[..., 2]).mean()
        chroma_out = np.hypot(lab_out[..., 1], lab_out[..., 2]).mean()
        self.assertGreater(chroma_out, chroma_in)
        self.assertLess(abs(float(lab_out[..., 0].mean() - lab_in[..., 0].mean())), 0.5)

    def test_hsl_requires_shift(self) -> None:
        with self.assertRaises(WorkerError) as ctx:
            ops.apply_op(self.img, "hsl", strength=0.5, region="all", options={})
        self.assertEqual(ctx.exception.code, "bad_request")

    def test_hsl_band_shifts_hue(self) -> None:
        hsv = cv2.cvtColor(self.img, cv2.COLOR_BGR2HSV)
        hsv[..., 0] = (hsv[..., 0] + 30) % 180
        img = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
        meta = ops.apply_op(
            img,
            "hsl",
            strength=1.0,
            region="all",
            options={"hue": 10, "width": 120, "shift": 10},
        )
        self.assertGreater(meta["changed_px"], 0)

    def test_unknown_option_is_rejected(self) -> None:
        with self.assertRaises(WorkerError) as ctx:
            ops.apply_op(self.img, "brighten", strength=0.5, region="all", options={"strenght": 0.8})
        self.assertEqual(ctx.exception.code, "bad_request")
        self.assertIn("strenght", ctx.exception.message)

    def test_curve_control_points(self) -> None:
        meta = ops.apply_op(
            self.img,
            "curve",
            strength=1.0,
            region="all",
            curve=[[0.0, 0.0], [0.5, 0.7], [1.0, 1.0]],
        )
        self.assertGreater(meta["changed_px"], 0)
        lut = ops._curve_lut([(0.0, 0.0), (0.5, 0.7), (1.0, 1.0)])
        self.assertEqual(len(lut), 256)
        self.assertTrue(np.all(np.diff(lut) >= -1e-3), "曲线必须单调，不能出现反相")

    def test_curve_rejects_non_monotone(self) -> None:
        with self.assertRaises(WorkerError):
            ops.apply_op(
                self.img,
                "curve",
                strength=1.0,
                region="all",
                curve=[[0.5, 0.5], [0.4, 0.6]],
            )


class RegionTest(unittest.TestCase):
    def test_box_region_limits_changes(self) -> None:
        img = portrait(grain=4)
        meta = ops.apply_op(img, "brighten", strength=1.0, region="box:0.0,0.0,0.5,0.5")
        mask = meta["mask"]
        self.assertEqual(int(mask[10, 10]), 255)
        self.assertEqual(int(mask[250, 250]), 0)
        outside = mask == 0
        self.assertTrue(np.array_equal(meta["image"][outside], img[outside]))

    def test_box_out_of_range_rejected(self) -> None:
        with self.assertRaises(WorkerError) as ctx:
            ops.apply_op(portrait(), "brighten", strength=0.5, region="box:0.9,0.9,0.5,0.5")
        self.assertEqual(ctx.exception.code, "bad_request")

    def test_part_region_needs_face(self) -> None:
        with self.assertRaises(WorkerError) as ctx:
            ops.apply_op(portrait(), "saturate", strength=0.5, region="teeth", faces=[])
        self.assertEqual(ctx.exception.code, "no_face")

    def test_face_selector_index(self) -> None:
        second = {
            "bbox": [0, 0, 20, 20],
            "landmarks": [[5, 5], [12, 5], [9, 9], [6, 12], [11, 12]],
        }
        faces = [FACES[0], second]
        meta = ops.apply_op(portrait(), "whiten", strength=0.5, region="face", faces=faces, face="1")
        mask = meta["mask"]
        self.assertGreater(int(mask[10, 10]), 0)
        self.assertEqual(int(mask[120, 128]), 0)

    def test_empty_region_raises(self) -> None:
        img = np.full((64, 64, 3), 40, np.uint8)
        with self.assertRaises(WorkerError) as ctx:
            ops.apply_op(img, "whiten", strength=0.5, region="skin")
        self.assertEqual(ctx.exception.code, "no_skin")


class TextureTest(unittest.TestCase):
    def test_denoise_and_smooth_change_grain(self) -> None:
        img = portrait(grain=18)
        for op in ("denoise", "smooth"):
            with self.subTest(op=op):
                meta = ops.apply_op(img, op, strength=0.7, region="all")
                self.assertGreater(meta["changed_px"], 0)
                self.assertLess(
                    cv2.Laplacian(cv2.cvtColor(meta["image"], cv2.COLOR_BGR2GRAY), cv2.CV_32F).var(),
                    cv2.Laplacian(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), cv2.CV_32F).var(),
                )


class FileRunTest(unittest.TestCase):
    def test_run_writes_binary_mask_and_preserves_outside(self) -> None:
        img = portrait(grain=3)
        with tempfile.TemporaryDirectory() as tmp:
            src = os.path.join(tmp, "in.png")
            dst = os.path.join(tmp, "out.png")
            mask_path = os.path.join(tmp, "mask.png")
            cv2.imencode(".png", img)[1].tofile(src)
            meta = ops.run(
                src,
                dst,
                "whiten",
                strength=0.5,
                region="skin",
                faces=FACES,
                mask_output=mask_path,
            )
            out = cv2.imdecode(np.fromfile(dst, np.uint8), cv2.IMREAD_COLOR)
            mask = cv2.imdecode(np.fromfile(mask_path, np.uint8), cv2.IMREAD_GRAYSCALE)
            self.assertTrue(np.array_equal(out[mask == 0], img[mask == 0]))
            self.assertEqual(set(np.unique(mask)).issubset({0, 255}), True)
            self.assertGreater(meta["changed_px"], 0)
            self.assertIn("elapsed_ms", meta)


if __name__ == "__main__":
    unittest.main()
