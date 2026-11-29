"""分块超分的几何与拼接逻辑测试。

真模型推理很慢（CPU 上单 tile 几十秒），所以这里用假的 `_run_tile` 验证
"分块坐标、羽化、覆盖、尺寸"这些真正容易错的地方；真模型另有一组标了 slow 的用例。
"""

from __future__ import annotations

import unittest
from unittest import mock

import cv2
import numpy as np

from whiten_worker import metrics, qc
from whiten_worker.models import sr_swin2sr


def fake_run_tile(handle, patch: np.ndarray) -> np.ndarray:
    """用双线性放大冒充模型，只测拼接逻辑。"""
    return cv2.resize(
        patch, (patch.shape[1] * 4, patch.shape[0] * 4), interpolation=cv2.INTER_LINEAR
    )


def gradient_image(h: int, w: int) -> np.ndarray:
    yy, xx = np.mgrid[0:h, 0:w]
    img = np.zeros((h, w, 3), np.uint8)
    img[:, :, 0] = (xx * 255 // max(1, w - 1)).astype(np.uint8)
    img[:, :, 1] = (yy * 255 // max(1, h - 1)).astype(np.uint8)
    img[:, :, 2] = 128
    return img


class PositionsTest(unittest.TestCase):
    def test_small_image_single_tile(self) -> None:
        self.assertEqual(sr_swin2sr._positions(100, 256), [0])

    def test_exact_multiple(self) -> None:
        self.assertEqual(sr_swin2sr._positions(512, 256), [0, 256])

    def test_remainder_gets_last_tile_aligned(self) -> None:
        starts = sr_swin2sr._positions(300, 256)
        self.assertEqual(starts[0], 0)
        self.assertEqual(starts[-1], 300 - 256, "最后一块必须贴住右边界")
        for s in starts:
            self.assertLessEqual(s + 256, 300)

    def test_covers_everything(self) -> None:
        length = 1000
        starts = sr_swin2sr._positions(length, 256)
        covered = np.zeros(length, bool)
        for s in starts:
            covered[s : min(length, s + 256)] = True
        self.assertTrue(covered.all(), "分块必须覆盖整幅图")


class WeightTest(unittest.TestCase):
    def test_outer_border_keeps_full_weight(self) -> None:
        """最外层边界不能羽化，否则边缘会黑。"""
        w = sr_swin2sr._axis_weight(0, 1024, 2048, 128)
        self.assertEqual(w[0], 1.0)
        self.assertLess(w[-1], 0.2, "右侧有邻居块，最右列应降权")

    def test_inner_tile_fades_both_sides(self) -> None:
        w = sr_swin2sr._axis_weight(1024, 1024, 3072, 128)
        self.assertLess(w[0], 0.2)
        self.assertLess(w[-1], 0.2)
        self.assertAlmostEqual(float(w[512]), 1.0, places=3)

    def test_no_overlap_is_all_ones(self) -> None:
        w = sr_swin2sr._axis_weight(100, 64, 512, 0)
        self.assertTrue(np.all(w == 1.0))


class PrepareInputTest(unittest.TestCase):
    def test_downscales_only(self) -> None:
        big = np.zeros((1024, 1024, 3), np.uint8)
        out, ratio = sr_swin2sr.prepare_input(big, 2048)
        self.assertEqual(out.shape[:2], (512, 512))
        self.assertAlmostEqual(ratio, 0.5, places=3)

    def test_small_image_untouched(self) -> None:
        small = np.zeros((300, 200, 3), np.uint8)
        out, ratio = sr_swin2sr.prepare_input(small, 2048)
        self.assertEqual(out.shape[:2], (300, 200))
        self.assertEqual(ratio, 1.0)

    def test_no_target(self) -> None:
        img = np.zeros((900, 400, 3), np.uint8)
        out, ratio = sr_swin2sr.prepare_input(img, None)
        self.assertIs(out, img)
        self.assertEqual(ratio, 1.0)


class FitTileTest(unittest.TestCase):
    def test_pads_to_tile(self) -> None:
        patch = np.zeros((100, 140, 3), np.uint8)
        out = sr_swin2sr._fit_tile(patch, 256)
        self.assertEqual(out.shape[:2], (256, 256))

    def test_crops_when_larger(self) -> None:
        patch = np.zeros((300, 300, 3), np.uint8)
        out = sr_swin2sr._fit_tile(patch, 256)
        self.assertEqual(out.shape[:2], (256, 256))


class StitchTest(unittest.TestCase):
    @mock.patch.object(sr_swin2sr, "_run_tile", fake_run_tile)
    def test_output_size_is_strict_4x(self) -> None:
        src = gradient_image(512, 512)
        res = sr_swin2sr.upscale({"stub": False}, src, target_long_side=2048)
        self.assertEqual((res["width"], res["height"]), (2048, 2048))
        self.assertEqual(res["image"].shape[:2], (2048, 2048))

    @mock.patch.object(sr_swin2sr, "_run_tile", fake_run_tile)
    def test_non_multiple_size_fully_covered(self) -> None:
        src = gradient_image(200, 300)
        res = sr_swin2sr.upscale({"stub": False}, src, target_long_side=1200, tile=256)
        self.assertEqual((res["width"], res["height"]), (1200, 800))
        img = res["image"]
        # 不能有黑边：四角都该有内容
        for corner in (img[0, 0], img[0, -1], img[-1, 0], img[-1, -1]):
            self.assertGreater(int(corner.max()), 0, "边缘出现未覆盖的黑块")

    @mock.patch.object(sr_swin2sr, "_run_tile", fake_run_tile)
    def test_seams_are_smoothed_away(self) -> None:
        src = gradient_image(512, 512)
        res = sr_swin2sr.upscale({"stub": False}, src, target_long_side=2048)
        result = qc.check_seam(res["image"], {"xs": res["tiles"]["xs"], "ys": res["tiles"]["ys"]})
        self.assertEqual(result["status"], "pass", result)

    @mock.patch.object(sr_swin2sr, "_run_tile", fake_run_tile)
    def test_pre_scale_reported(self) -> None:
        src = gradient_image(1024, 1024)
        res = sr_swin2sr.upscale({"stub": False}, src, target_long_side=2048)
        self.assertAlmostEqual(res["pre_scale"], 0.5, places=3)
        self.assertEqual((res["width"], res["height"]), (2048, 2048))
        self.assertEqual(res["input_width"], 512)


if __name__ == "__main__":
    unittest.main()
