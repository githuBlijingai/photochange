"""QC 与 gate 的验收测试。

对应 PLAN 阶段 3 的四条验收：
1. 人为改一个像素，roi_outside_identical 报 1；
2. 原图 / 高斯模糊图，oversmooth 分数可区分；
3. 人为注入接缝，seam 能检出；
4. 单张 2048 图全量检查 < 1s。
"""

from __future__ import annotations

import os
import tempfile
import time
import unittest

import cv2
import numpy as np

from whiten_worker import gate, metrics, qc


def skin_texture(height: int = 512, width: int = 512, seed: int = 0) -> np.ndarray:
    """造一张"中间是肤色、四周是背景"的纹理图。

    需要有背景：否则整个画面都是肤色，ROI 外的像素一个都没有，
    `roi_outside_identical` 就恒等于 0，测不出问题。
    """
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:height, 0:width]
    grain = (np.sin(xx / 2.7) * 9 + np.cos(yy / 3.1) * 8 + rng.normal(0, 16, (height, width)))

    img = np.zeros((height, width, 3), np.float32)
    for channel, value in enumerate((200.0, 60.0, 40.0)):  # 背景：蓝
        img[:, :, channel] = value

    y0, y1 = int(height * 0.15), int(height * 0.85)
    x0, x1 = int(width * 0.15), int(width * 0.85)
    for channel, value in enumerate((120.0, 160.0, 200.0)):  # 主体：肤色
        img[y0:y1, x0:x1, channel] = np.clip(value + grain[y0:y1, x0:x1], 0, 255)
    return img.astype(np.uint8)


class QcTest(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = self.tmp.name

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def save(self, img: np.ndarray, name: str) -> str:
        path = os.path.join(self.dir, name)
        cv2.imwrite(path, img)
        return path

    # ---- 1. ROI 外逐像素一致 ----

    def test_single_pixel_change_outside_mask_is_reported(self) -> None:
        img = skin_texture()
        mask = metrics.skin_mask(img)
        self.assertGreater(mask.mean(), 0.3, "测试前提：肤色掩膜应当覆盖中间主体")

        touched = img.copy()
        # 找一个掩膜外的像素再改它
        outside = np.argwhere(~mask)
        y, x = outside[0]
        touched[y, x] = np.array([0, 0, 0], np.uint8)

        item = qc.check_roi_outside_identical(touched, img, mask)
        self.assertEqual(item["status"], "fail")
        self.assertEqual(item["value"], 1, "改了一个像素就必须报 1")

    def test_change_inside_mask_is_ignored(self) -> None:
        img = skin_texture()
        mask = metrics.skin_mask(img)
        inside = np.argwhere(mask)[0]
        y, x = inside
        touched = img.copy()
        touched[y, x] = np.array([10, 10, 10], np.uint8)
        item = qc.check_roi_outside_identical(touched, img, mask)
        self.assertEqual(item["status"], "pass")
        self.assertEqual(item["value"], 0)

    def test_identical_images_pass(self) -> None:
        img = skin_texture()
        item = qc.check_roi_outside_identical(img, img.copy(), None)
        self.assertEqual(item["status"], "pass")

    # ---- 2. 过磨 ----

    def test_oversmooth_distinguishes_blur(self) -> None:
        img = skin_texture()
        mask = metrics.skin_mask(img)
        blurred = cv2.GaussianBlur(img, (11, 11), 4.0)

        clean = qc.check_oversmooth(img, img, mask)
        smooth = qc.check_oversmooth(blurred, img, mask)

        self.assertEqual(clean["status"], "pass")
        self.assertAlmostEqual(clean["value"], 1.0, places=3)
        self.assertEqual(smooth["status"], "fail")
        self.assertLess(smooth["value"], qc.THRESHOLDS["oversmooth_min"])
        self.assertGreater(clean["value"], smooth["value"] + 0.3, "两者得分必须拉得开")

    # ---- 3. 接缝 ----

    def test_seam_detected_when_injected(self) -> None:
        img = skin_texture()
        clean = qc.check_seam(img)
        self.assertEqual(clean["status"], "pass")

        seamed = img.astype(np.int16)
        seamed[:, 224:] += 40  # 在默认边界 224 处制造台阶
        seamed = np.clip(seamed, 0, 255).astype(np.uint8)

        bad = qc.check_seam(seamed)
        self.assertEqual(bad["status"], "fail")
        self.assertGreater(bad["value"], qc.THRESHOLDS["seam_max"])

    # ---- 其它检查 ----

    def test_size_mismatch(self) -> None:
        img = skin_texture()
        smaller = cv2.resize(img, (256, 256))
        item = qc.check_size_match(smaller, img)
        self.assertEqual(item["status"], "fail")

    def test_clipping_absolute_without_ref(self) -> None:
        ok = np.full((64, 64, 3), 128, np.uint8)
        bad = np.full((64, 64, 3), 255, np.uint8)
        self.assertEqual(qc.check_clipping(ok)["status"], "pass")
        self.assertEqual(qc.check_clipping(bad)["status"], "fail")

    def test_clipping_relative_with_ref(self) -> None:
        """本来就有一片白背景不算错，新增截断才算。"""
        bright = np.full((64, 64, 3), 200, np.uint8)
        bright[:16, :] = 255  # 25% 白背景
        same = bright.copy()
        worse = bright.copy()
        worse[16:32, :] = 255  # 又多 25%

        self.assertEqual(qc.check_clipping(same, bright)["status"], "pass")
        item = qc.check_clipping(worse, bright)
        self.assertEqual(item["status"], "fail")
        self.assertGreater(item["value"], 0.2)

    def test_clipping_small_delta_is_warn_only(self) -> None:
        base = np.full((100, 100, 3), 200, np.uint8)
        nudged = base.copy()
        nudged[:2, :] = 255  # 2% 新增截断
        item = qc.check_clipping(nudged, base)
        self.assertEqual(item["status"], "warn")

    def test_full_run_without_models(self) -> None:
        img = skin_texture(256, 256)
        path = self.save(img, "in.png")
        result = qc.run(path)
        self.assertTrue(result["pass"])
        names = {c["name"] for c in result["checks"]}
        # 没有 tile 网格时不该查接缝（会把 ROI 硬边误报成接缝）
        self.assertNotIn("seam", names)
        self.assertIn("clipping", names)
        # 没有参照图时，依赖参照的检查不能出现
        self.assertNotIn("oversmooth", names)

    def test_full_run_with_reference(self) -> None:
        img = skin_texture(256, 256)
        ref_path = self.save(img, "ref.png")
        cur_path = self.save(cv2.GaussianBlur(img, (9, 9), 3.0), "cur.png")
        mask = metrics.skin_mask(img).astype(np.uint8) * 255
        mask_path = self.save(mask, "mask.png")

        result = qc.run(cur_path, ref_path=ref_path, mask_path=mask_path)
        self.assertFalse(result["pass"])
        by_name = {c["name"]: c for c in result["checks"]}
        self.assertEqual(by_name["oversmooth"]["status"], "fail")
        self.assertEqual(by_name["roi_outside_identical"]["status"], "fail")
        self.assertIsNotNone(result["suggest"], "失败时必须给可执行建议")

    # ---- 4. 性能 ----

    def test_large_image_under_one_second(self) -> None:
        img = skin_texture(1365, 2048)
        ref = img.copy()
        mask = metrics.skin_mask(img)
        started = time.monotonic()
        items = qc.run_checks(img, ref=ref, mask=mask)
        elapsed = time.monotonic() - started
        self.assertGreater(len(items), 4)
        self.assertLess(elapsed, 1.0, f"2048×1365 全量检查耗时 {elapsed:.3f}s，超过 1s")

    # ---- diff ----

    def test_diff_reports_psnr_and_outside_pixels(self) -> None:
        a = skin_texture(128, 128)
        b = a.copy()
        b[10, 10] = np.array([0, 0, 0], np.uint8)
        a_path = self.save(a, "a.png")
        b_path = self.save(b, "b.png")
        mask = np.ones(a.shape[:2], np.uint8) * 255
        mask[10, 10] = 0
        mask_path = self.save(mask, "m.png")

        got = qc.diff(a_path, b_path, mask_path)
        self.assertTrue(got["size_match"])
        self.assertEqual(got["outside_mask_changed_px"], 1)
        self.assertLess(got["changed_ratio"], 0.001)
        self.assertGreater(got["ssim"], 0.99)


class LargestFaceTest(unittest.TestCase):
    def test_bbox_area_helper(self) -> None:
        self.assertEqual(qc._bbox_area({"bbox": [0, 0, 10, 20]}), 200.0)
        self.assertEqual(qc._bbox_area({}), 0.0)
        self.assertEqual(qc._bbox_area({"bbox": [1, 2]}), 0.0)

    def test_plaster_uses_largest_face(self) -> None:
        """多脸时假面检查要看最大的那张，不能固定取 faces[0]。"""
        img = skin_texture(400, 400)
        # 大脸放在画面下半部（有脖子），小脸挤在角落
        big = {"bbox": [120, 160, 160, 160]}
        small = {"bbox": [0, 0, 30, 30]}
        items = qc.run_checks(img, ref=img.copy(), faces=[small, big])
        plaster = next(i for i in items if i["name"] == "plaster_face")
        self.assertNotEqual(plaster["status"], "skipped", "大脸应当能算出假面指标")


class MetricsTest(unittest.TestCase):
    def test_delta_e_identical_is_zero(self) -> None:
        lab = np.array([[[128.0, 128.0, 128.0]]], np.float32)
        self.assertAlmostEqual(float(metrics.delta_e00(lab, lab)[0, 0]), 0.0, places=6)

    def test_delta_e_grows_with_difference(self) -> None:
        base = np.array([[[128.0, 128.0, 128.0]]], np.float32)
        near = np.array([[[132.0, 128.0, 128.0]]], np.float32)
        far = np.array([[[190.0, 128.0, 128.0]]], np.float32)
        d_near = float(metrics.delta_e00(base, near)[0, 0])
        d_far = float(metrics.delta_e00(base, far)[0, 0])
        self.assertLess(d_near, d_far)
        self.assertGreater(d_far, 4.0)

    def test_psnr_identical_is_capped(self) -> None:
        a = np.zeros((8, 8, 3), np.uint8)
        self.assertEqual(metrics.psnr(a, a.copy()), 99.0)

    def test_skin_mask_hits_skin_not_background(self) -> None:
        img = np.zeros((64, 64, 3), np.uint8)
        img[:, :32] = (120, 160, 200)   # 肤色
        img[:, 32:] = (200, 60, 40)     # 蓝底
        mask = metrics.skin_mask(img)
        self.assertGreater(mask[:, :32].mean(), 0.7)
        self.assertLess(mask[:, 32:].mean(), 0.2)


class GateTest(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = self.tmp.name

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def save(self, img: np.ndarray, name: str = "in.png") -> str:
        path = os.path.join(self.dir, name)
        cv2.imwrite(path, img)
        return path

    def test_no_face_is_rejected(self) -> None:
        path = self.save(skin_texture(512, 512))
        got = gate.evaluate(path, faces=[])
        self.assertEqual(got["verdict"], "reject")
        self.assertTrue(got["warnings"])

    def test_small_face_is_rejected(self) -> None:
        path = self.save(skin_texture(1024, 1024))
        got = gate.evaluate(path, faces=[{"bbox": [400, 300, 60, 60]}])
        self.assertEqual(got["verdict"], "reject")
        by_name = {c["name"]: c for c in got["checks"]}
        self.assertEqual(by_name["face_area"]["status"], "fail")

    def test_good_face_passes(self) -> None:
        path = self.save(skin_texture(1024, 1024))
        got = gate.evaluate(path, faces=[{"bbox": [400, 300, 200, 200]}])
        self.assertEqual(got["verdict"], "pass", got)
        self.assertEqual(got["warnings"], [])

    def test_blurry_face_warns_but_does_not_block(self) -> None:
        img = cv2.GaussianBlur(skin_texture(1024, 1024), (21, 21), 8.0)
        path = self.save(img)
        got = gate.evaluate(path, faces=[{"bbox": [400, 300, 200, 200]}])
        self.assertEqual(got["verdict"], "warn")
        by_name = {c["name"]: c for c in got["checks"]}
        self.assertEqual(by_name["sharpness"]["status"], "warn")

    def test_side_face_warns(self) -> None:
        path = self.save(skin_texture(1024, 1024))
        got = gate.evaluate(
            path, faces=[{"bbox": [400, 300, 200, 200], "pose": {"yaw": 40.0, "roll": 3.0}}]
        )
        self.assertEqual(got["verdict"], "warn")
        by_name = {c["name"]: c for c in got["checks"]}
        self.assertEqual(by_name["pose"]["status"], "warn")

    def test_pose_from_landmarks_argument_is_used(self) -> None:
        path = self.save(skin_texture(1024, 1024))
        got = gate.evaluate(
            path,
            faces=[{"bbox": [400, 300, 200, 200]}],
            pose={"yaw": 10.0, "roll": 4.0, "eye_open": 0.62},
        )
        by_name = {c["name"]: c for c in got["checks"]}
        self.assertEqual(by_name["pose"]["status"], "pass", got)
        self.assertEqual(by_name["pose"]["value"]["yaw"], 10.0)
        self.assertEqual(by_name["eye_open"]["status"], "pass")
        self.assertEqual(got["verdict"], "pass", got)

    def test_closed_eyes_warn(self) -> None:
        path = self.save(skin_texture(1024, 1024))
        got = gate.evaluate(
            path,
            faces=[{"bbox": [400, 300, 200, 200]}],
            pose={"yaw": 3.0, "roll": 1.0, "eye_open": 0.18},
        )
        by_name = {c["name"]: c for c in got["checks"]}
        self.assertEqual(by_name["eye_open"]["status"], "warn", got)
        self.assertEqual(got["verdict"], "warn")

    def test_pose_missing_is_skipped_not_failed(self) -> None:
        path = self.save(skin_texture(1024, 1024))
        got = gate.evaluate(path, faces=[{"bbox": [400, 300, 200, 200]}])
        by_name = {c["name"]: c for c in got["checks"]}
        self.assertEqual(by_name["pose"]["status"], "skipped")
        self.assertEqual(by_name["eye_open"]["status"], "skipped")


if __name__ == "__main__":
    unittest.main()
