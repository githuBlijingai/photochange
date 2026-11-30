"""人脸修复（GPEN）的验收测试。

真权重 271MB 不入库；没有权重或 `WHITEN_SKIP_MODEL_TESTS=1` 时只跑几何 mask
的纯数学用例。GPEN 在 CPU 上单张约 7–10s，所以真模型用例只保留两条。
"""

from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

from whiten_worker import identity, imageio, qc, restore
from whiten_worker.protocol import WorkerError

ROOT = Path(__file__).resolve().parents[2]
SKIP = os.environ.get("WHITEN_SKIP_MODEL_TESTS") == "1"
HAS_WEIGHT = (ROOT / "models" / "gpen" / restore.MODEL_FILE).exists()


class GeometryTest(unittest.TestCase):
    def test_reference_points_follow_template(self) -> None:
        points = restore.reference_points(512)
        self.assertEqual(points.shape, (5, 2))
        # 左眼在右眼左侧、嘴在眼睛下方；整体落在画面中心附近。
        self.assertLess(points[0, 0], points[1, 0])
        self.assertGreater(points[3, 1], points[0, 1])
        self.assertTrue(150 < points[2, 0] < 360, points[2])
        self.assertTrue(150 < points[2, 1] < 360, points[2])

    def test_reference_points_scale_with_size(self) -> None:
        small = restore.reference_points(256)
        big = restore.reference_points(512)
        np.testing.assert_allclose(big, small * 2.0, rtol=1e-9)

    def test_paste_mask_is_feathered(self) -> None:
        mask = restore._paste_mask(512)
        self.assertEqual(mask.shape, (512, 512, 3))
        self.assertGreaterEqual(float(mask[256, 256, 0]), 0.99)
        self.assertLess(float(mask[0, 0, 0]), 1e-3)
        self.assertLess(float(mask[5, 256, 0]), 1.0)


@unittest.skipIf(SKIP, "WHITEN_SKIP_MODEL_TESTS=1")
@unittest.skipUnless(HAS_WEIGHT, "没有 GPEN 权重（models/gpen/pytorch_model.pt，271MB，不入库）")
class RestoreModelTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        os.environ.setdefault("WHITEN_MODELS_DIR", str(ROOT / "models"))
        cls.handle = restore.load()

    def test_restores_only_inside_mask(self) -> None:
        source = str(ROOT / "samples" / "face_test.jpg")
        with tempfile.TemporaryDirectory() as tmp:
            out = str(Path(tmp) / "restored.png")
            mask = str(Path(tmp) / "mask.png")
            result = restore.restore(source, out, mask, strength=1.0, handle=self.handle)

            original = imageio.imread(source)
            restored = imageio.imread(out)
            mask_img = imageio.imread(mask, cv2.IMREAD_GRAYSCALE)

            self.assertEqual(result["width"], original.shape[1])
            self.assertEqual(result["height"], original.shape[0])
            self.assertEqual(restored.shape, original.shape)
            self.assertEqual(result["faces_restored"], 1)
            self.assertGreater(result["mask_ratio"], 0.05)

            # mask 是二值"允许变化"区域，且外面必须逐字节一致（硬断言）。
            self.assertEqual(set(np.unique(mask_img)).issubset({0, 255}), True)
            inside = mask_img > 127
            self.assertGreater(int(inside.sum()), 0)
            diff = np.abs(restored.astype(np.int16) - original.astype(np.int16)).max(axis=2)
            self.assertEqual(int(diff[~inside].sum()), 0, "mask 外不允许有像素变化")
            self.assertGreater(int((diff[inside] > 0).sum()), 100, "人脸 ROI 内应有变化")

            got = identity.compare(source, out, handle=None)
            self.assertTrue(got["aligned"])
            self.assertGreaterEqual(got["cosine"], 0.72, "修复后必须还是同一个人")

            report = qc.run(out, ref_path=source, mask_path=mask)
            roi = next(c for c in report["checks"] if c["name"] == "roi_outside_identical")
            self.assertEqual(roi["status"], "pass", roi)
            self.assertEqual(roi["value"], 0, roi)

    def test_no_face_is_rejected(self) -> None:
        source = str(ROOT / "samples" / "sr_in_512.png")
        with tempfile.TemporaryDirectory() as tmp:
            out = str(Path(tmp) / "restored.png")
            with self.assertRaises(WorkerError) as ctx:
                restore.restore(source, out, handle=self.handle)
        self.assertEqual(ctx.exception.code, "no_face")


if __name__ == "__main__":
    unittest.main()
