"""磨皮的几何与粘贴逻辑测试。

真模型推理慢（且依赖 300MB 权重），所以默认用假的 `_predict_roi` 验证
"ROI 外不动、尺寸不变、坐标换算"这些硬验收；真模型用例用环境变量开启。

    WHITEN_RUN_SLOW=1 python -m unittest tests.test_retouch
"""

from __future__ import annotations

import os
import tempfile
import unittest
from unittest import mock

import cv2
import numpy as np
import torch

from whiten_worker import imageio, metrics
from whiten_worker.models import retouch as retouch_model
from whiten_worker.models.vendor.skin_retouch import get_crop_bbox, gen_diffuse_mask
from whiten_worker.protocol import WorkerError


def textured(height: int = 320, width: int = 320) -> np.ndarray:
    rng = np.random.default_rng(3)
    yy, xx = np.mgrid[0:height, 0:width]
    grain = np.sin(xx / 2.3) * 10 + np.cos(yy / 3.1) * 9 + rng.normal(0, 12, (height, width))
    img = np.zeros((height, width, 3), np.float32)
    for channel, value in enumerate((120.0, 160.0, 200.0)):
        img[:, :, channel] = np.clip(value + grain, 0, 255)
    return img.astype(np.uint8)


class FakePredict:
    """把 ROI 整块涂成固定颜色，方便判断"到底改了哪一块"。"""

    def __init__(self, value: int = 90):
        self.value = value

    def __call__(self, handle, roi, degree, smooth_border):
        h, w = roi.shape[2], roi.shape[3]
        out = np.full((h, w, 3), self.value, np.uint8)
        return out, 0.25


class RetouchGeometryTest(unittest.TestCase):
    def setUp(self) -> None:
        self.img = textured()

    def test_no_face_raises(self) -> None:
        with self.assertRaises(WorkerError) as ctx:
            retouch_model.retouch({"stub": False}, self.img, [])
        self.assertEqual(ctx.exception.code, "no_face")

    @mock.patch.object(retouch_model, "_predict_roi", FakePredict())
    def test_size_unchanged_and_outside_untouched(self) -> None:
        faces = [{"bbox": [100, 80, 120, 120], "score": 1.0}]
        result = retouch_model.retouch({"stub": False}, self.img, faces, degree=0.8)
        out = result["image"]

        self.assertEqual(out.shape, self.img.shape)
        self.assertEqual((result["width"], result["height"]), (320, 320))

        roi_mask = np.zeros(self.img.shape[:2], bool)
        for x, y, w, h in result["regions"]:
            roi_mask[y : y + h, x : x + w] = True
        changed = (out != self.img).any(axis=2) & ~roi_mask
        self.assertEqual(int(changed.sum()), 0, "ROI 外必须逐像素不变")
        self.assertGreater(int((out != self.img).any(axis=2).sum()), 0, "ROI 内应当被改动")

    @mock.patch.object(retouch_model, "_predict_roi", FakePredict())
    def test_region_is_square_and_enlarged(self) -> None:
        faces = [{"bbox": [100, 80, 120, 120], "score": 1.0}]
        result = retouch_model.retouch({"stub": False}, self.img, faces)
        x, y, w, h = result["regions"][0]
        self.assertGreater(w, 120, "ROI 应当比人脸框大")
        self.assertLessEqual(abs(w - h), 1, "ROI 应当是正方形")
        # 中心大致对齐原框中心
        self.assertLess(abs((x + w / 2) - 160), 8)
        self.assertLess(abs((y + h / 2) - 140), 8)

    @mock.patch.object(retouch_model, "_predict_roi", FakePredict())
    def test_degree_is_clamped(self) -> None:
        faces = [{"bbox": [100, 80, 120, 120], "score": 1.0}]
        result = retouch_model.retouch({"stub": False}, self.img, faces, degree=5.0)
        self.assertEqual(result["degree"], 1.0)
        result = retouch_model.retouch({"stub": False}, self.img, faces, degree=-2.0)
        self.assertEqual(result["degree"], 0.0)

    def test_tiny_face_is_rejected(self) -> None:
        faces = [{"bbox": [10, 10, 4, 4], "score": 1.0}]
        with self.assertRaises(WorkerError) as ctx:
            retouch_model.retouch({"stub": False}, self.img, faces)
        self.assertEqual(ctx.exception.code, "no_face")

    def test_bbox_conversion_is_xywh(self) -> None:
        """我们的 bbox 是 [x,y,w,h]；get_crop_bbox 要 xyxy。换算错会让 ROI 跑到别处。"""
        crops = get_crop_bbox([{"bbox": [100, 80, 220, 200], "score": 1.0}])
        box = crops[0]
        self.assertAlmostEqual((box["x1"] + box["x2"]) / 2, 160, delta=2)
        self.assertAlmostEqual((box["y1"] + box["y2"]) / 2, 140, delta=2)
        self.assertGreater(box["x2"] - box["x1"], 120)

    def test_diffuse_mask_shape_and_edges(self) -> None:
        mask = gen_diffuse_mask()
        self.assertEqual(mask.shape, (500, 500, 3))
        self.assertAlmostEqual(float(mask[0, 0, 0]), 0.0, places=5)
        self.assertAlmostEqual(float(mask[250, 250, 0]), 1.0, places=5)


class RecordingGenerator:
    """记录网络实际收到的张量，用来钉死通道顺序。"""

    def __init__(self) -> None:
        self.inputs: list[torch.Tensor] = []

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        self.inputs.append(x.detach().clone())
        return torch.full((x.shape[0], 3, x.shape[2], x.shape[3]), 0.5)


class ChannelOrderTest(unittest.TestCase):
    def test_generator_receives_rgb(self) -> None:
        """模型吃 RGB。喂 BGR 不会报错，只会让混合图恒等于 0.5（等于没改）。

        构造一个只有通道顺序能区分的输入：B=-1, G=0, R=+1。
        """
        roi = torch.zeros(1, 3, 64, 64)
        roi[0, 0] = -1.0  # B
        roi[0, 1] = 0.0  # G
        roi[0, 2] = 1.0  # R

        generator = RecordingGenerator()
        handle = {
            "generator": generator,
            "diffuse_mask": torch.ones(1, 3, 16, 16),
        }
        retouch_model._predict_roi(handle, roi, degree=1.0, smooth_border=False)

        received = generator.inputs[0]
        self.assertGreater(float(received[0, 0].mean()), 0.9, "第一通道应当是 R")
        self.assertLess(float(received[0, 2].mean()), -0.9, "第三通道应当是 B")

    def test_output_is_bgr(self) -> None:
        """输出要转回 BGR，否则写回原图会红蓝互换。"""
        roi = torch.zeros(1, 3, 64, 64)
        roi[0, 0] = -1.0
        roi[0, 2] = 1.0

        class AsIs:
            def __call__(self, x):
                return torch.zeros(x.shape[0], 3, x.shape[2], x.shape[3])

        handle = {"generator": AsIs(), "diffuse_mask": torch.ones(1, 3, 16, 16)}
        pred, _ = retouch_model._predict_roi(handle, roi, degree=1.0, smooth_border=False)
        # mg=0 => out = x^2，R 通道原为 +1 → 255，B 通道原为 -1 → 255（对称），
        # 所以用非对称输入更可靠：
        roi2 = torch.zeros(1, 3, 64, 64)
        roi2[0, 0] = 0.0  # B 灰
        roi2[0, 2] = 1.0  # R 白
        pred2, _ = retouch_model._predict_roi(handle, roi2, degree=1.0, smooth_border=False)
        # mg=0 → out = x²；R 原 1.0 → 255，B 原 0.0 → 64
        self.assertGreater(int(pred2[..., 2].mean()), 250, "第 2 通道（R）应为白")
        self.assertLess(int(pred2[..., 0].mean()), 70, "第 0 通道（B）应为灰")
        self.assertGreater(int(pred2[..., 0].mean()), 40, "第 0 通道（B）应为灰而不是黑")


class MaskOutputTest(unittest.TestCase):
    @mock.patch.object(retouch_model, "_predict_roi", FakePredict())
    def test_mask_covers_exactly_the_regions(self) -> None:
        img = textured()
        faces = [{"bbox": [100, 80, 120, 120], "score": 1.0}]
        with tempfile.TemporaryDirectory() as tmp:
            mask_path = os.path.join(tmp, "skin.png")
            result = retouch_model.retouch(
                {"stub": False}, img, faces, mask_output=mask_path
            )
            self.assertTrue(os.path.exists(mask_path))
            mask = imageio.imread(mask_path, cv2.IMREAD_GRAYSCALE)
            self.assertEqual(mask.shape, img.shape[:2])

        expected = np.zeros(img.shape[:2], np.uint8)
        for x, y, w, h in result["regions"]:
            expected[y : y + h, x : x + w] = 255
        np.testing.assert_array_equal(mask, expected)


@unittest.skipUnless(os.environ.get("WHITEN_RUN_SLOW"), "需要真实权重，设 WHITEN_RUN_SLOW=1")
class RetouchRealModelTest(unittest.TestCase):
    def test_real_model_changes_only_roi(self) -> None:
        path = os.path.join(os.path.dirname(__file__), "..", "..", "samples", "retouch_example_1.jpg")
        if not os.path.exists(path):
            self.skipTest("缺少样例图")
        img = imageio.imread(path)

        from whiten_worker import faces as face_detect

        found = face_detect.detect(img)
        self.assertTrue(found, "样例图应当能检测到人脸")

        handle = retouch_model.load(None)
        result = retouch_model.retouch(handle, img, found, degree=1.0)
        out = result["image"]

        self.assertEqual(out.shape, img.shape)
        roi_mask = np.zeros(img.shape[:2], bool)
        for x, y, w, h in result["regions"]:
            roi_mask[y : y + h, x : x + w] = True
        changed_outside = (out != img).any(axis=2) & ~roi_mask
        self.assertEqual(int(changed_outside.sum()), 0)
        self.assertGreater(result["mask_coverage"], 0.002, "真模型应当产生可见的改动")

        gray_before = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        gray_after = cv2.cvtColor(out, cv2.COLOR_BGR2GRAY)
        ratio = metrics.laplacian_var(gray_after) / max(metrics.laplacian_var(gray_before), 1e-6)
        self.assertGreater(ratio, qc_oversmooth_threshold(), "过磨会被 QC 判 fail")


def qc_oversmooth_threshold() -> float:
    from whiten_worker import qc

    return qc.THRESHOLDS["oversmooth_min"]


if __name__ == "__main__":
    unittest.main()
