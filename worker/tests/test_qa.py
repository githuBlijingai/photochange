"""质量评估（qa）的验收测试。

MUSIQ 是可选增强：本机装不上也必须能给出"手工分 + 降级原因"，不能报错。
手工分的验收只看**可区分性**（清晰图分数明显高于模糊图），不追求绝对数值。
"""

from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

from whiten_worker import imageio, qa
from whiten_worker.models.vendor import musiq as musiq_impl

ROOT = Path(__file__).resolve().parents[2]


class ManualScoreTest(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = self.tmp.name

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def _blurred(self) -> str:
        img = imageio.imread(str(ROOT / "samples" / "face_test.jpg"))
        blur = cv2.GaussianBlur(img, (0, 0), 3.0)
        path = os.path.join(self.dir, "blur.png")
        imageio.imwrite(path, blur)
        return path

    def test_sharp_scores_higher_than_blurred(self) -> None:
        sharp = qa.assess(str(ROOT / "samples" / "face_test.jpg"))
        blur = qa.assess(self._blurred())
        self.assertGreater(sharp["manual"]["score"], blur["manual"]["score"] + 10)
        self.assertGreater(sharp["manual"]["components"]["sharpness"], 100)
        self.assertLess(blur["manual"]["components"]["sharpness"], 50)

    def test_score_is_bounded_and_explained(self) -> None:
        got = qa.assess(str(ROOT / "samples" / "face_test.jpg"))
        self.assertGreaterEqual(got["score"], 0.0)
        self.assertLessEqual(got["score"], 100.0)
        for key in ("sharpness", "noise_sigma", "clipping", "contrast"):
            self.assertIn(key, got["manual"]["components"])
        self.assertEqual(got["manual"]["weights"], qa.WEIGHTS)
        self.assertEqual(got["width"], 512)

    def test_without_musiq_is_degraded_with_reason(self) -> None:
        got = qa.assess(str(ROOT / "samples" / "face_test.jpg"))
        self.assertTrue(got["degraded"], "没有 MUSIQ 时必须标注降级")
        self.assertEqual(got["score_source"], "manual")
        self.assertIn("MUSIQ", got["degraded_reason"])
        self.assertIsNone(got["musiq"])

    def test_musiq_failure_falls_back_to_manual(self) -> None:
        class Boom:
            def __call__(self, _tensor):
                raise RuntimeError("musiq 推理炸了")

        got = qa.assess(
            str(ROOT / "samples" / "face_test.jpg"),
            musiq={"model": Boom()},
        )
        self.assertTrue(got["degraded"])
        self.assertEqual(got["score_source"], "manual")
        self.assertIn("推理失败", got["degraded_reason"])
        self.assertGreater(got["score"], 0.0)

    def test_musiq_score_is_used_when_available(self) -> None:
        class Fixed:
            def __call__(self, tensor):
                import torch

                self.shape = tuple(tensor.shape)
                return torch.tensor([[72.5]])

        fake = Fixed()
        got = qa.assess(str(ROOT / "samples" / "face_test.jpg"), musiq={"model": fake})
        self.assertFalse(got["degraded"])
        self.assertEqual(got["score_source"], "musiq")
        self.assertEqual(got["score"], 72.5)
        # NCHW、3 通道
        self.assertEqual(fake.shape[0], 1)
        self.assertEqual(fake.shape[1], 3)

    def test_face_ratio_reported_when_faces_given(self) -> None:
        got = qa.assess(
            str(ROOT / "samples" / "face_test.jpg"),
            faces=[{"bbox": [100, 100, 200, 200]}],
        )
        self.assertEqual(got["manual"]["face"]["short_side"], 200.0)
        self.assertGreater(got["manual"]["face"]["ratio"], 0.3)


@unittest.skipUnless(
    (ROOT / "models" / "musiq" / musiq_impl.WEIGHT_NAME).exists(),
    "没有 MUSIQ 权重（models/musiq/，104MB，未入库）",
)
class RealMusiqTest(unittest.TestCase):
    """真权重的 MUSIQ：KonIQ 尺度，越高越好。"""

    @classmethod
    def setUpClass(cls) -> None:
        os.environ.setdefault("WHITEN_MODELS_DIR", str(ROOT / "models"))
        cls.handle = qa.load()

    def test_sharp_scores_much_higher_than_blurred(self) -> None:
        img = imageio.imread(str(ROOT / "samples" / "face_test.jpg"))
        sharp = qa.assess(str(ROOT / "samples" / "face_test.jpg"), musiq=self.handle)
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "blur.png")
            imageio.imwrite(path, cv2.GaussianBlur(img, (0, 0), 3.0))
            blur = qa.assess(path, musiq=self.handle)
        self.assertEqual(sharp["score_source"], "musiq")
        self.assertFalse(sharp["degraded"])
        self.assertGreater(sharp["score"], blur["score"] + 20)
        self.assertGreater(sharp["score"], 40.0)
        self.assertLess(blur["score"], 40.0)

    def test_score_is_on_koniq_scale(self) -> None:
        got = qa.assess(str(ROOT / "samples" / "smile_cc0.jpg"), musiq=self.handle)
        self.assertGreater(got["score"], 0.0)
        self.assertLess(got["score"], 100.0)
        self.assertIsNotNone(got["musiq"])


if __name__ == "__main__":
    unittest.main()
