"""FaceMesh 与牙齿/眼白 mask 的验收测试。

需要 `models/facemesh/face_landmarker_478.onnx` 与 `models/face_detection/`。
不跑真模型时用 `WHITEN_SKIP_MODEL_TESTS=1` 跳过（CI 没权重时用）。

    ../.venv/bin/python -m unittest tests.test_teeth
"""

from __future__ import annotations

import os
import unittest
from pathlib import Path
from unittest import mock

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
os.environ.setdefault("WHITEN_MODELS_DIR", str(ROOT / "models"))

from whiten_worker import faces, imageio, landmarks, ops, teeth  # noqa: E402
from whiten_worker.protocol import WorkerError  # noqa: E402

SKIP = os.environ.get("WHITEN_SKIP_MODEL_TESTS") == "1"


def load(name: str) -> tuple[np.ndarray, list[dict]]:
    img = imageio.imread(str(ROOT / "samples" / name))
    return img, faces.detect(img)


class LandmarkTest(unittest.TestCase):
    @unittest.skipIf(SKIP, "跳过真模型测试")
    def test_478_points_and_iris_alignment(self) -> None:
        img, detected = load("face_test.jpg")
        self.assertTrue(detected)
        preds = landmarks.predict_faces(img, detected)
        self.assertEqual(len(preds), 1)
        pred = preds[0]
        self.assertEqual(pred["points"].shape, (478, 3))
        self.assertGreater(pred["score"], 0.9)

        # 虹膜中心应与 YuNet 的双眼关键点接近（<10% 脸宽）。
        face_w = detected[0]["bbox"][2]
        eyes = np.asarray(detected[0]["landmarks"][:2])
        iris = np.asarray([pred["points"][468, :2], pred["points"][473, :2]])
        distances = np.linalg.norm(iris - eyes, axis=1)
        self.assertLess(float(distances.max()), 0.10 * face_w, distances)

        for key in ("yaw", "roll", "eye_open", "eye_distance"):
            self.assertIn(key, pred["pose"])
            self.assertTrue(np.isfinite(pred["pose"][key]))
        self.assertGreater(pred["pose"]["eye_open"], 0.05)
        self.assertLess(pred["pose"]["eye_open"], 2.0)

    def test_missing_model_reports_unavailable(self) -> None:
        with mock.patch.object(landmarks, "_model_path", return_value=None):
            with mock.patch.object(landmarks, "_NET", None):
                with self.assertRaises(WorkerError) as ctx:
                    landmarks._load_net()
        self.assertEqual(ctx.exception.code, "model_unavailable")


class TeethTest(unittest.TestCase):
    @unittest.skipIf(SKIP, "跳过真模型测试")
    def setUp(self) -> None:
        self.img, self.detected = load("smile_cc0.jpg")
        self.pred = landmarks.predict_faces(self.img, self.detected)[0]

    @unittest.skipIf(SKIP, "跳过真模型测试")
    def test_mask_lands_on_visible_teeth(self) -> None:
        result = teeth.build_teeth_mask(self.img, self.pred["points"])
        self.assertTrue(result["ok"], result)
        self.assertGreaterEqual(result["pixels"], teeth.TEETH_MIN_PX)
        self.assertGreaterEqual(result["coverage"], teeth.TEETH_MIN_COVERAGE)
        # 牙齿必须落在内唇多边形的外接框附近，不能跑到脸颊/鼻子。
        poly = self.pred["points"][teeth.INNER_LIPS, :2]
        x0, y0 = poly.min(axis=0)
        x1, y1 = poly.max(axis=0)
        ys, xs = np.where(result["mask"] > 0)
        self.assertGreater(xs.min(), x0 - 0.3 * (x1 - x0))
        self.assertLess(xs.max(), x1 + 0.3 * (x1 - x0))
        self.assertGreater(ys.min(), y0 - 0.3 * (y1 - y0))
        self.assertLess(ys.max(), y1 + 0.3 * (y1 - y0))

    @unittest.skipIf(SKIP, "跳过真模型测试")
    def test_whiten_changes_teeth_and_preserves_outside(self) -> None:
        meta = ops.apply_op(
            self.img,
            "teeth_whiten",
            strength=0.8,
            region="teeth",
            faces=self.detected,
        )
        mask = meta["mask"] > 0
        out = meta["image"]
        self.assertTrue(np.array_equal(out[~mask], self.img[~mask]))
        self.assertGreater(int((out[mask] != self.img[mask]).any(axis=1).sum()), 0)

        lab_in = cv2.cvtColor(self.img, cv2.COLOR_BGR2LAB).astype(np.float32)
        lab_out = cv2.cvtColor(out, cv2.COLOR_BGR2LAB).astype(np.float32)
        self.assertGreater(
            float(lab_out[..., 0][mask].mean() - lab_in[..., 0][mask].mean()), 0.5
        )
        self.assertLess(
            float(lab_out[..., 2][mask].mean() - lab_in[..., 2][mask].mean()), 0.0
        )

    @unittest.skipIf(SKIP, "跳过真模型测试")
    def test_closed_mouth_degrades_to_no_teeth(self) -> None:
        img, detected = load("face_test.jpg")
        with self.assertRaises(WorkerError) as ctx:
            ops.apply_op(
                img, "teeth_whiten", strength=0.6, region="teeth", faces=detected
            )
        self.assertEqual(ctx.exception.code, "no_teeth")

    @unittest.skipIf(SKIP, "跳过真模型测试")
    def test_teeth_op_requires_teeth_region(self) -> None:
        with self.assertRaises(WorkerError) as ctx:
            ops.apply_op(
                self.img, "teeth_whiten", strength=0.5, region="all", faces=self.detected
            )
        self.assertEqual(ctx.exception.code, "bad_request")

    @unittest.skipIf(SKIP, "跳过真模型测试")
    def test_strength_zero_keeps_teeth_op_identity(self) -> None:
        meta = ops.apply_op(
            self.img, "teeth_whiten", strength=0.0, region="teeth", faces=self.detected
        )
        self.assertTrue(np.array_equal(meta["image"], self.img))
        self.assertEqual(meta["changed_px"], 0)


class EyeTest(unittest.TestCase):
    @unittest.skipIf(SKIP, "跳过真模型测试")
    def test_eye_white_brightens_without_hue_shift(self) -> None:
        img, detected = load("face_test.jpg")
        meta = ops.apply_op(
            img, "eye_brighten", strength=0.8, region="eye_white", faces=detected
        )
        mask = meta["mask"] > 0
        out = meta["image"]
        self.assertGreater(int(mask.sum()), 6)
        self.assertTrue(np.array_equal(out[~mask], img[~mask]))

        lab_in = cv2.cvtColor(img, cv2.COLOR_BGR2LAB).astype(np.float32)
        lab_out = cv2.cvtColor(out, cv2.COLOR_BGR2LAB).astype(np.float32)
        self.assertGreater(
            float(lab_out[..., 0][mask].mean() - lab_in[..., 0][mask].mean()), 0.5
        )
        # 只动 L：a/b 的均值变化要接近 0。
        self.assertLess(abs(float(lab_out[..., 1][mask].mean() - lab_in[..., 1][mask].mean())), 0.5)
        self.assertLess(abs(float(lab_out[..., 2][mask].mean() - lab_in[..., 2][mask].mean())), 0.5)

    @unittest.skipIf(SKIP, "跳过真模型测试")
    def test_eye_op_requires_eye_region(self) -> None:
        img, detected = load("face_test.jpg")
        with self.assertRaises(WorkerError) as ctx:
            ops.apply_op(
                img, "eye_brighten", strength=0.5, region="teeth", faces=detected
            )
        self.assertEqual(ctx.exception.code, "bad_request")

    @unittest.skipIf(SKIP, "跳过真模型测试")
    def test_lips_and_teeth_do_not_overlap(self) -> None:
        img, detected = load("smile_cc0.jpg")
        pred = landmarks.predict_faces(img, detected)[0]
        lips = teeth.build_lips_mask(img, pred["points"])
        visible_teeth = teeth.build_teeth_mask(img, pred["points"])
        self.assertGreater(lips["pixels"], 0)
        self.assertGreater(visible_teeth["pixels"], 0)
        overlap = int(((lips["mask"] > 0) & (visible_teeth["mask"] > 0)).sum())
        self.assertEqual(overlap, 0, "嘴唇环与牙齿不能重叠")
        outer = teeth._fill(img.shape[:2], pred["points"][teeth.OUTER_LIPS, :2])
        self.assertLess(lips["pixels"], int((outer > 0).sum()), "嘴唇环不能填满整个外唇")


if __name__ == "__main__":
    unittest.main()
