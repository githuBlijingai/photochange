"""身份一致性（ArcFace）的验收测试。

真权重随仓库走（`models/arcface/w600k_mbf.onnx`，13MB），没有权重或
`WHITEN_SKIP_MODEL_TESTS=1` 时只跑相似变换的纯数学用例。
"""

from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

from whiten_worker import identity, imageio
from whiten_worker.protocol import WorkerError

ROOT = Path(__file__).resolve().parents[2]
SKIP = os.environ.get("WHITEN_SKIP_MODEL_TESTS") == "1"
HAS_WEIGHT = (ROOT / "models" / "arcface" / identity.MODEL_FILE).exists()


class SimilarityTransformTest(unittest.TestCase):
    """5 点相似变换是纯数学，不需要任何权重。"""

    def test_identity_points_map_to_template(self) -> None:
        matrix = identity.similarity_transform(identity.ARCFACE_TEMPLATE)
        mapped = cv2.transform(identity.ARCFACE_TEMPLATE.reshape(1, -1, 2).astype(np.float32), matrix[:2])[0]
        np.testing.assert_allclose(mapped, identity.ARCFACE_TEMPLATE, atol=1e-4)

    def test_recovers_scale_rotation_translation(self) -> None:
        angle = 17.0
        scale = 1.8
        shift = np.array([21.0, -13.0])
        rotation = cv2.getRotationMatrix2D((0.0, 0.0), angle, scale)
        wanted = identity.ARCFACE_TEMPLATE @ rotation[:, :2].T + rotation[:, 2] + shift

        matrix = identity.similarity_transform(wanted)
        mapped = cv2.transform(wanted.reshape(1, -1, 2).astype(np.float32), matrix[:2])[0]
        np.testing.assert_allclose(mapped, identity.ARCFACE_TEMPLATE, atol=1e-3)

    def test_align_returns_112_square(self) -> None:
        img = np.zeros((240, 320, 3), np.uint8)
        crop = identity.align(img, identity.ARCFACE_TEMPLATE)
        self.assertEqual(crop.shape, (identity.INPUT_SIZE, identity.INPUT_SIZE, 3))

    def test_bad_points_raise(self) -> None:
        with self.assertRaises(ValueError):
            identity.similarity_transform(np.zeros((4, 2), np.float32))


@unittest.skipIf(SKIP, "WHITEN_SKIP_MODEL_TESTS=1")
@unittest.skipUnless(HAS_WEIGHT, "没有 ArcFace 权重（models/arcface/）")
class IdentityModelTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        os.environ.setdefault("WHITEN_MODELS_DIR", str(ROOT / "models"))
        cls.handle = identity.load()
        from whiten_worker import landmarks

        cls.facemesh = landmarks.load()

    def compare(self, a: str, b: str) -> dict:
        return identity.compare(str(ROOT / "samples" / a), str(ROOT / "samples" / b), handle=self.handle, facemesh_handle=self.facemesh)

    def test_same_person_different_grading(self) -> None:
        got = self.compare("face_test.jpg", "face_test_warm.jpg")
        self.assertEqual(got["verdict"], "pass")
        self.assertTrue(got["pass"])
        self.assertTrue(got["aligned"])
        self.assertGreaterEqual(got["cosine"], 0.8, "同人同机位的调色差异应明显高于阈值")

    def test_same_person_different_shot_is_above_threshold(self) -> None:
        # 同一个人、不同姿势 + 抬头：这是本仓库最难的正面用例。
        # 移动端 ArcFace 在这对图上只有 0.72 出头，r50 也只有 0.767——是姿态
        # 差异，不是权重体积，所以阈值按 PLAN 的 0.72 走，别为了单张图往上调。
        got = self.compare("retouch_example_1.jpg", "retouch_example_2.jpg")
        self.assertEqual(got["verdict"], "pass")
        self.assertGreaterEqual(got["cosine"], identity.PASS_THRESHOLD)
        self.assertLess(got["cosine"], 0.8)

    def test_different_people_are_far_below_threshold(self) -> None:
        for a, b in [
            ("face_test.jpg", "smile_cc0.jpg"),
            ("face_test.jpg", "retouch_example_1.jpg"),
            ("smile_cc0.jpg", "retouch_example_2.jpg"),
        ]:
            got = self.compare(a, b)
            self.assertEqual(got["verdict"], "fail", f"{a} vs {b}")
            self.assertLess(got["cosine"], 0.5, f"{a} vs {b}")

    def test_result_explains_itself(self) -> None:
        got = self.compare("face_test.jpg", "face_test_warm.jpg")
        self.assertEqual(got["threshold"], identity.PASS_THRESHOLD)
        self.assertEqual(got["model"], "arcface/w600k_mbf.onnx")
        for side in ("a", "b"):
            info = got[side]
            self.assertTrue(info["aligned"])
            self.assertEqual(info["embedding_dim"], identity.EMBEDDING_DIM)
            self.assertLessEqual(abs(info["yaw"]), identity.MAX_YAW_DEG)
            self.assertRegex(info["face_hash"], r"^[0-9a-f]{128}$")
        self.assertGreaterEqual(got["elapsed_ms"], 0)

    def test_face_hash_is_stable_and_discriminating(self) -> None:
        same = self.compare("face_test.jpg", "face_test_warm.jpg")
        same_again = self.compare("face_test.jpg", "face_test.jpg")
        other = self.compare("face_test.jpg", "smile_cc0.jpg")
        self.assertEqual(same_again["a"]["face_hash"], same_again["b"]["face_hash"])
        # 同人：多数符号位相同；不同人：接近随机一半。
        self.assertGreater(_bit_agreement(same["a"]["face_hash"], same["b"]["face_hash"]), 0.75)
        self.assertLess(_bit_agreement(other["a"]["face_hash"], other["b"]["face_hash"]), 0.65)

    def test_side_face_is_degraded_not_falsely_passed(self) -> None:
        # 合成侧脸：把正脸横向压到 0.72，FaceMesh 的 yaw 会超过上限或直接失败。
        bgr = imageio.imread(str(ROOT / "samples" / "face_test.jpg"))
        height, width = bgr.shape[:2]
        matrix = np.array([[0.72, 0, (1 - 0.72) * width / 2], [0, 1, 0]], np.float64)
        warped = cv2.warpAffine(bgr, matrix, (width, height), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)

        with tempfile.TemporaryDirectory() as tmp:
            path = str(Path(tmp) / "side.jpg")
            imageio.imwrite(path, warped)
            got = identity.compare(
                str(ROOT / "samples" / "face_test.jpg"),
                path,
                handle=self.handle,
                facemesh_handle=self.facemesh,
            )
        self.assertEqual(got["verdict"], "degraded")
        self.assertFalse(got["pass"])
        self.assertFalse(got["aligned"])
        self.assertIsNone(got["cosine"])
        self.assertIn(got["reason"], {"pose", "pose_unavailable"})

    def test_occluded_face_is_degraded(self) -> None:
        bgr = imageio.imread(str(ROOT / "samples" / "face_test.jpg"))
        covered = bgr.copy()
        covered[150:400, 180:380] = 0
        with tempfile.TemporaryDirectory() as tmp:
            path = str(Path(tmp) / "occluded.jpg")
            imageio.imwrite(path, covered)
            got = identity.compare(
                str(ROOT / "samples" / "face_test.jpg"),
                path,
                handle=self.handle,
                facemesh_handle=self.facemesh,
            )
        self.assertEqual(got["verdict"], "degraded")
        self.assertFalse(got["aligned"])
        self.assertIsNone(got["cosine"])
        self.assertIn(got["reason"], {"no_face", "pose_unavailable"})

    def test_missing_file_is_not_found(self) -> None:
        with self.assertRaises(WorkerError) as ctx:
            identity.compare("/nope/a.jpg", str(ROOT / "samples" / "face_test.jpg"), handle=self.handle)
        self.assertEqual(ctx.exception.code, "not_found")


def _bit_agreement(a: str, b: str) -> float:
    x = int(a, 16) ^ int(b, 16)
    return 1.0 - bin(x).count("1") / 512.0


if __name__ == "__main__":
    unittest.main()
