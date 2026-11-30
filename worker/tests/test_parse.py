"""部件定位（BiSeNet 19 类）的验收测试。

权重在 `models/face_parsing/face_parser_bisenet.onnx`。没有权重时用
`WHITEN_SKIP_MODEL_TESTS=1` 跳过真模型用例；类别合并/连通域那部分不需要模型。

    ../.venv/bin/python -m unittest tests.test_parse
"""

from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
os.environ.setdefault("WHITEN_MODELS_DIR", str(ROOT / "models"))

from whiten_worker import imageio, parse  # noqa: E402

SKIP = os.environ.get("WHITEN_SKIP_MODEL_TESTS") == "1"


def synthetic_labels() -> np.ndarray:
    """64×64 合成标注：中间一块 skin，右上一块 hair，底下 neck。"""
    labels = np.zeros((64, 64), np.uint8)
    labels[16:48, 16:48] = parse._INDEX["skin"]
    labels[0:12, 0:64] = parse._INDEX["hair"]
    labels[48:64, 0:64] = parse._INDEX["neck"]
    labels[24:28, 26:30] = parse._INDEX["l_eye"]
    labels[24:28, 34:38] = parse._INDEX["r_eye"]
    return labels


class LabelMergeTest(unittest.TestCase):
    def test_part_merges_labels(self) -> None:
        labels = synthetic_labels()
        eyes = parse.part_mask(labels, "eyes")
        self.assertGreater(int((eyes > 127).sum()), 0)
        # 眼睛只有 4×4 + 4×4，膨胀后也不会超过 20%
        self.assertLess(float((eyes > 127).mean()), 0.2)

        skin = parse.part_mask(labels, "skin")
        # skin 合并了 neck：中间那块 + 底部一条
        self.assertTrue(skin[32, 32] > 127)
        self.assertTrue(skin[56, 5] > 127)
        self.assertFalse(skin[5, 5] > 0, "hair 不该算进 skin")

    def test_largest_component_drops_speckles(self) -> None:
        labels = np.zeros((64, 64), np.uint8)
        labels[20:40, 20:40] = parse._INDEX["skin"]
        labels[2, 2] = parse._INDEX["skin"]  # 单个噪点
        mask = parse.part_mask(labels, "skin", feather=False)
        self.assertEqual(mask[2, 2], 0, "最大连通域之外的点要去掉")
        self.assertGreater(int((mask > 127).sum()), 300)

    def test_unknown_part_is_rejected(self) -> None:
        labels = synthetic_labels()
        with self.assertRaises(KeyError):
            parse.part_mask(labels, "nope")

    def test_face_includes_five_parts_but_not_neck(self) -> None:
        labels = synthetic_labels()
        face = parse.part_mask(labels, "face", feather=False)
        skin = parse.part_mask(labels, "skin", feather=False)
        # face 把眼睛也算进去，skin 不算
        self.assertTrue(face[26, 28] > 127, "face 应该包含眼睛")
        self.assertFalse(skin[26, 28] > 0, "skin 不该把眼睛算成皮肤")
        # face 不含脖子，skin 含（美白要覆盖脖子）
        self.assertFalse(face[56, 5] > 0)
        self.assertTrue(skin[56, 5] > 127)


@unittest.skipIf(SKIP, "跳过真模型测试")
class RealModelTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.handle = parse.load()

    def test_predict_on_sample(self) -> None:
        image = imageio.imread(str(ROOT / "samples" / "face_test.jpg"))
        labels = parse.predict(self.handle, image)
        self.assertEqual(labels.shape, image.shape[:2])
        self.assertLess(int(labels.max()), len(parse.LABELS))
        # 一张人像：至少要出现皮肤和头发
        names = {parse.LABELS[int(v)] for v in np.unique(labels)}
        self.assertIn("skin", names)
        self.assertTrue({"hair", "hat"} & names)

    def test_parts_land_in_sane_places(self) -> None:
        image = imageio.imread(str(ROOT / "samples" / "smile_cc0.jpg"))
        with tempfile.TemporaryDirectory() as tmp:
            out = parse.parse_parts(self.handle, str(ROOT / "samples" / "smile_cc0.jpg"), tmp)
            self.assertIn("skin", out["parts"])
            self.assertGreater(out["parts"]["skin"]["coverage"], 0.05)
            # mask 文件真的写出来了
            for part in ("skin", "face", "hair"):
                self.assertTrue(Path(out["parts"][part]["path"]).exists())
            self.assertGreater(out["timings"]["sec"], 0)

            labels = parse.predict(self.handle, image)
            ys_skin, _ = np.nonzero(labels == parse._INDEX["skin"])
            ys_hair, _ = np.nonzero(labels == parse._INDEX["hair"])
            if len(ys_hair) and len(ys_skin):
                self.assertLess(
                    float(ys_hair.mean()),
                    float(ys_skin.mean()),
                    "头发应该整体在皮肤上方（落点检查）",
                )

    def test_custom_parts_only(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out = parse.parse_parts(
                self.handle,
                str(ROOT / "samples" / "face_test.jpg"),
                tmp,
                ["eyes"],
            )
            self.assertEqual(set(out["parts"]), {"eyes"})


if __name__ == "__main__":
    unittest.main()
