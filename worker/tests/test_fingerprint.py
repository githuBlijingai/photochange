"""感知哈希的性质测试：同样的图要稳，结构的图要分开。"""

from __future__ import annotations

import os
import tempfile
import unittest

import cv2
import numpy as np

from whiten_worker import fingerprint as fp


def structured(seed: int = 0, brightness: int = 0, freq=(17.0, 23.0, 31.0)) -> np.ndarray:
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:256, 0:256]
    f1, f2, f3 = freq
    img = 60 * np.sin(xx / f1) + 40 * np.cos(yy / f2) + 30 * np.sin((xx + yy) / f3)
    img += rng.normal(0, 5, (256, 256))
    img = np.clip(img + 128 + brightness, 0, 255).astype(np.uint8)
    return img


def blocks(seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    img = np.zeros((256, 256), np.uint8)
    for _ in range(40):
        y, x = rng.integers(0, 224, 2)
        h, w = rng.integers(16, 48, 2)
        img[y : y + h, x : x + w] = rng.integers(0, 255)
    return img


class FingerprintTest(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = self.tmp.name

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def save(self, img: np.ndarray, name: str) -> str:
        path = os.path.join(self.dir, name)
        cv2.imwrite(path, img)
        return path

    def test_identical_is_zero(self) -> None:
        a = self.save(structured(), "a.png")
        self.assertEqual(fp.hamming(fp.phash(a), fp.phash(a)), 0)

    def test_brightness_is_stable(self) -> None:
        a = self.save(structured(), "a.png")
        b = self.save(structured(brightness=25), "b.png")
        distance = fp.hamming(fp.phash(a), fp.phash(b))
        self.assertLessEqual(distance, 8, f"亮度变化不该改变指纹：{distance}")

    def test_structure_differs(self) -> None:
        a = self.save(structured(), "a.png")
        c = self.save(blocks(), "c.png")
        distance = fp.hamming(fp.phash(a), fp.phash(c))
        self.assertGreaterEqual(distance, 10, f"结构不同应当分开：{distance}")

    def test_fingerprint_payload(self) -> None:
        a = self.save(structured(), "a.png")
        got = fp.fingerprint_of(a)
        self.assertEqual(got["width"], 256)
        self.assertEqual(got["height"], 256)
        self.assertEqual(got["aspect"], 1.0)
        self.assertEqual(len(got["phash"]), 16)

    def test_bad_input_does_not_crash_hamming(self) -> None:
        self.assertEqual(fp.hamming("zz", "00"), 64)

    def test_missing_file(self) -> None:
        with self.assertRaises(Exception):
            fp.phash(os.path.join(self.dir, "nope.png"))


if __name__ == "__main__":
    unittest.main()
