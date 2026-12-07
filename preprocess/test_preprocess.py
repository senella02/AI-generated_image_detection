"""Run from the repository root: python -m unittest preprocess.test_preprocess."""
import random
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
from PIL import Image

from preprocess import RandomJpegBlur, blur, fft_image, fft_radial, jpeg, residual_image, residual_stats


class PreprocessingTest(unittest.TestCase):
    def setUp(self):
        self.images = np.random.default_rng(42).integers(256, size=(4, 32, 32, 3), dtype=np.uint8)

    def test_features_and_fixed_scales(self):
        white = np.full_like(self.images[0], 255)
        spectrum = fft_image(white)
        np.testing.assert_array_equal(spectrum[16, 16], [255]*3)
        self.assertEqual(np.count_nonzero(spectrum), 3)
        np.testing.assert_array_equal(residual_image(white), np.full_like(white, 128))
        np.testing.assert_array_equal(residual_stats(white), np.zeros(9))
        for fn, width in [(fft_radial, 23), (residual_stats, 9)]:
            result = np.stack([fn(img) for img in self.images])
            self.assertEqual(result.shape, (4, width))
            self.assertTrue(np.isfinite(result).all())

    def test_augmentation_accepts_pil_and_array(self):
        transform = RandomJpegBlur()
        for seed in range(16):
            random.seed(seed)
            array = transform(self.images[0])
            random.seed(seed)
            pil = transform(Image.fromarray(self.images[0]))
            self.assertIsInstance(pil, Image.Image)
            np.testing.assert_array_equal(array, np.asarray(pil))

    def test_cli_roundtrip(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            src = root / "split.npz"
            labels = np.array([1, 0, 1, 0])
            parts = dict(X_train=self.images, X_val=self.images[1:3], X_test=self.images[::-1],
                         y_train=labels, y_val=labels[1:3], y_test=labels[::-1],
                         subset20k_idx=np.array([2, 0]))
            np.savez(src, **parts)
            def run(method, out):
                subprocess.run([sys.executable, "preprocess/run.py", "--method", method,
                                "--in", str(src), "--out", str(out)], check=True)
            for method, fn in [("fft", fft_image), ("residual", residual_image)]:
                output = root / f"{method}.npz"
                run(method, output)
                with np.load(output) as result:
                    self.assertEqual(set(result.files), set(parts))
                    for key, value in parts.items():
                        expected = np.stack([fn(x) for x in value]) if key.startswith("X") else value
                        self.assertEqual(result[key].dtype, expected.dtype)
                        np.testing.assert_array_equal(result[key], expected)
            run("all-test", root)
            variants = [(f"jpeg_q{q}", jpeg, q) for q in (90, 70, 50)]
            variants += [(f"blur_s{s}", blur, s) for s in (0.5, 1.0, 1.5)]
            for tag, fn, level in variants:
                with np.load(root / f"test_{tag}.npz") as result:
                    np.testing.assert_array_equal(result["y_test"], labels[::-1])
                    np.testing.assert_array_equal(result["X_test"], [fn(x, level) for x in self.images[::-1]])
