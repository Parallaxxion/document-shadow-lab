"""Boundary cases that affect real photo uploads and non-project-directory use."""
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
import numpy as np
from PIL import Image
from src.image_io import as_rgb

ROOT = Path(__file__).resolve().parents[1]


class PhotoInputs(unittest.TestCase):
    def test_gray_and_single_channel_have_equal_rgb_channels(self):
        values = np.arange(120, dtype=np.uint8).reshape(10, 12)
        for x in [values, values[:, :, None], Image.fromarray(values)]:
            y = as_rgb(x)
            self.assertEqual(y.shape, (10, 12, 3))
            for channel in range(3):
                np.testing.assert_array_equal(y[:, :, channel], values)

    def test_alpha_composites_on_paper_white(self):
        x = np.zeros((8, 10, 4), dtype=np.uint8)
        x[0, 0] = [0, 0, 0, 255]
        y = as_rgb(x)
        np.testing.assert_array_equal(y[0, 0], [0, 0, 0])
        np.testing.assert_array_equal(y[1, 1], [255, 255, 255])

    def test_exif_orientation_changes_dimensions(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / 'rotated.jpg'
            im = Image.new('RGB', (40, 20), 'white')
            exif = Image.Exif(); exif[274] = 6
            im.save(p, exif=exif)
            self.assertEqual(as_rgb(p).shape, (40, 20, 3))

    def test_large_input_is_downsized_without_mutation(self):
        x = np.full((90, 3600, 3), 180, dtype=np.uint8)
        y = as_rgb(x, max_side=1500)
        self.assertEqual(y.shape, (38, 1500, 3))
        self.assertTrue((x == 180).all())

    def test_invalid_inputs_are_explained(self):
        for x in [None, np.zeros((0, 8, 3), np.uint8), np.zeros((8, 8, 2), np.uint8), np.zeros((8, 8, 3), float), np.zeros((2, 8, 3), np.uint8)]:
            with self.subTest(shape=getattr(x, 'shape', None)), self.assertRaises(ValueError):
                as_rgb(x)

    def test_cli_from_another_directory_and_original_protection(self):
        with tempfile.TemporaryDirectory() as d:
            src = Path(d) / '灰度原图.png'
            dest = Path(d) / '子目录' / '输出.png'
            Image.new('L', (48, 36), 150).save(src)
            result = subprocess.run([sys.executable, str(ROOT / 'main.py'), str(src), str(dest)], cwd=d, capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn('refined', result.stdout)
            with Image.open(dest) as im:
                self.assertEqual(im.mode, 'RGB'); self.assertEqual(im.size, (48, 36))
            rejected = subprocess.run([sys.executable, str(ROOT / 'main.py'), str(src), str(src), '--overwrite'], cwd=d, capture_output=True, text=True)
            self.assertNotEqual(rejected.returncode, 0)
            with Image.open(src) as im:
                self.assertEqual(im.mode, 'L')


    def test_cli_all_advertised_methods_process_rgba(self):
        with tempfile.TemporaryDirectory() as d:
            src = Path(d) / 'transparent.png'
            x = np.full((30, 44, 4), 255, dtype=np.uint8)
            x[4:26, 12:14, :3] = 50
            x[0:3, :, 3] = 0
            Image.fromarray(x).save(src)
            for method in ['refined', 'proposed', 'closing', 'gamma', 'clahe']:
                with self.subTest(method=method):
                    dst = Path(d) / f'{method}.png'
                    run = subprocess.run([sys.executable, str(ROOT / 'main.py'), str(src), str(dst), '--method', method], cwd=d, capture_output=True, text=True)
                    self.assertEqual(run.returncode, 0, run.stderr)
                    with Image.open(dst) as result:
                        self.assertEqual(result.mode, 'RGB')
                        self.assertEqual(result.size, (44, 30))


if __name__ == '__main__':
    unittest.main()
