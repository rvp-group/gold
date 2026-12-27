"""Helpers of the figures: scan selection, perturbations, the CSV, colors, range images, drawing (no data needed)."""
import tempfile
import unittest
from pathlib import Path

import numpy as np

from gold.figures import invariance, teaser
from gold.geometry.rotations import tilt_rotation


def synthetic_rows(scans: int) -> list[dict]:
    rng = np.random.default_rng(0)
    return [{"dataset": "newer_college", "sequence": "stairs", "frame": frame, "points": 1000,
             "perturbation": perturbation, "degrees": degrees,
             **{measure: float(rng.uniform(0.2, 1.0)) for measure in invariance.MEASURES}}
            for frame in range(scans) for perturbation, degrees in invariance.PERTURBATIONS]


class InvarianceTest(unittest.TestCase):
    def test_scan_frames(self):
        self.assertEqual(invariance.scan_frames(397), [66, 132, 198, 264, 330])
        for length in (7, 100, 8047):
            frames = invariance.scan_frames(length)
            self.assertEqual(len(frames), invariance.FRAMES_PER_SEQUENCE)
            self.assertTrue(0 < frames[0] and frames[-1] < length - 1)

    def test_perturbed_copies(self):
        xyz = np.random.default_rng(1).normal(size=(500, 3)).astype(np.float32)
        copies = list(invariance.perturbed_copies(xyz, 42))
        self.assertEqual([(p, d) for p, d, _ in copies], list(invariance.PERTURBATIONS))
        self.assertTrue(all(copy.dtype == np.float32 for _, _, copy in copies))
        np.testing.assert_array_equal(copies[0][2], xyz + np.float32(0.025))
        for _, degrees, copy in copies[1:]:
            np.testing.assert_array_equal(copy, xyz @ tilt_rotation(degrees, np.random.default_rng(42)).T)
            np.testing.assert_allclose(np.linalg.norm(copy, axis=1), np.linalg.norm(xyz, axis=1), rtol=1e-5)

    def test_csv_resume_and_curves(self):
        scans = len(invariance.SEQUENCES) * invariance.FRAMES_PER_SEQUENCE
        rows = synthetic_rows(scans)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "rows.csv"
            invariance.write_rows(path, rows[:-1])              # the last scan misses a perturbation
            read = invariance.read_rows(path)
            self.assertEqual(len(read), len(rows) - 1)
            self.assertEqual(len(invariance.complete_scans(read)), len(rows) - len(invariance.PERTURBATIONS))
            with self.assertRaises(ValueError):
                invariance.curves(read)
            invariance.write_rows(path, rows)
            table = invariance.curves(invariance.read_rows(path))
            values = [round(row["teacher"], 4) for row in rows if row["degrees"] == 90]
            self.assertAlmostEqual(table[("tilt", 90)]["teacher"][0], float(np.mean(values)), places=12)
            invariance.draw(invariance.read_rows(path), Path(directory) / "figure.pdf")
            self.assertGreater((Path(directory) / "figure.pdf").stat().st_size, 1000)


class TeaserTest(unittest.TestCase):
    def test_uniform_subsample(self):
        xyz = np.array([[0.1, 0.1, 0.1], [0.2, 0.2, 0.2], [0.6, 0.1, 0.1], [-0.1, 0.0, 0.0]], np.float32)
        self.assertEqual(sorted(teaser.uniform_subsample(xyz).tolist()), [0, 2, 3])

    def test_pca_colors(self):
        rng = np.random.default_rng(2)
        upright = rng.normal(size=(2000, 16)).astype(np.float32)
        colors_up, colors_tilted = teaser.pca_colors(upright, upright.copy(), np.arange(0, 2000, 3))
        self.assertEqual((colors_up.dtype, colors_up.shape), (np.uint8, (2000, 3)))
        np.testing.assert_array_equal(colors_up, colors_tilted)    # basis and range are those of the upright scan
        self.assertTrue((colors_up == 0).any() and (colors_up == 255).any())

    def test_range_image(self):
        xyz = np.array([[10, 0, 0], [5, 0, 0], [10, 0, 1], [10, 0, -1], [0.1, 0, 0]], np.float32)
        rgb = np.array([[255, 0, 0], [0, 255, 0], [0, 0, 255], [9, 9, 9], [1, 1, 1]], np.uint8)
        image = teaser.range_image(xyz, rgb)
        self.assertEqual(image.shape, (teaser.IMAGE_HEIGHT, teaser.IMAGE_WIDTH, 3))
        column = teaser.IMAGE_WIDTH // 2
        middle = image[:, column]
        self.assertTrue((middle == [0, 255, 0]).all(1).any())     # the nearer of two points in a pixel wins
        self.assertFalse((middle == [255, 0, 0]).all(1).any())
        self.assertFalse((image == 1).all(2).any())                # points within 0.5 m are left out

    def test_draw(self):
        rng = np.random.default_rng(3)
        xyz = rng.normal(scale=10, size=(5000, 3)).astype(np.float16)
        data = {"xyz": xyz, **{teaser.strip_key(model, orientation): rng.integers(0, 256, (5000, 3), dtype=np.uint8)
                               for model, orientation, _ in teaser.STRIPS}}
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "data.npz"
            teaser.save(data, path)
            loaded = teaser.load(path)
            self.assertTrue(all(np.array_equal(loaded[key], value) for key, value in data.items()))
            teaser.draw(loaded, Path(directory) / "figure.pdf")
            self.assertGreater((Path(directory) / "figure.pdf").stat().st_size, 1000)


if __name__ == "__main__":
    unittest.main()
