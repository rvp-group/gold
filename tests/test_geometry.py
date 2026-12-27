"""Evaluation rotations, training rotations and the 5 cm voxel grid (no data needed)."""
import importlib.util
import unittest

import numpy as np

from gold.datasets.registry import TILT30, TILT90, UPRIGHT
from gold.geometry.rotations import mode_rotation, random_rotation, tilt_rotation


def rotation_axis(R: np.ndarray) -> np.ndarray:
    axis = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]], dtype=np.float64)
    return axis / np.linalg.norm(axis)


class RotationTest(unittest.TestCase):
    def assert_rotation(self, R: np.ndarray) -> None:
        self.assertEqual((R.dtype, R.shape), (np.float32, (3, 3)))
        R = R.astype(np.float64)
        np.testing.assert_allclose(R @ R.T, np.eye(3), atol=1e-6)
        self.assertAlmostEqual(float(np.linalg.det(R)), 1.0, places=5)

    def test_upright_is_the_identity(self):
        np.testing.assert_array_equal(mode_rotation(UPRIGHT, 5), np.eye(3, dtype=np.float32))

    def test_tilts_are_about_a_horizontal_axis_seeded_by_the_scan(self):
        for index in range(25):
            axes = []
            for mode, degrees in ((TILT30, 30.0), (TILT90, 90.0)):
                R = mode_rotation(mode, index)
                self.assert_rotation(R)
                self.assertAlmostEqual(float(R[2, 2]), np.cos(np.radians(degrees)), places=6)
                axes.append(rotation_axis(R))
                self.assertAlmostEqual(axes[-1][2], 0.0, places=6)
                np.testing.assert_array_equal(R, mode_rotation(mode, index))
            np.testing.assert_allclose(axes[0], axes[1], atol=1e-6)    # the same axis for every tilt of a scan
        self.assertFalse(np.array_equal(mode_rotation(TILT90, 0), mode_rotation(TILT90, 1)))

    def test_unknown_mode(self):
        with self.assertRaises(ValueError):
            mode_rotation("sideways", 0)

    def test_tilt(self):
        R = tilt_rotation(45.0, np.random.default_rng(3))
        self.assert_rotation(R)
        self.assertAlmostEqual(float(R[2, 2]), np.cos(np.radians(45.0)), places=6)

    def test_random_rotation(self):
        np.testing.assert_array_equal(random_rotation(np.random.default_rng(0), 1.0, 0.0), np.eye(3, dtype=np.float32))
        Y = random_rotation(np.random.default_rng(0), 0.0, 1.0)
        self.assert_rotation(Y)
        np.testing.assert_allclose(Y[2], [0.0, 0.0, 1.0], atol=1e-7)
        R = random_rotation(np.random.default_rng(7), 0.0, 0.0)
        self.assert_rotation(R)
        np.testing.assert_array_equal(R, random_rotation(np.random.default_rng(7), 0.0, 0.0))


@unittest.skipUnless(importlib.util.find_spec("utonia"), "needs Utonia")
class VoxelGridTest(unittest.TestCase):
    def test_one_representative_point_per_voxel(self):
        from gold.geometry.voxel_grid import VOXEL_SIZE, voxelize
        rng = np.random.default_rng(0)
        xyz = rng.uniform(-1.0, 1.0, (4000, 3)).astype(np.float32)
        features = rng.normal(size=(4000, 8)).astype(np.float32)
        sample = voxelize(xyz, features, np.arange(len(xyz)), seed=3)
        point_id, inverse = sample["point_id"].numpy(), sample["inverse"].numpy()
        grid_coord = sample["grid_coord"].numpy()
        self.assertEqual(len(np.unique(grid_coord, axis=0)), len(point_id))
        self.assertEqual(int(sample["offset"][0]), len(point_id))
        np.testing.assert_array_equal(sample["coord"].numpy(), xyz[point_id])
        np.testing.assert_array_equal(sample["feat"].numpy(), features[point_id])
        cells = np.floor(xyz / np.array(VOXEL_SIZE)).astype(int)
        np.testing.assert_array_equal(grid_coord[inverse], cells - cells.min(0))
        np.testing.assert_array_equal(inverse[point_id], np.arange(len(point_id)))
        again = voxelize(xyz, features, np.arange(len(xyz)), seed=3)
        for key, value in sample.items():
            np.testing.assert_array_equal(value.numpy(), again[key].numpy())


if __name__ == "__main__":
    unittest.main()
