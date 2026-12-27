"""Orientation-free input features and their cache (no data needed)."""
import tempfile
import unittest

import numpy as np
import torch
from scipy.spatial.transform import Rotation

from gold.features.invariant import IN_CHANNELS, NUM_FEATURES, invariant_features, model_input


def synthetic_scan(count: int = 3000, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return (rng.normal(size=(count, 3)) * [8.0, 8.0, 2.0]).astype(np.float32)


class InvariantFeatureTest(unittest.TestCase):
    def test_shape_and_rotation_invariance(self):
        xyz = synthetic_scan()
        R = Rotation.random(random_state=1).as_matrix().astype(np.float32)
        upright = invariant_features(xyz, device="cpu")
        rotated = invariant_features(xyz @ R.T, device="cpu")
        self.assertEqual((upright.dtype, tuple(upright.shape)), (torch.float32, (len(xyz), NUM_FEATURES)))
        self.assertTrue(bool(torch.isfinite(upright).all()))
        # Rounding of the rotated coordinates can swap a 16th and 17th neighbor at equal distance; nothing else
        # changes.
        close = ((upright - rotated).abs().max(1).values < 1e-3).float().mean()
        self.assertGreater(float(close), 0.99)

    def test_independent_of_the_number_of_threads(self):
        xyz = synthetic_scan(2000, 4)
        self.assertTrue(torch.equal(invariant_features(xyz, workers=1, device="cpu"),
                                    invariant_features(xyz, workers=4, device="cpu")))

    def test_model_input(self):
        features = np.random.default_rng(0).normal(size=(10, NUM_FEATURES)).astype(np.float16)
        inputs = model_input(features)
        self.assertEqual((inputs.dtype, inputs.shape), (np.float32, (10, IN_CHANNELS)))
        np.testing.assert_array_equal(inputs[:, :NUM_FEATURES], features.astype(np.float32))
        np.testing.assert_array_equal(inputs[:, NUM_FEATURES], np.ones(10, np.float32))


class FakeSequence:
    dataset, name = "synthetic", "a"

    def __len__(self) -> int:
        return 3

    def scan(self, index: int) -> np.ndarray:
        return synthetic_scan(1500, index)


@unittest.skipUnless(torch.cuda.is_available(), "needs a GPU")
class CacheTest(unittest.TestCase):
    def test_missing_files_only_and_atomic(self):
        from gold.features.cache import cache_directory, compute_cached_features, ensure_input_features, \
            load_input_features
        sequence = FakeSequence()
        with tempfile.TemporaryDirectory() as root:
            self.assertEqual(ensure_input_features(sequence, root, workers=2, verbose=False), 3)
            self.assertEqual(ensure_input_features(sequence, root, workers=2, verbose=False), 0)
            self.assertEqual(sorted(p.name for p in cache_directory(sequence, root).iterdir()),
                             [f"frame_{i:06d}.npy" for i in range(3)])
            cached = load_input_features(sequence, 1, root)
            self.assertEqual((cached.dtype, cached.shape), (np.float16, (1500, NUM_FEATURES)))
            np.testing.assert_array_equal(cached, compute_cached_features(sequence.scan(1), workers=2))


if __name__ == "__main__":
    unittest.main()
