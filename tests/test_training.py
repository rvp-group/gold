"""Pieces of the trainers that need no data: sensor masks, seeded epoch order, triplet sampling and loss, validation
metric, distillation loss, rotation warm-up, the shared epoch loop's weight selection."""
import unittest

import numpy as np
import torch

from gold.training.augmentation import SensorMask
from gold.training.common import EpochBatches, EpochItems, item_generator
from gold.training.distillation import distillation_loss
from gold.training.no_distillation import NoDistillationConfig, rotation_probabilities
from gold.training.triplets import AnchorGroup, TripletRecipe, batch_triplet_loss, draw_triplet, triplet_loss
from gold.training.validation import precision_recall_metrics


def synthetic_scan(count: int = 60000, seed: int = 0) -> np.ndarray:
    """Points on 64 rings of a spinning sensor, ranges 3 to 90 m."""
    rng = np.random.default_rng(seed)
    elevation = np.radians(rng.choice(np.linspace(-24.8, 2.0, 64), count))
    azimuth = rng.uniform(-np.pi, np.pi, count)
    distance = rng.uniform(3.0, 90.0, count)
    return np.stack([distance * np.cos(elevation) * np.cos(azimuth), distance * np.cos(elevation) * np.sin(azimuth),
                     distance * np.sin(elevation)], 1).astype(np.float32)


class SensorMaskTest(unittest.TestCase):
    def test_masks_are_drawn_from_the_generator(self):
        xyz, mask = synthetic_scan(), SensorMask()
        kept = []
        for seed in range(30):
            first = mask(xyz, np.random.default_rng(seed))
            np.testing.assert_array_equal(first, mask(xyz, np.random.default_rng(seed)))
            self.assertTrue(first.all() or first.sum() >= mask.min_points)
            kept.append(first.mean())
        self.assertLess(min(kept), 0.9)                    # some masks remove points ...
        self.assertTrue(any(share == 1.0 for share in kept))   # ... and some scans stay whole

    def test_small_scans_stay_whole(self):
        self.assertTrue(SensorMask()(synthetic_scan(15000), np.random.default_rng(1)).all())


class EpochOrderTest(unittest.TestCase):
    def test_batches_cover_each_item_once_and_resume_in_order(self):
        batches = EpochBatches(103, 4, seed=7)
        batches.set_epoch(2)
        full = list(batches)
        keys = [key for batch in full for key in batch]
        self.assertEqual(len(full), 25)
        self.assertEqual(len(set(keys)), 100)
        self.assertTrue(all(epoch == 2 for epoch, _ in keys))
        batches.set_epoch(2, start=10)
        self.assertEqual(list(batches), full[10:])
        self.assertEqual(list(EpochItems(batches)), [key for batch in full[10:] for key in batch])
        batches.set_epoch(3)
        self.assertNotEqual(list(batches), full)
        self.assertEqual(EpochBatches(103, 4, seed=7, steps=5).steps, 5)

    def test_item_streams_depend_on_seed_epoch_and_item(self):
        first = item_generator(0, 1, 5).random()
        global_draw = np.random.random()
        self.assertEqual(first, item_generator(0, 1, 5).random())
        self.assertEqual(global_draw, (item_generator(0, 1, 5), np.random.random())[1])
        self.assertNotEqual(first, item_generator(1, 1, 5).random())
        self.assertNotEqual(first, item_generator(0, 2, 5).random())
        self.assertNotEqual(first, item_generator(0, 1, 6).random())


class TripletTest(unittest.TestCase):
    def test_draw_counts_and_mined_negatives(self):
        group = AnchorGroup("03", 10, positives=[11, 12, 13], negatives=list(range(100, 120)))
        recipe = TripletRecipe()
        positives, negatives = draw_triplet(group, {}, recipe, np.random.default_rng(0))
        self.assertEqual(sorted(positives), [11, 12, 13])
        self.assertEqual(len(negatives), 6)
        self.assertTrue(set(negatives) <= set(group.negatives))
        mined = {("03", 10): [500, 501, 502, 503, 504]}
        _, negatives = draw_triplet(group, mined, recipe, np.random.default_rng(0))
        self.assertEqual(len(negatives), 6)
        self.assertEqual(len(set(negatives[:3]) & set(mined[("03", 10)])), 3)    # up to half are mined
        self.assertEqual(len(set(negatives)), 6)

    def test_loss_uses_the_farthest_positive_and_sums_over_negatives(self):
        anchor = torch.tensor([1.0, 0.0])
        positives = torch.tensor([[1.0, 0.0], [0.0, 1.0]])             # distances 0 and sqrt(2)
        negatives = torch.tensor([[0.0, -1.0], [-1.0, 0.0]])           # distances sqrt(2) and 2
        expected = (0.5 + np.sqrt(2) - np.sqrt(2)) + max(0.0, 0.5 + np.sqrt(2) - 2.0)
        self.assertAlmostEqual(float(triplet_loss(anchor, positives, negatives, 0.5)), expected, places=6)
        descriptors = torch.cat([anchor[None], positives, negatives, anchor[None], positives[:1], negatives[1:]])
        batch = batch_triplet_loss(descriptors, [(2, 2), (1, 1)], 0.5)
        second = max(0.0, 0.5 + 0.0 - 2.0)
        self.assertAlmostEqual(float(batch), (expected + second) / 2, places=6)


class MetricTest(unittest.TestCase):
    def test_precision_recall_auc(self):
        confidence = np.array([0.9, 0.8, 0.7, 0.6], np.float32)
        correct = np.array([True, True, False, False])
        has_revisit = np.array([True, True, True, False])
        auc, f1 = precision_recall_metrics(confidence, correct, has_revisit)
        self.assertGreater(auc, 50.0)
        self.assertLessEqual(auc, 100.0)
        self.assertAlmostEqual(f1, 0.8, places=6)      # threshold above 0.7: precision 1, recall 2/3
        auc_perfect, f1_perfect = precision_recall_metrics(confidence, np.ones(4, bool), np.ones(4, bool))
        self.assertAlmostEqual(auc_perfect, 100.0, places=6)
        self.assertAlmostEqual(f1_perfect, 1.0, places=6)


class DistillationLossTest(unittest.TestCase):
    def test_zero_for_the_target_and_scale_free_per_level(self):
        target = torch.randn(32, 1386, generator=torch.Generator().manual_seed(0))
        self.assertAlmostEqual(float(distillation_loss(target, target.half())), 0.0, places=3)
        scales = torch.cat([torch.full((d,), s) for d, s in zip((54, 108, 216, 432, 576), (0.1, 1, 10, 100, 1000))])
        self.assertAlmostEqual(float(distillation_loss(target * scales, target.half())), 0.0, places=3)
        self.assertAlmostEqual(float(distillation_loss(-target, target.half())), 2.0, places=3)


class RotationWarmupTest(unittest.TestCase):
    def test_rotations_are_phased_in(self):
        config = NoDistillationConfig()
        self.assertEqual(rotation_probabilities(config, 1), (1.0, 0.0))
        p_identity, p_yaw = rotation_probabilities(config, 2)
        self.assertAlmostEqual(p_identity, 1 - 0.8 / 3)
        self.assertAlmostEqual(p_yaw, 0.2 / 3)
        for epoch in (4, 7, 10):
            p_identity, p_yaw = rotation_probabilities(config, epoch)
            self.assertAlmostEqual(p_identity, 0.2)
            self.assertAlmostEqual(p_yaw, 0.2)


if __name__ == "__main__":
    unittest.main()
