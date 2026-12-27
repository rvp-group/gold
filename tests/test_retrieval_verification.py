"""Shortlist, cells, match kernel, registration and verifier on synthetic scans (no data, no GPU needed)."""
import math
import unittest

import torch

from gold.retrieval.cells import grid_cells, random_subset
from gold.retrieval.match_kernel import similarities, used_word_counts, word_representation
from gold.retrieval.shortlist import ShortlistConfig, candidate_list, interleave
from gold.verification.free_space import range_image
from gold.verification.registration import FAR, weighted_kabsch
from gold.verification.verifier import verify


def rotation_about_z(degrees: float) -> torch.Tensor:
    angle = math.radians(degrees)
    return torch.tensor([[math.cos(angle), -math.sin(angle), 0.0], [math.sin(angle), math.cos(angle), 0.0],
                         [0.0, 0.0, 1.0]])


class ShortlistTest(unittest.TestCase):
    def test_interleave_drops_duplicates_and_fills(self):
        self.assertEqual(interleave([[1, 2, 3], [2, 9]], [4, 5, 1], 6), [1, 2, 9, 3, 4, 5])
        self.assertEqual(interleave([[1, 2], [3, 4]], [5], 3), [1, 3, 2])

    def test_candidate_list(self):
        generator = torch.Generator().manual_seed(0)
        descriptors = torch.nn.functional.normalize(torch.randn(80, 16, generator=generator), dim=1)
        query = descriptors[7] + 0.01
        kernel = torch.zeros(80)
        kernel[[50, 51]] = torch.tensor([2.0, 1.0])
        config = ShortlistConfig(per_list=3, shortlist=3, candidates=6)
        indices, distances = candidate_list(query, descriptors, kernel, config)
        nearest = torch.cdist(query[None], descriptors)[0].argsort().tolist()
        self.assertEqual(indices[:2], [nearest[0], 50])
        self.assertEqual(len(indices), 6)
        self.assertEqual(len(set(indices)), 6)
        self.assertAlmostEqual(distances[0], float(torch.dist(query, descriptors[nearest[0]])), places=5)
        alone, _ = candidate_list(query, descriptors, None, config)
        self.assertEqual(alone, nearest[:6])


class CellsTest(unittest.TestCase):
    def test_grid_cells(self):
        xyz = torch.tensor([[0.1, 0.1, 0.1], [0.2, 0.3, 0.1], [1.5, 0.1, 0.1], [0.4, 0.2, 0.3]])
        first, inverse = grid_cells(xyz, 1.0)
        self.assertEqual(sorted(first.tolist()), [0, 2])
        self.assertEqual(inverse[0], inverse[1])
        self.assertEqual(inverse[0], inverse[3])
        self.assertNotEqual(inverse[0], inverse[2])

    def test_random_subset_is_seeded(self):
        self.assertEqual(random_subset(100, 10, 5, "cpu").tolist(), random_subset(100, 10, 5, "cpu").tolist())
        self.assertNotEqual(random_subset(100, 10, 5, "cpu").tolist(), random_subset(100, 10, 6, "cpu").tolist())
        self.assertEqual(sorted(random_subset(7, 10, 0, "cpu").tolist()), list(range(7)))


class MatchKernelTest(unittest.TestCase):
    def test_a_scan_is_most_similar_to_itself(self):
        generator = torch.Generator().manual_seed(1)
        words = torch.nn.functional.normalize(torch.randn(32, 24, generator=generator), dim=1)
        scans = [torch.nn.functional.normalize(torch.randn(200, 24, generator=generator), dim=1) for _ in range(4)]
        representations = torch.stack([word_representation(scan, words) for scan in scans], dim=1)
        self.assertEqual(representations.dtype, torch.float16)
        counts = used_word_counts(representations)
        if not torch.cuda.is_available():
            representations = representations.float()
        sims = similarities(representations, representations, counts)
        self.assertEqual(sims.argmax(1).tolist(), [0, 1, 2, 3])


class RegistrationTest(unittest.TestCase):
    def test_weighted_kabsch_recovers_a_pose(self):
        generator = torch.Generator().manual_seed(2)
        source = torch.randn(1, 50, 3, generator=generator) * 5
        R = rotation_about_z(30.0) @ torch.tensor([[1.0, 0, 0], [0, 0, -1.0], [0, 1.0, 0]])
        t = torch.tensor([1.0, -2.0, 0.5])
        target = source @ R.T + t
        R_found, t_found = weighted_kabsch(source, target, torch.ones(1, 50))
        torch.testing.assert_close(R_found[0], R, atol=1e-4, rtol=0)
        torch.testing.assert_close(t_found[0], t, atol=1e-4, rtol=0)


class VerifierTest(unittest.TestCase):
    def test_a_rotated_copy_registers(self):
        generator = torch.Generator().manual_seed(3)
        cloud = torch.cat([torch.rand(3000, 3, generator=generator) * torch.tensor([40.0, 40.0, 1.0])
                           - torch.tensor([20.0, 20.0, 2.0]),
                           torch.rand(1500, 3, generator=generator) * torch.tensor([1.0, 30.0, 6.0])
                           + torch.tensor([8.0, -15.0, -2.0])])
        R = rotation_about_z(40.0)
        t = torch.tensor([0.5, -0.3, 0.0])
        moved = (cloud - t) @ R                       # the same place seen from another pose: R moved + t = cloud
        keypoints = cloud[::10]
        descriptors = torch.nn.functional.normalize(torch.randn(len(keypoints), 16, generator=generator), dim=1)

        class Scan:
            pass

        query = Scan()
        query.keypoints, query.local_descriptors = moved[::10], descriptors.half()
        query.cloud, query.range_image = moved[:2000], range_image(moved).half()

        class Database:
            pass

        database = Database()
        width, points = len(keypoints), 2000
        database.keypoints = keypoints[None]
        database.local_descriptors = descriptors.half()[None]
        database.keypoint_counts = torch.tensor([width])
        database.clouds = torch.full((1, points, 3), FAR)
        database.clouds[0] = cloud[:points]
        database.cloud_counts = torch.tensor([points])
        database.range_images = range_image(cloud).half()[None]
        scores = verify(query, database, torch.tensor([0]))
        self.assertGreaterEqual(int(scores.num_matches[0]), width)
        self.assertGreater(float(scores.overlap[0]), 0.9)
        self.assertGreater(float(scores.visibility[0]), 0.9)
        torch.testing.assert_close(scores.rotation[0], R, atol=1e-3, rtol=0)
        torch.testing.assert_close(scores.offset[0], t, atol=1e-2, rtol=0)


if __name__ == "__main__":
    unittest.main()
