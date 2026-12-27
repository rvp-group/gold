"""Queries, exclusions, retrieval over the whole map, ranking and summaries of the cost measurement (Table VI) on
synthetic data (no data, no GPU needed)."""
import unittest

import numpy as np
import torch

from gold.evaluation.ranking import rank
from gold.evaluation.runs import Verification
from gold.pipeline.cost import CostProtocol, excluded_scans, profiled_queries, ranked_shortlist, \
    retrieve_excluding, timing_summary
from gold.pipeline.localize import QueryResult, retrieve
from gold.pipeline.representation import Map, ScanRepresentation
from gold.verification.free_space import AZIMUTH_BINS, ELEVATION_BINS


class QueriesTest(unittest.TestCase):
    def test_profiled_queries(self):
        queries = profiled_queries(4541)
        self.assertEqual(len(queries), 220)
        self.assertEqual(queries[:4] + queries[-2:], [0, 21, 41, 62, 4519, 4540])
        self.assertEqual(profiled_queries(8428)[:3], [0, 38, 77])
        self.assertEqual(profiled_queries(100, CostProtocol()), list(range(100)))

    def test_excluded_scans(self):
        self.assertEqual(excluded_scans(500, 4541, 100), range(400, 601))
        self.assertEqual(excluded_scans(50, 4541, 100), range(0, 151))
        self.assertEqual(excluded_scans(4500, 4541, 100), range(4400, 4541))
        self.assertEqual(excluded_scans(500, 4541, 100, causal=True), range(400, 4541))


def synthetic_map(size: int, generator: torch.Generator) -> Map:
    database = Map(size, 16, 4, (8, 4), device="cpu")
    database.descriptors[:] = torch.nn.functional.normalize(torch.randn(size, 16, generator=generator), dim=1)
    # A common positive component: no two scans tie at a similarity of zero (the order of ties is arbitrary).
    words = torch.nn.functional.normalize(torch.randn(8, size, 4, generator=generator) + 1.5, dim=2)
    database.words[:] = (words * (torch.rand(8, size, 1, generator=generator) > 0.4)).half()
    database.finish()
    return database


def query_of(database: Map, index: int, generator: torch.Generator) -> ScanRepresentation:
    descriptor = torch.nn.functional.normalize(database.descriptors[index] + 0.3 * torch.randn(16, generator=generator),
                                               dim=0)
    return ScanRepresentation(index=index, descriptor=descriptor, keypoints=torch.zeros(0, 3),
                              local_descriptors=torch.zeros(0, 4, dtype=torch.float16), cloud=torch.zeros(0, 3),
                              range_image=torch.zeros(AZIMUTH_BINS * ELEVATION_BINS, dtype=torch.float16),
                              words=database.words[:, (index + 1) % len(database)].clone())


class RetrievalTest(unittest.TestCase):
    def test_causal_exclusion_is_the_evaluated_retrieval(self):
        generator = torch.Generator().manual_seed(0)
        database = synthetic_map(300, generator)
        for index in (40, 120, 299):
            query = query_of(database, index, generator)
            indices, distances = retrieve_excluding(query, database, excluded_scans(index, 300, 33, causal=True))
            expected_indices, expected_distances = retrieve(query, database, index - 33)
            self.assertEqual(indices, expected_indices)
            np.testing.assert_allclose(distances, expected_distances, rtol=0, atol=1e-6)

    def test_window_exclusion(self):
        generator = torch.Generator().manual_seed(1)
        database = synthetic_map(300, generator)
        query = query_of(database, 150, generator)
        indices, distances = retrieve_excluding(query, database, excluded_scans(150, 300, 33))
        self.assertEqual(len(indices), 50)
        self.assertEqual(len(set(indices)), 50)
        self.assertFalse(any(117 <= index <= 183 for index in indices))
        self.assertTrue(any(index > 183 for index in indices))
        self.assertTrue(np.all(np.isfinite(distances)))


class RankingTest(unittest.TestCase):
    def test_ranked_shortlist_is_the_ranking_of_the_runs(self):
        candidates = np.array([5, 7, 9, 11, 13])
        result = QueryResult(query=40, candidates=candidates,
                             global_distance=np.array([0.1, 0.4, 0.2, 0.3, 0.5], np.float32), verified=4,
                             scores=dict(spectral=np.array([1, 2, 2, 0], np.float32),
                                         overlap=np.array([1, 1, 1, 0], np.float32),
                                         visibility=np.array([1, 1, 1, -1], np.float32),
                                         num_matches=np.array([9, 9, 9, 2], np.float32),
                                         translation=np.array([1, 1, 1, -1], np.float32)))
        ranked = ranked_shortlist(result)
        self.assertEqual(ranked.tolist(), [9, 7, 5, 11])
        nan = np.full(1, np.nan)
        verification = Verification(
            query=np.full(5, 40), candidate=candidates, verified=np.arange(5) < 4,
            global_distance=result.global_distance.astype(np.float64),
            **{name: np.concatenate([result.scores[name].astype(np.float64), nan])
               for name in ("spectral", "overlap", "visibility", "num_matches", "translation")})
        self.assertEqual(rank(verification, "full", shortlist_size=4).candidate[:4].tolist(), ranked.tolist())


class SummaryTest(unittest.TestCase):
    def test_totals_per_query(self):
        raw = {stage: [1.0, 2.0, 3.0] for stage in ("load", "network", "local", "global_nn", "second_list",
                                                     "interleave", "verify", "rank")}
        raw["verify"] = [10.0, 30.0, 20.0]
        summary = timing_summary(raw)
        self.assertEqual(summary["totals"]["description"]["median"], 6.0)
        self.assertEqual(summary["totals"]["verification"]["median"], 23.0)
        self.assertEqual(summary["totals"]["query"]["median"], 41.0)
        self.assertEqual(summary["totals"]["global_only"]["median"], 6.0)
        self.assertEqual(summary["stages"]["verify"]["median"], 20.0)


if __name__ == "__main__":
    unittest.main()
