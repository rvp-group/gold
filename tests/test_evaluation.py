"""Precision-recall sweep, maximum F1 and recall at N on hand-computed cases, and the paper's tables computed from the
reference files of the repository (no data, no GPU needed)."""
import csv
import shutil
import tempfile
import unittest
from pathlib import Path

import numpy as np

from gold.evaluation.metrics import area_under_curve, maximum_f1, precision_recall, recall_at, \
    recall_at_full_precision
from gold.evaluation.protocol import GroundTruth
from gold.evaluation.tables import MISSING, Results, all_cells
from gold.paths import REPOSITORY

REFERENCE = REPOSITORY / "reference" / "paper"


class PrecisionRecallTest(unittest.TestCase):
    def test_sweep_and_maximum_f1(self):
        # Five queries by increasing top-1 distance: the first is a wrong match of a query with a revisit, accepted
        # alone at the second threshold (precision and recall both zero); the third query has no revisit.
        distance = np.array([0.1, 0.2, 0.3, 0.4, 0.5])
        correct = np.array([False, True, False, True, True])
        has_revisit = np.array([True, True, False, True, True])
        precision, recall = precision_recall(distance, correct, has_revisit, np.r_[-np.inf, distance])
        np.testing.assert_allclose(precision, [1, 0, 1 / 2, 1 / 3, 1 / 2, 3 / 5])
        np.testing.assert_allclose(recall, [0, 0, 1 / 3, 1 / 3, 2 / 3, 1])
        self.assertAlmostEqual(maximum_f1(precision, recall), 75.0, places=6)
        self.assertEqual(maximum_f1(np.zeros(1), np.zeros(1)), 0.0)
        self.assertEqual(recall_at_full_precision(precision, recall), 0.0)
        self.assertAlmostEqual(area_under_curve(precision, recall), (1 / 12 + 5 / 36 + 11 / 60) * 100, places=6)

    def test_wrong_match_is_a_false_positive_only(self):
        # Three queries with a revisit; the second is a wrong match, so recall is 1 once the third is accepted.
        distance = np.array([0.1, 0.2, 0.3])
        precision, recall = precision_recall(distance, np.array([True, False, True]), np.ones(3, dtype=bool),
                                             np.r_[-np.inf, distance])
        np.testing.assert_allclose(precision, [1, 1, 1 / 2, 2 / 3])
        np.testing.assert_allclose(recall, [0, 1 / 3, 1 / 2, 1])
        self.assertAlmostEqual(recall_at_full_precision(precision, recall), 100 / 3, places=6)
        self.assertAlmostEqual(maximum_f1(precision, recall), 80.0, places=6)


class RecallAtTest(unittest.TestCase):
    def test_recall_at_1_5_25(self):
        positives = [np.zeros(0, dtype=np.int64) for _ in range(40)]
        for query, found in ((10, [1, 2]), (20, [5]), (25, [0]), (30, [7, 8]), (35, [9]), (36, [4])):
            positives[query] = np.array(found, dtype=np.int64)
        truth = GroundTruth(positives=tuple(positives), neither=np.zeros(40, dtype=bool),
                            arc_length=np.arange(40, dtype=np.float64), recent_distance=0.0, frame_gap=2,
                            first_query=0)
        # A revisit at rank 1, 3 and 10, none in the list of query 35, no list for query 36. Query 25, whose only
        # revisit is scan 0, is not counted.
        lists = {10: np.array([2, 6]), 20: np.array([3, 4, 5, 6]), 25: np.array([0]),
                 30: np.array([11, 12, 13, 14, 15, 16, 17, 18, 19, 7]), 35: np.array([3, 4])}
        self.assertEqual(recall_at(lists, truth), {1: 1 / 5, 5: 2 / 5, 25: 3 / 5})


class TablesTest(unittest.TestCase):
    def test_reference_files_give_the_paper_cells(self):
        # The tables computed from reference/paper (sequence_metrics.csv as metrics.csv, inter_session.csv,
        # real_tilts.csv, pose.csv) print every number of cells.csv, in its order, except those that need
        # results/datasets.csv (Table I, the rows "revisits") or results/cost.json (Table VI): these are missing.
        with tempfile.TemporaryDirectory() as directory:
            shutil.copy(REFERENCE / "sequence_metrics.csv", Path(directory) / "metrics.csv")
            for name in ("inter_session.csv", "real_tilts.csv", "pose.csv"):
                shutil.copy(REFERENCE / name, Path(directory) / name)
            cells = all_cells(Results(Path(directory)))
        with open(REFERENCE / "cells.csv", newline="") as handle:
            reference = {(r["table"], r["row"], r["column"]): r for r in csv.DictReader(handle)}
        self.assertEqual([(cell.table, cell.row, cell.column) for cell in cells], list(reference))
        self.assertEqual(len(cells), 561)
        for cell in cells:
            paper = reference[(cell.table, cell.row, cell.column)]
            if cell.table in ("I", "VI") or cell.row == "revisits":
                self.assertEqual(cell.printed, MISSING, cell)
            else:
                self.assertEqual(cell.printed, paper["printed"], cell)
                self.assertEqual(f"{cell.value:.10g}", paper["value"], cell)

    def test_a_metric_not_in_the_results_is_missing(self):
        # A metrics.csv without the maximum F1 and R@5 columns: their cells are missing, the others are computed.
        with open(REFERENCE / "sequence_metrics.csv", newline="") as handle:
            rows = list(csv.DictReader(handle))
        with tempfile.TemporaryDirectory() as directory:
            with open(Path(directory) / "metrics.csv", "w", newline="") as handle:
                writer = csv.DictWriter(handle, [name for name in rows[0] if name not in ("f1", "r5")],
                                        extrasaction="ignore")
                writer.writeheader()
                writer.writerows(rows)
            cells = [cell for cell in all_cells(Results(Path(directory))) if cell.table in ("III", "VIII", "XII")]
        self.assertEqual([cell.printed == MISSING for cell in cells],
                         [cell.column.endswith((":f1", ":r5")) for cell in cells])


if __name__ == "__main__":
    unittest.main()
