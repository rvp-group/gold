"""Upright recognition under the real tilts of the recorded trajectories (Table IV).

The queries with a revisit of each sequence are split into thirds by their tilt: the angle between the vertical axes
of the sensor at the query and at its nearest revisit, from the ground-truth poses (the yaw between the two is free
for every method). The thirds are formed per sequence and pooled over the sequences of a dataset. A revisit is in the
opposite direction when the headings of the two sensors, the yaw of their x axes in the world, are more than 120
degrees apart. R@1 is the one of the within-session protocol (``gold.evaluation.metrics``).
"""
from dataclasses import dataclass

import numpy as np

from gold.evaluation.metrics import counted_revisit, top_candidates
from gold.evaluation.protocol import GroundTruth
from gold.evaluation.runs import Predictions

DATASETS = ("newer_college", "oxford_forests", "helipr")
THIRDS = ("low", "mid", "high")
OPPOSITE_DEGREES = 120.0


@dataclass(frozen=True)
class TiltQueries:
    """The queries with a revisit of one sequence."""

    query: np.ndarray       # int64 (n,)
    tilt: np.ndarray        # float64 (n,), degrees between the vertical axes of the query and its nearest revisit
    opposite: np.ndarray    # bool (n,), the nearest revisit is in the opposite direction
    third: np.ndarray       # int64 (n,), 0 low, 1 mid, 2 high: the tilt third of the query within its sequence
    hit: np.ndarray         # bool (n,), the top-1 is a revisit


def _heading(rotations: np.ndarray) -> np.ndarray:
    return np.arctan2(rotations[..., 1, 0], rotations[..., 0, 0])


def sequence_tilts(predictions: Predictions, truth: GroundTruth, poses: np.ndarray) -> TiltQueries:
    """Tilt, direction, third and top-1 outcome of every query with a revisit (the queries of R@1).

    poses: float64 (n, 4, 4), world <- sensor, with the orientation of the sensor.
    """
    top, _ = top_candidates(predictions, truth)
    positions, vertical = poses[:, :3, 3], poses[:, :3, 2]
    queries, tilts, opposite, hits = [], [], [], []
    for query in truth.query_range():
        if not counted_revisit(truth, query):
            continue
        found = truth.positives[query]
        nearest = found[np.argmin(np.linalg.norm(positions[found] - positions[query], axis=1))]
        tilts.append(float(np.degrees(np.arccos(np.clip(vertical[nearest] @ vertical[query], -1, 1)))))
        turn = _heading(poses[query, :3, :3]) - _heading(poses[nearest, :3, :3])
        opposite.append(bool(np.degrees(np.abs(np.angle(np.exp(1j * turn)))) > OPPOSITE_DEGREES))
        hits.append(top.get(query, -1) in set(found.tolist()))
        queries.append(query)
    tilt = np.asarray(tilts, dtype=np.float64)
    third = np.digitize(tilt, np.percentile(tilt, [100 / 3, 200 / 3])) if len(tilt) else np.zeros(0, dtype=np.int64)
    return TiltQueries(query=np.asarray(queries, dtype=np.int64), tilt=tilt, opposite=np.asarray(opposite, dtype=bool),
                       third=third.astype(np.int64), hit=np.asarray(hits, dtype=bool))


def pooled_thirds(sequences: list[TiltQueries]) -> list[dict]:
    """Per tilt third, pooled over the sequences of a dataset: queries, median and largest tilt (degrees), share of
    opposite-direction revisits, R@1."""
    tilt = np.concatenate([s.tilt for s in sequences])
    opposite = np.concatenate([s.opposite for s in sequences])
    third = np.concatenate([s.third for s in sequences])
    hit = np.concatenate([s.hit for s in sequences])
    rows = []
    for index, name in enumerate(THIRDS):
        mask = third == index
        rows.append(dict(third=name, queries=int(mask.sum()), tilt_median=float(np.median(tilt[mask])),
                         tilt_max=float(tilt[mask].max()), opposite=float(opposite[mask].mean()),
                         r1=float(hit[mask].mean())))
    return rows
