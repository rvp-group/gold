"""Ground truth of the place-recognition protocol (Sec. IV-A).

Recognition is within a session: the database of query ``i`` holds the scans ``j < i - frame_gap`` of its own
sequence. A revisit of ``i`` is a database scan within ``revisit_radius`` meters whose travelled distance to the query,
the arc length along the ground-truth trajectory, exceeds ``recent_distance``: scans closer along the trajectory are
too recent to be a loop closure. A query whose only scans within the radius are such recent ones (a stopped vehicle,
a hovering drone) is neither a revisit nor a new place and leaves the precision-recall sweep. On YUTO MMS, whose
half-azimuth sensor cannot recognize opposite-direction revisits, a revisit must also share the heading of the query.
On KITTI 00 the revisits are the overlap-based loops of OverlapTransformer instead.

Inter-session recognition queries every scan of one sequence against all scans of another; a revisit is a database
scan within the inter-session radius.

Nothing is stored: the ground truth is recomputed from the poses of ``gold.datasets.Sequence``.
"""
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.spatial.distance import cdist

from gold.datasets import Sequence, get_dataset
from gold.datasets.registry import INTER_SESSION
from gold.paths import data_root

# Revisits of YUTO MMS must have headings within this angle of the query's (degrees).
SAME_DIRECTION_DEGREES = 60.0


@dataclass(frozen=True)
class GroundTruth:
    """Ground truth of one sequence under the within-session protocol."""

    positives: tuple          # per scan, int64 array of its revisits (database scans), ascending
    neither: np.ndarray       # bool (n,): neither a revisit nor a new place, left out of the precision-recall sweep
    arc_length: np.ndarray    # float64 (n,): travelled distance along the trajectory, meters
    recent_distance: float    # candidates closer than this along the trajectory are too recent
    frame_gap: int            # the database of query i holds the scans j < i - frame_gap
    first_query: int          # scans before this one are not swept

    @property
    def num_scans(self) -> int:
        return len(self.positives)

    def query_range(self) -> range:
        """Scans that are queries: their database is not empty. The last scan of a sequence is not a query, as in the
        evaluation code of OverlapTransformer that this protocol extends."""
        return range(self.frame_gap + 1, self.num_scans - 1)

    def swept_queries(self) -> np.ndarray:
        """Queries of the precision-recall sweep: from ``first_query`` on, without those that are neither a revisit
        nor a new place."""
        queries = np.arange(max(self.query_range().start, self.first_query), self.query_range().stop)
        return queries[~self.neither[queries]]

    def has_revisit(self, query: int) -> bool:
        return len(self.positives[query]) > 0


def arc_length(positions: np.ndarray) -> np.ndarray:
    """Travelled distance from the first scan, float64 (n,)."""
    steps = np.linalg.norm(np.diff(np.asarray(positions, dtype=np.float64), axis=0), axis=1)
    return np.concatenate([[0.0], np.cumsum(steps)])


def revisits(positions: np.ndarray, frame_gap: int, radius: float, recent_distance: float,
             chunk: int = 512) -> tuple[list, np.ndarray]:
    """Revisits of every scan and the mask of the queries that are neither a revisit nor a new place.

    positions: float64 (n, 3). Returns (positives, neither): ``positives[i]`` are the scans ``j < i - frame_gap`` within
    ``radius`` meters whose arc length to ``i`` exceeds ``recent_distance``; ``neither[i]`` is true when ``i`` has no
    revisit but a scan of its database within ``radius``, necessarily a too recent one.
    """
    positions = np.asarray(positions, dtype=np.float64)
    count = len(positions)
    travelled = arc_length(positions)
    positives = [np.zeros(0, dtype=np.int64) for _ in range(count)]
    neither = np.zeros(count, dtype=bool)
    for start in range(0, count, chunk):
        stop = min(count, start + chunk)
        distance = np.linalg.norm(positions[start:stop, None] - positions[None], axis=-1)
        apart = travelled[start:stop, None] - travelled[None]
        for row, query in enumerate(range(start, stop)):
            end = query - frame_gap
            if end <= 0:
                continue
            near = distance[row, :end] < radius
            found = np.flatnonzero(near & (apart[row, :end] > recent_distance))
            positives[query] = found
            neither[query] = len(found) == 0 and bool(near.any())
    return positives, neither


def same_direction(positions: np.ndarray, positives: list, neither: np.ndarray,
                   max_degrees: float = SAME_DIRECTION_DEGREES) -> tuple[list, np.ndarray]:
    """Keep the revisits whose heading is within ``max_degrees`` of the query's; the heading is the direction of
    motion in the horizontal plane. A query that loses all its revisits becomes neither a revisit nor a new place."""
    velocity = np.gradient(np.asarray(positions, dtype=np.float64)[:, :2], axis=0)
    heading = np.arctan2(velocity[:, 1], velocity[:, 0])
    kept, neither = [], neither.copy()
    for query, found in enumerate(positives):
        if len(found):
            difference = np.degrees(np.abs(np.angle(np.exp(1j * (heading[query] - heading[found])))))
            same = found[difference < max_degrees]
            if not len(same):
                neither[query] = True
            kept.append(same)
        else:
            kept.append(found)
    return kept, neither


def load_loop_ground_truth(path: Path) -> list:
    """Overlap-based loop ground truth of OverlapTransformer: per scan, the scans it closes a loop with."""
    loops = np.load(path, allow_pickle=True)["arr_0"]
    return [np.asarray(found).astype(np.int64) for found in loops]


def ground_truth(dataset: str, sequence: str, root: Path | None = None) -> GroundTruth:
    """Ground truth of one sequence of the paper, recomputed from its poses (KITTI: from the loop file)."""
    spec = get_dataset(dataset)
    seq = Sequence(dataset, sequence, root)
    positions = seq.positions()
    travelled = arc_length(positions)
    recent = spec.recent(sequence)
    if spec.loop_ground_truth:
        positives = load_loop_ground_truth((Path(root) if root is not None else data_root()) / dataset
                                           / spec.loop_ground_truth)
        neither = np.zeros(len(positives), dtype=bool)
    else:
        positives, neither = revisits(positions, spec.frame_gap, spec.revisit_radius, recent)
        if spec.same_direction_only:
            positives, neither = same_direction(positions, positives, neither)
    # Too recent scans are never revisits. This holds by construction for the revisits above and removes nothing
    # from the KITTI loops either; it keeps the definition one for every dataset.
    positives = tuple(found[travelled[query] - travelled[found] >= recent] for query, found in enumerate(positives))
    return GroundTruth(positives=positives, neither=neither, arc_length=travelled, recent_distance=recent,
                       frame_gap=spec.frame_gap, first_query=spec.first_query)


def ntu_sequence(flight: str, sensor: str) -> str:
    """Sequence directory of one sensor of an NTU VIRAL flight (sensor: 'horizontal' or 'vertical')."""
    return f"{flight}_{sensor}"


# The two sensors of an NTU VIRAL flight record paired frames with the same ground truth; the setting names the sensor
# of the database and of the queries.
NTU_SETTINGS = {"hh": ("horizontal", "horizontal"), "vv": ("vertical", "vertical"), "hv": ("horizontal", "vertical")}


def sequence_ground_truth(dataset: str, sequence: str, root: Path | None = None) -> GroundTruth:
    """Ground truth of a sequence as named in a run directory (an NTU VIRAL run is named after its flight)."""
    if dataset == "ntu_viral":
        return ground_truth(dataset, ntu_sequence(sequence, "horizontal"), root)
    return ground_truth(dataset, sequence, root)


@dataclass(frozen=True)
class InterSessionGroundTruth:
    """Ground truth of the inter-session test: queries of one sequence against all scans of another."""

    near: np.ndarray          # bool (num_query_scans, num_database_scans): database scan within the radius
    queries: np.ndarray       # query scans with at least one database scan within the radius


def inter_session_ground_truth(root: Path | None = None) -> InterSessionGroundTruth:
    """HeLiPR Town03 queries against the Town01 database (both VLP-16), revisits within 5 m (Table II)."""
    dataset = INTER_SESSION["dataset"]
    database = Sequence(dataset, INTER_SESSION["database"], root).positions()
    queries = Sequence(dataset, INTER_SESSION["queries"], root).positions()
    near = cdist(queries, database) < INTER_SESSION["revisit_radius"]
    return InterSessionGroundTruth(near=near, queries=np.flatnonzero(near.any(axis=1)))
