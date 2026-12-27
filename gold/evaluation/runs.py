"""Files of a run under the work root, and how they are read and written.

A run is the output of one variant of the method (a row of the paper's tables) on one sequence and mode:

    runs/<variant>/<dataset>/<sequence>/<mode>/predictions.npz     what the scorer reads
    runs/<variant>/<dataset>/<sequence>/<mode>/verification.npz    the verifier's scores of the candidate list

NTU VIRAL runs are named after the flight (``eee_01``, ...) and the setting (``hh``, ``vv``, ``hv``). The inter-session
test of HeLiPR is the sequence ``inter_session`` of the dataset ``helipr``.

``predictions.npz``: one row per (query, candidate), queries ascending, the candidates of a query in rank order.

    query       int32 (M,)
    candidate   int32 (M,)
    distance    float32 (M,)   confidence of the candidate if it were the top one; lower is more confident

``verification.npz``: the candidate list of every query in retrieval order: the verified shortlist first, then the
retrieval candidates that follow it, unverified (``verified`` false, scores NaN; the runs Table VII is scored from
verify the whole list, ``gold.pipeline.variants.Variant.registered_candidates``). The unverified candidates matter:
when the protocol removes every verified candidate of a query as too recent, the top-1 is the first remaining one.
The ranked predictions of any ranking key and of any shortlist size up to the verified one are derived from it
(``gold.evaluation.ranking``).

    query, candidate      int32 (M,)
    verified              bool (M,)
    global_distance       float32 (M,)   distance of the first stage, the confidence of an unverified candidate
    spectral              float32 (M,)   lambda, spectral consistency of the mutual matches
    overlap               float32 (M,)   overlap after registration
    visibility            float32 (M,)   free-space consistency (vis)
    num_matches           float32 (M,)   number of mutual matches
    translation           float32 (M,)   norm of the registered translation, meters
    pose                  float32 (M, 4, 4), optional: registration candidate <- query, the query as it was queried
                                         (rotated in a tilted mode)

A verified pair with fewer than four mutual matches is not registered: spectral and overlap 0, visibility and
translation -1, pose NaN.
"""
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from gold.paths import work_root

PREDICTIONS = "predictions.npz"
VERIFICATION = "verification.npz"
INTER_SESSION_SEQUENCE = "inter_session"
SCORE_FIELDS = ("global_distance", "spectral", "overlap", "visibility", "num_matches", "translation")


def run_directory(variant: str, dataset: str, sequence: str, mode: str, work: Path | None = None) -> Path:
    return (Path(work) if work is not None else work_root()) / "runs" / variant / dataset / sequence / mode


@dataclass(frozen=True)
class Predictions:
    """Ranked candidate lists of every query (rows grouped by query, queries ascending)."""

    query: np.ndarray        # int64 (M,)
    candidate: np.ndarray    # int64 (M,)
    distance: np.ndarray     # float64 (M,)

    def __post_init__(self):
        if len(self.query) and np.any(np.diff(self.query) < 0):
            raise ValueError("predictions must list the queries in ascending order")

    def __len__(self) -> int:
        return len(self.query)

    def select(self, rows: np.ndarray) -> "Predictions":
        return Predictions(self.query[rows], self.candidate[rows], self.distance[rows])

    def lists(self) -> dict:
        """{query: candidates in rank order}."""
        queries, starts = np.unique(self.query, return_index=True)
        ends = np.r_[starts[1:], len(self.query)]
        return {int(q): self.candidate[a:b] for q, a, b in zip(queries, starts, ends)}

    def first_rows(self) -> np.ndarray:
        """Index of the top candidate of every query."""
        return np.flatnonzero(np.r_[True, self.query[1:] != self.query[:-1]]) if len(self.query) else \
            np.zeros(0, dtype=np.int64)


def save_predictions(path: Path, query: np.ndarray, candidate: np.ndarray, distance: np.ndarray) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.stem + ".tmp.npz")
    np.savez_compressed(temporary, query=np.asarray(query, dtype=np.int32),
                        candidate=np.asarray(candidate, dtype=np.int32),
                        distance=np.asarray(distance, dtype=np.float32))
    temporary.replace(path)


def load_predictions(path: Path) -> Predictions:
    with np.load(path) as data:
        return Predictions(query=data["query"].astype(np.int64), candidate=data["candidate"].astype(np.int64),
                           distance=data["distance"].astype(np.float64))


@dataclass(frozen=True)
class Verification:
    """The candidate lists of a run with the verifier's scores (see the module docstring)."""

    query: np.ndarray            # int64 (M,)
    candidate: np.ndarray        # int64 (M,)
    verified: np.ndarray         # bool (M,)
    global_distance: np.ndarray  # float64 (M,)
    spectral: np.ndarray         # float64 (M,)
    overlap: np.ndarray          # float64 (M,)
    visibility: np.ndarray       # float64 (M,)
    num_matches: np.ndarray      # float64 (M,)
    translation: np.ndarray      # float64 (M,)
    pose: np.ndarray | None = None   # float64 (M, 4, 4) or None

    def __len__(self) -> int:
        return len(self.query)

    def list_starts(self) -> np.ndarray:
        """Index of the first row of every query's candidate list, followed by the number of rows."""
        if len(self.query) and np.any(np.diff(self.query) < 0):
            raise ValueError("verification rows must list the queries in ascending order")
        return np.r_[np.flatnonzero(np.r_[True, self.query[1:] != self.query[:-1]]), len(self.query)]


def save_verification(path: Path, verification: Verification) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    arrays = dict(query=np.asarray(verification.query, dtype=np.int32),
                  candidate=np.asarray(verification.candidate, dtype=np.int32),
                  verified=np.asarray(verification.verified, dtype=bool),
                  **{name: np.asarray(getattr(verification, name), dtype=np.float32) for name in SCORE_FIELDS})
    if verification.pose is not None:
        arrays["pose"] = np.asarray(verification.pose, dtype=np.float32)
    temporary = path.with_name(path.stem + ".tmp.npz")
    np.savez_compressed(temporary, **arrays)
    temporary.replace(path)


def load_verification(path: Path) -> Verification:
    with np.load(path) as data:
        return Verification(query=data["query"].astype(np.int64), candidate=data["candidate"].astype(np.int64),
                            verified=data["verified"].astype(bool),
                            **{name: data[name].astype(np.float64) for name in SCORE_FIELDS},
                            pose=data["pose"].astype(np.float64) if "pose" in data.files else None)
