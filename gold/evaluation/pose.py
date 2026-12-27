"""Accuracy of the verifier's registration (Table VII).

On the queries whose top-1 is a revisit, the registration of the verifier (candidate <- query, the query as it was
queried, that is rotated in a tilted mode) is compared with the ground truth. The paper compares on the queries both
GOLD and BEVPlace++ recognize: BEVPlace++'s recognized queries are read from the reference file, it is not run here.

Upright, the error is planar, as BEVPlace++ only estimates a planar pose: the horizontal translation error and the yaw
error, the yaw being the angle of the rotated x axis in the horizontal plane. At 90 degrees it is the full 6-DoF
error: the translation error and the angle of the relative rotation. A query succeeds when its errors are below
1 m and 5 degrees; a recognized query without a registration counts as a failure and has no error in the medians.
"""
from dataclasses import dataclass

import numpy as np

from gold.datasets import get_dataset
from gold.evaluation.metrics import top_candidates
from gold.evaluation.protocol import GroundTruth
from gold.evaluation.runs import Predictions, Verification
from gold.geometry.rotations import mode_rotation

SUCCESS_TRANSLATION = 1.0   # meters
SUCCESS_ROTATION = 5.0      # degrees


@dataclass(frozen=True)
class PoseSetting:
    """A row of Table VII."""

    name: str
    dataset: str
    sequences: tuple        # pooled when more than one
    mode: str
    planar: bool            # planar error (upright) or 6-DoF error


TABLE_SETTINGS = (
    PoseSetting("newer_college_upright", "newer_college", get_dataset("newer_college").sequences, "upright",
                planar=True),
    PoseSetting("helipr_town03_upright", "helipr", ("town03_vlp16",), "upright", planar=True),
    PoseSetting("kitti_upright", "kitti", ("00",), "upright", planar=True),
    PoseSetting("kitti_tilt90", "kitti", ("00",), "tilt90", planar=False),
)


def recognized_queries(predictions: Predictions, truth: GroundTruth) -> tuple[np.ndarray, np.ndarray]:
    """(query, top-1) of the queries of the precision-recall range whose top-1, after the removal of the too recent
    candidates, is a revisit."""
    top, _ = top_candidates(predictions, truth)
    start = max(truth.query_range().start, truth.first_query)
    pairs = [(query, top[query]) for query in range(start, truth.query_range().stop)
             if query in top and top[query] in set(truth.positives[query].tolist())]
    query = np.array([q for q, _ in pairs], dtype=np.int64)
    return query, np.array([c for _, c in pairs], dtype=np.int64)


def relative_ground_truth(poses: np.ndarray, mode: str, query: np.ndarray, candidate: np.ndarray) -> np.ndarray:
    """Ground-truth registration candidate <- query of each pair, float64 (n, 4, 4); the query scan rotated as in
    ``mode`` (its points are ``xyz @ R.T``)."""
    out = np.empty((len(query), 4, 4))
    for row, (q, c) in enumerate(zip(query.tolist(), candidate.tolist())):
        unrotate = np.eye(4)
        unrotate[:3, :3] = mode_rotation(mode, q).T
        out[row] = np.linalg.inv(poses[c]) @ poses[q] @ unrotate
    return out


def registrations(verification: Verification, query: np.ndarray, candidate: np.ndarray) -> np.ndarray:
    """The verifier's registration of each (query, candidate) pair, float64 (n, 4, 4), NaN where there is none."""
    if verification.pose is None:
        raise ValueError("the verification file has no registrations")
    pairs = zip(verification.query.tolist(), verification.candidate.tolist())
    row_of = {pair: row for row, pair in enumerate(pairs)}
    return np.stack([verification.pose[row_of[(q, c)]] for q, c in zip(query.tolist(), candidate.tolist())]) \
        if len(query) else np.zeros((0, 4, 4))


def _yaw(rotation: np.ndarray) -> np.ndarray:
    return np.degrees(np.arctan2(rotation[..., 1, 0], rotation[..., 0, 0]))


def pose_errors(estimate: np.ndarray, truth: np.ndarray, planar: bool) -> tuple[np.ndarray, np.ndarray]:
    """(translation error in meters, rotation error in degrees) of each pair, NaN where there is no estimate."""
    registered = np.isfinite(estimate).all(axis=(1, 2))
    rotation, translation = estimate[:, :3, :3], estimate[:, :3, 3]
    if planar:
        translation_error = np.linalg.norm(translation[:, :2] - truth[:, :2, 3], axis=1)
        rotation_error = np.abs((_yaw(rotation) - _yaw(truth[:, :3, :3]) + 180.0) % 360.0 - 180.0)
    else:
        translation_error = np.linalg.norm(translation - truth[:, :3, 3], axis=1)
        trace = np.einsum("nij,nij->n", rotation, truth[:, :3, :3])
        rotation_error = np.degrees(np.arccos(np.clip((trace - 1) / 2, -1, 1)))
    return np.where(registered, translation_error, np.nan), np.where(registered, rotation_error, np.nan)


@dataclass(frozen=True)
class PoseAccuracy:
    queries: int            # queries compared
    translation: float      # median translation error, meters
    rotation: float         # median rotation error, degrees
    success: float          # share of the queries with both errors below the thresholds
    unregistered: int       # queries without a registration

    def as_dict(self) -> dict:
        return dict(queries=self.queries, translation=self.translation, rotation=self.rotation, success=self.success,
                    unregistered=self.unregistered)


def accuracy(translation_error: np.ndarray, rotation_error: np.ndarray) -> PoseAccuracy:
    registered = np.isfinite(translation_error)
    if not registered.any():
        return PoseAccuracy(len(registered), np.nan, np.nan, 0.0, int((~registered).sum()))
    success = (translation_error < SUCCESS_TRANSLATION) & (rotation_error < SUCCESS_ROTATION)
    return PoseAccuracy(queries=int(len(registered)), translation=float(np.median(translation_error[registered])),
                        rotation=float(np.median(rotation_error[registered])), success=float(success.mean()),
                        unregistered=int((~registered).sum()))
