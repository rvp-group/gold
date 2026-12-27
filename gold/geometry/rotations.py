"""Rotations of a scan about its sensor origin.

Evaluation (Sec. IV-A): a tilted query is rotated about a random horizontal axis by 30 or 90 degrees, with the
database as recorded. The axis of query ``i`` is drawn from ``np.random.default_rng(i)``, so every method sees the same
rotations. Training (Sec. III-A, III-B) rotates every scan by its own random rotation.

Every function returns a float32 (3, 3) matrix ``R`` that rotates the points of a scan as ``xyz @ R.T``.
"""
import numpy as np
from scipy.spatial.transform import Rotation

from gold.datasets.registry import TILT30, TILT90, UPRIGHT

# Tilt of the queries in each evaluation mode, in degrees.
MODE_TILT_DEGREES = {TILT30: 30.0, TILT90: 90.0}


def tilt_rotation(degrees: float, rng: np.random.Generator) -> np.ndarray:
    """Rotation by ``degrees`` about a horizontal axis whose azimuth is drawn uniformly from ``rng``."""
    azimuth = rng.uniform(0, 2 * np.pi)
    axis = np.array([np.cos(azimuth), np.sin(azimuth), 0.0])
    return Rotation.from_rotvec(np.radians(degrees) * axis).as_matrix().astype(np.float32)


def mode_rotation(mode: str, index: int) -> np.ndarray:
    """Rotation of scan ``index`` in an evaluation mode: the identity for ``upright``, a tilt for ``tilt30``/``tilt90``.

    The NTU VIRAL settings (hh, vv, hv) pair the scans of two sensors and use upright scans.
    """
    if mode == UPRIGHT:
        return np.eye(3, dtype=np.float32)
    if mode not in MODE_TILT_DEGREES:
        raise ValueError(f"unknown mode '{mode}', expected one of {[UPRIGHT, *MODE_TILT_DEGREES]}")
    return tilt_rotation(MODE_TILT_DEGREES[mode], np.random.default_rng(index))


def random_rotation(rng: np.random.Generator, p_identity: float, p_yaw: float) -> np.ndarray:
    """Training rotation: the identity with probability ``p_identity``, a uniform rotation about the vertical axis
    with probability ``p_yaw``, otherwise a rotation drawn uniformly over SO(3)."""
    u = rng.random()
    if u < p_identity:
        return np.eye(3, dtype=np.float32)
    if u < p_identity + p_yaw:
        return Rotation.from_euler("z", rng.uniform(0, 2 * np.pi)).as_matrix().astype(np.float32)
    return Rotation.random(random_state=rng.integers(1 << 31)).as_matrix().astype(np.float32)
