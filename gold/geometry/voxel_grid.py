"""Voxelization of a scan at 5 cm, the resolution of the student and of the teacher (Sec. III-A).

Every occupied voxel keeps one point of the scan, drawn at random among the points that fall in it (Pointcept's
``GridSample`` in its training mode, FNV hash of the integer voxel coordinates, as shipped with Utonia). The kept
point carries its coordinates, its input features and its index in the scan, so that anything defined per point
of the full scan, such as a teacher target, can be looked up for every voxel. The voxel grid is aligned with the
axes of the frame in which the scan is given: a rotated scan is voxelized after the rotation.
"""
import numpy as np
import torch
from utonia import transform as utonia_transform

VOXEL_SIZE = 0.05  # meters

_GRID_SAMPLE = utonia_transform.Compose([
    dict(type="GridSample", grid_size=VOXEL_SIZE, hash_type="fnv", mode="train",
         return_grid_coord=True, return_inverse=True),
    dict(type="ToTensor"),
    dict(type="Collect", keys=("coord", "grid_coord", "inverse", "point_id"), feat_keys=("features",)),
])


def voxelize(xyz: np.ndarray, features: np.ndarray, point_ids: np.ndarray,
             seed: int | None = None) -> dict[str, torch.Tensor]:
    """One random point per 5 cm voxel of ``xyz``.

    Args:
        xyz: float32 (N, 3) points, in the frame whose axes define the voxel grid.
        features: (N, C) per-point features, returned as float32 for the kept points.
        point_ids: (N,) integer index of every point (usually ``np.arange(N)``).
        seed: if given, NumPy's global generator is seeded with it before sampling, which makes the kept points
            a function of the seed (evaluation seeds it with the scan index); if None, the global generator's
            current state decides.

    Returns:
        A dict of CPU tensors over the M occupied voxels: ``coord`` float32 (M, 3) coordinates of the kept points,
        ``grid_coord`` int64 (M, 3) voxel coordinates (shifted to start at 0), ``feat`` float32 (M, C),
        ``point_id`` int64 (M,) index of the kept point, ``inverse`` int64 (N,) voxel of every input point, and
        ``offset`` int64 (1,) = [M].
    """
    if seed is not None:
        np.random.seed(seed)
    sample = dict(coord=xyz, features=features, point_id=point_ids.astype(np.int64),
                  index_valid_keys=["coord", "features", "point_id"])
    return _GRID_SAMPLE(sample)
