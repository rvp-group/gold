"""The teacher's features of the KITTI training and validation scans, computed once and stored (Sec. III-A).

The distillation regresses, for every point the student sees, the teacher's feature of the same point in the full
upright scan, and the "teacher + NetVLAD" ablation trains its head on the teacher's features. The teacher (Utonia,
frozen, ``gold.models.Teacher``) therefore runs once per scan, on the scan as stored (upright), and its encoder
features are stored level by level at their own resolution, with the pooling indices that link the levels::

    <cache root>/kitti/<XX>/frame_000000.pt       (cache root: <work root>/cache/teacher by default)
        raw2grid   int32 (N,)          point of the scan -> its voxel of level 0 (5 cm)
        feat_l{k}  float16 (M_k, C_k)  features of level k = 0 (finest, 54 values) ... 4 (deepest, 576 values)
        pool_l{k}  int32 (M_k,)        voxel of level k -> its voxel of level k + 1, for k = 0 ... 3

The 1386 values of a point (``point_targets``) or of a level-0 voxel (``teacher_features``) are rebuilt exactly from
these. A KITTI scan takes about 52 MB, KITTI 02-10 (the validation and training sequences) about 910 GB. The voxel
representatives of scan ``i`` are drawn with seed ``i`` and the teacher's serialization shuffle is off, so the cache
is a function of the scans, up to the floating-point rounding of the GPU.
"""
import os
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

from gold.datasets.registry import UPRIGHT
from gold.datasets.sequence import Sequence
from gold.models.teacher import NUM_LEVELS, Teacher, TeacherLevels, TeacherScanFrames
from gold.paths import work_root

FEATURE_KEYS = tuple(f"feat_l{level}" for level in range(NUM_LEVELS))
POOLING_KEYS = tuple(f"pool_l{level}" for level in range(NUM_LEVELS - 1))


def cache_root(root: Path | None = None) -> Path:
    """The teacher cache root: ``root`` if given, else ``<work root>/cache/teacher``."""
    return Path(root) if root is not None else work_root() / "cache" / "teacher"


def cache_path(sequence: str, index: int, root: Path | None = None) -> Path:
    """File of the teacher features of scan ``index`` of KITTI sequence ``sequence``."""
    return cache_root(root) / "kitti" / sequence / f"frame_{index:06d}.pt"


def cache_entry(levels: TeacherLevels) -> dict[str, torch.Tensor]:
    """The stored form of the teacher's features of one scan (CPU tensors, see the module docstring)."""
    entry = {"raw2grid": levels.inverse.int()}
    for level, features in enumerate(levels.features):
        entry[f"feat_l{level}"] = features.half().cpu()
    for level, parents in enumerate(levels.parents):
        entry[f"pool_l{level}"] = parents.int().cpu()
    return entry


def load_entry(sequence: str, index: int, root: Path | None = None, keys=None) -> dict[str, torch.Tensor]:
    """The cached teacher features of a scan (only ``keys`` if given)."""
    entry = torch.load(cache_path(sequence, index, root), weights_only=True)
    return entry if keys is None else {key: entry[key] for key in keys}


def teacher_features(entry: dict[str, torch.Tensor], voxels: torch.Tensor) -> torch.Tensor:
    """Teacher features of level-0 voxels: float16 (len(voxels), 1386), the five levels concatenated, finest first.

    Each voxel takes the features of the voxels that contain it at the coarser levels; only the requested rows are
    built (all 1386 values of every voxel of a KITTI scan would take about 250 MB)."""
    parts = []
    for level in range(NUM_LEVELS):
        parts.append(entry[f"feat_l{level}"][voxels])
        if level < NUM_LEVELS - 1:
            voxels = entry[f"pool_l{level}"].long()[voxels]
    return torch.cat(parts, dim=-1)


def point_targets(entry: dict[str, torch.Tensor], point_ids: np.ndarray) -> torch.Tensor:
    """Teacher features, float16 (K, 1386), of the points ``point_ids`` (indices into the full scan)."""
    return teacher_features(entry, entry["raw2grid"].long()[torch.from_numpy(point_ids).long()])


def missing_scans(sequence: str, indices, root: Path | None = None) -> list[int]:
    """The scans among ``indices`` whose teacher features are not cached."""
    return [index for index in indices if not cache_path(sequence, index, root).exists()]


def require_cache(sequence: str, indices, root: Path | None = None) -> None:
    """Raises if any of the scans ``indices`` of a KITTI sequence has no cached teacher features."""
    missing = missing_scans(sequence, list(indices), root)
    if missing:
        raise FileNotFoundError(
            f"{len(missing)} scans of KITTI {sequence} have no cached teacher features (first: "
            f"{cache_path(sequence, missing[0], root)}); run tools/cache_teacher_features.py first")


def build_teacher_cache(sequence: str, teacher: Teacher, root: Path | None = None, workers: int = 4,
                        limit: int | None = None, verbose: bool = True) -> int:
    """Caches the teacher features of every scan of a KITTI sequence that has none yet (the first ``limit`` scans
    only, if given); returns the number of scans computed. Files are written atomically, so an interrupted run
    resumes where it stopped."""
    scans = Sequence("kitti", sequence)
    count = len(scans) if limit is None else min(limit, len(scans))
    missing = missing_scans(sequence, range(count), root)
    if not missing:
        return 0
    cache_path(sequence, 0, root).parent.mkdir(parents=True, exist_ok=True)
    loader = DataLoader(Subset(TeacherScanFrames(scans, UPRIGHT), missing), batch_size=None, num_workers=workers,
                        prefetch_factor=4 if workers > 0 else None)
    started = time.perf_counter()
    for done, (index, inputs) in enumerate(zip(missing, loader), 1):
        path = cache_path(sequence, index, root)
        temporary = path.with_name(path.stem + ".tmp.pt")
        torch.save(cache_entry(teacher.levels(inputs)), temporary)
        os.replace(temporary, path)
        if verbose and (done % 200 == 0 or done == len(missing)):
            print(f"teacher features of KITTI {sequence}: {done}/{len(missing)} scans "
                  f"({(time.perf_counter() - started) / done * 1e3:.0f} ms per scan)", flush=True)
    return len(missing)
