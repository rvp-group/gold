"""Cache of the input features of every scan.

The input features of a scan are computed once, on the scan as stored (they do not depend on its orientation), and
reused by every stage and every evaluation mode::

    <work root>/cache/input_features/<dataset>/<sequence>/frame_000000.npy      float16 (N, 7)

Files are written atomically (temporary name, then rename), so an interrupted run never leaves a partial file and
a new run computes only the missing ones.
"""
import os
from pathlib import Path

import numpy as np

from gold.datasets.sequence import Sequence
from gold.features.invariant import invariant_features
from gold.paths import work_root


def cache_directory(sequence: Sequence, root: Path | None = None) -> Path:
    """Directory of the cached input features of a sequence (``root`` defaults to the work root)."""
    return (Path(root) if root is not None else work_root()) / "cache" / "input_features" / sequence.dataset / \
        sequence.name


def cache_path(sequence: Sequence, index: int, root: Path | None = None) -> Path:
    return cache_directory(sequence, root) / f"frame_{index:06d}.npy"


def compute_cached_features(xyz: np.ndarray, workers: int) -> np.ndarray:
    """Input features of one scan as they are cached: float16 (N, 7)."""
    return invariant_features(xyz, workers=workers).half().cpu().numpy()


def ensure_input_features(sequence: Sequence, root: Path | None = None, workers: int | None = None,
                          verbose: bool = True) -> int:
    """Computes the input features of every scan of ``sequence`` that has no cache file yet; returns their number.

    Runs in the calling process (it needs the GPU). ``workers`` (threads of the neighbor search) defaults to every
    CPU this process may run on.
    """
    directory = cache_directory(sequence, root)
    directory.mkdir(parents=True, exist_ok=True)
    missing = [i for i in range(len(sequence)) if not cache_path(sequence, i, root).exists()]
    if not missing:
        return 0
    workers = workers or len(os.sched_getaffinity(0))
    for count, index in enumerate(missing, 1):
        path = cache_path(sequence, index, root)
        temporary = path.with_name(path.stem + ".tmp.npy")
        np.save(temporary, compute_cached_features(sequence.scan(index), workers))
        os.replace(temporary, path)
        if verbose and (count % 1000 == 0 or count == len(missing)):
            print(f"input features of {sequence.dataset}/{sequence.name}: {count}/{len(missing)} scans", flush=True)
    return len(missing)


def load_input_features(sequence: Sequence, index: int, root: Path | None = None) -> np.ndarray:
    """Cached input features of scan ``index``, float16 (N, 7)."""
    return np.load(cache_path(sequence, index, root))
