"""Steps shared by the preparation of every dataset: range filter, writing a prepared sequence, summary.

A prepared sequence, as ``gold.datasets.Sequence`` reads it:

    <data root>/<dataset>/<sequence>/scans/frame_000000.npy    float32 (N, 3), sensor frame, one file per frame
    <data root>/<dataset>/<sequence>/poses.npy                 float64 (n, 4, 4), world <- sensor
    <data root>/<dataset>/<sequence>/frames.csv                provenance, one row per frame

Every file is written under a temporary name and renamed when complete. ``poses.npy`` and ``frames.csv`` are
written last: a sequence that has both is complete and is skipped when a tool runs again, and the scans of an
interrupted run are kept.
"""
import csv
import os
from collections.abc import Callable, Iterable, Sequence as SequenceOf
from fractions import Fraction
from pathlib import Path
from typing import BinaryIO

import numpy as np


def points_in_range(xyz: np.ndarray, min_range: float, max_range: float) -> np.ndarray:
    """The points with ``min_range < |p| < max_range`` (meters), in their original order.

    The range is computed and compared in float32, the precision of the recorded points, so the selection is the
    same on every platform. Rows with a NaN or an infinite coordinate fail the test and are dropped.
    """
    if xyz.dtype != np.float32:
        raise TypeError(f"expected float32 points, got {xyz.dtype}")
    distance = np.linalg.norm(xyz, axis=1)
    # Python floats keep the comparison in float32 under every NumPy casting rule.
    return xyz[(distance > float(min_range)) & (distance < float(max_range))]


def fused_product(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """``a @ b`` for float64 matrices, every entry accumulated by fused multiply-adds (exact products, one rounding
    per term from the first term on). This is how the BLAS kernel of the environment that prepared the paper's poses
    evaluated these products; a plain NumPy product can differ from it in the last bit."""
    out = np.empty((a.shape[0], b.shape[1]))
    for i in range(a.shape[0]):
        for j in range(b.shape[1]):
            total = float(Fraction(a[i, 0]) * Fraction(b[0, j]))
            for m in range(1, a.shape[1]):
                total = float(Fraction(a[i, m]) * Fraction(b[m, j]) + Fraction(total))
            out[i, j] = total
    return out


def path_length(poses: np.ndarray) -> float:
    """Length in meters of the polyline through the positions of ``poses`` (n, 4, 4)."""
    return float(np.linalg.norm(np.diff(poses[:, :3, 3], axis=0), axis=1).sum()) if len(poses) > 1 else 0.0


def save_atomic(path: Path, write: Callable[[BinaryIO], object]) -> None:
    """Writes ``path`` through ``write(handle)`` under a temporary name, then renames it: never a partial file."""
    temporary = path.with_name(f".{path.name}.tmp")
    with open(temporary, "wb") as handle:
        write(handle)
    os.replace(temporary, path)


class SequenceWriter:
    """Writes one prepared sequence under ``<root>/<dataset>/<sequence>``."""

    def __init__(self, root: Path, dataset: str, sequence: str):
        self.name = f"{dataset}/{sequence}"
        self.directory = Path(root) / dataset / sequence
        self.scans = self.directory / "scans"

    def is_complete(self) -> bool:
        """True when a previous run finished this sequence (poses and provenance written, every scan present)."""
        poses, frames = self.directory / "poses.npy", self.directory / "frames.csv"
        if not (poses.is_file() and frames.is_file()):
            return False
        count = len(np.load(poses, mmap_mode="r"))
        return all(self.scan_path(frame).is_file() for frame in range(count))

    def scan_path(self, frame: int) -> Path:
        return self.scans / f"frame_{frame:06d}.npy"

    def has_scan(self, frame: int) -> bool:
        return self.scan_path(frame).is_file()

    def write_scan(self, frame: int, xyz: np.ndarray) -> None:
        """Saves the float32 (N, 3) points of one frame."""
        if xyz.dtype != np.float32 or xyz.ndim != 2 or xyz.shape[1] != 3:
            raise ValueError(f"{self.name} frame {frame}: expected float32 (N, 3) points, got {xyz.dtype} {xyz.shape}")
        self.scans.mkdir(parents=True, exist_ok=True)
        save_atomic(self.scan_path(frame), lambda handle: np.save(handle, np.ascontiguousarray(xyz)))

    def finish(self, poses: np.ndarray, columns: SequenceOf[str], rows: Iterable[SequenceOf]) -> None:
        """Writes ``frames.csv`` (``columns``, one row per frame) and ``poses.npy`` float64 (n, 4, 4)."""
        rows = [list(row) for row in rows]
        if poses.dtype != np.float64 or poses.shape != (len(rows), 4, 4):
            raise ValueError(f"{self.name}: {len(rows)} frames but poses {poses.dtype} {poses.shape}")
        missing = [frame for frame in range(len(rows)) if not self.has_scan(frame)]
        if missing:
            raise RuntimeError(f"{self.name}: {len(missing)} scans missing, first frame {missing[0]}")
        self.directory.mkdir(parents=True, exist_ok=True)
        save_atomic(self.directory / "frames.csv", lambda handle: handle.write(_csv_bytes(columns, rows)))
        save_atomic(self.directory / "poses.npy", lambda handle: np.save(handle, poses))


def _csv_bytes(columns: SequenceOf[str], rows: list[list]) -> bytes:
    lines = [",".join(columns)] + [",".join(str(value) for value in row) for row in rows]
    return ("\n".join(lines) + "\n").encode()


def read_frames(directory: Path) -> list[dict[str, str]]:
    """The rows of the ``frames.csv`` of a prepared sequence."""
    with open(Path(directory) / "frames.csv", newline="") as handle:
        return list(csv.DictReader(handle))


def summarize(root: Path, dataset: str, expected: dict[str, int]) -> bool:
    """Prints scans, path length and median points per scan of the prepared sequences of ``dataset`` and compares
    the number of scans with ``expected`` (the data the paper was evaluated on). True when every count matches."""
    print(f"\n{'sequence':<28}{'scans':>8}{'expected':>10}{'path [m]':>11}{'points':>9}")
    total, total_expected, matches = 0, 0, True
    for sequence, count_expected in expected.items():
        directory = Path(root) / dataset / sequence
        if not (directory / "poses.npy").is_file():
            print(f"{sequence:<28}{'-':>8}{count_expected:>10}   not prepared")
            matches = False
            continue
        poses = np.load(directory / "poses.npy")
        points = [int(row["points"]) for row in read_frames(directory)]
        count = len(poses)
        total, total_expected = total + count, total_expected + count_expected
        matches &= count == count_expected
        flag = "" if count == count_expected else "   MISMATCH"
        print(f"{sequence:<28}{count:>8}{count_expected:>10}{path_length(poses):>11.0f}{np.median(points):>9.0f}{flag}")
    print(f"{'total':<28}{total:>8}{total_expected:>10}")
    print("all scan counts match the paper" if matches else "some sequences differ from the paper (see above)")
    return matches
