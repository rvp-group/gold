"""Network input of the scans of one sequence under one evaluation mode (Sec. IV-A).

``ScanFrames`` builds the student's input. Scan ``i`` is rotated about its sensor origin by the rotation of the mode
(``gold.geometry.mode_rotation``), its cached input features, computed once on the scan as stored, get the constant
channel, and the rotated scan is voxelized at 5 cm with the voxel representatives seeded by ``i``. The input features
are invariant to rotation by construction, so a tilted query differs from the upright scan only by the frame in
which the network sees its points.

Scans are batched with ``batch_frames``; ``frame_loader`` gives batches of 8 consecutive scans, as in every evaluation
of the paper. The student's bf16 output for a scan changes slightly with the batch it is computed in and, because the
sparse convolutions choose their kernels by timing them, from one process to another; the same batch computed twice in
one process gives the same bits.
"""
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset, Subset

from gold.datasets.registry import UPRIGHT
from gold.datasets.sequence import Sequence
from gold.features.cache import load_input_features
from gold.features.invariant import model_input
from gold.geometry.rotations import mode_rotation
from gold.geometry.voxel_grid import voxelize

BATCH_SIZE = 8
INPUT_KEYS = ("coord", "grid_coord", "feat")


class ScanFrames(Dataset):
    """Student input of every scan of a sequence: ``coord`` float32 (M, 3) voxel coordinates in the rotated frame,
    ``grid_coord`` int64 (M, 3), ``feat`` float32 (M, 8). Needs the input-feature cache of the sequence."""

    def __init__(self, sequence: Sequence, mode: str = UPRIGHT, cache_root: Path | None = None):
        self.sequence, self.mode, self.cache_root = sequence, mode, cache_root

    def __len__(self) -> int:
        return len(self.sequence)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        xyz = self.sequence.scan(index)
        features = model_input(load_input_features(self.sequence, index, self.cache_root))
        sample = voxelize(xyz @ mode_rotation(self.mode, index).T, features, np.arange(len(xyz)), seed=index)
        return {key: sample[key] for key in INPUT_KEYS}


def batch_frames(frames: list[dict[str, torch.Tensor]]) -> dict[str, torch.Tensor]:
    """Concatenates the inputs of several scans: ``coord``, ``grid_coord``, ``feat``, plus ``offset`` (cumulative
    voxel counts, the separators LitePT expects) and ``sizes`` (voxels per scan)."""
    batch = {key: torch.cat([frame[key] for frame in frames]) for key in INPUT_KEYS}
    sizes = torch.tensor([frame["coord"].shape[0] for frame in frames])
    batch["offset"] = torch.cumsum(sizes, 0)
    batch["sizes"] = sizes
    return batch


def to_device(batch: dict, device: str = "cuda") -> dict:
    """Moves the tensors of a batch to ``device`` (non-blocking); other values are kept."""
    return {key: (value.to(device, non_blocking=True) if isinstance(value, torch.Tensor) else value)
            for key, value in batch.items()}


def frame_loader(sequence: Sequence, mode: str = UPRIGHT, workers: int = 4, indices: list[int] | None = None,
                 cache_root: Path | None = None, batch_size: int = BATCH_SIZE) -> DataLoader:
    """Batches of the student input of a sequence (or of the scans ``indices`` only), in order."""
    dataset = ScanFrames(sequence, mode, cache_root)
    if indices is not None:
        dataset = Subset(dataset, indices)
    return DataLoader(dataset, batch_size=batch_size, num_workers=workers, collate_fn=batch_frames)

