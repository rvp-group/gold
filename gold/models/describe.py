"""The networks over a whole sequence: per-scan outputs for retrieval and verification (Sec. III-A, III-B).

``describe_sequence`` yields, for every scan of a sequence under an evaluation mode, the voxel coordinates in the
mode's frame, the frozen student's voxel features and the unit global descriptor. Plain local features follow from
the voxel features with ``gold.models.head.plain_local_features``. ``describe_teacher_sequence`` gives the global
descriptors of the "teacher + NetVLAD" ablation.
"""
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset

from gold.datasets.frames import frame_loader, to_device
from gold.datasets.registry import UPRIGHT
from gold.datasets.sequence import Sequence
from gold.models.head import NetVLADHead, global_descriptors
from gold.models.student import FrozenStudent
from gold.models.teacher import Teacher, TeacherScanFrames


@dataclass
class ScanOutput:
    index: int                  # scan index in the sequence
    coord: torch.Tensor         # float32 (M, 3), GPU: voxel coordinates in the frame of the mode
    features: torch.Tensor      # float32 (M, 72), GPU: student features of the voxels, same order
    descriptor: torch.Tensor    # float32 (256,), GPU: unit global descriptor


@torch.no_grad()
def describe_sequence(extractor: FrozenStudent, head: NetVLADHead, sequence: Sequence, mode: str = UPRIGHT,
                      workers: int = 4, indices: list[int] | None = None,
                      cache_root: Path | None = None) -> Iterator[ScanOutput]:
    """Per-scan outputs of the student and the head, in scan order (batches of 8 consecutive scans).

    Needs the input-feature cache of the sequence (``gold.features.ensure_input_features``).
    """
    scan_indices = list(range(len(sequence))) if indices is None else list(indices)
    position = 0
    for batch in frame_loader(sequence, mode, workers, indices, cache_root):
        batch = to_device(batch)
        features = extractor(batch)
        coords = batch["coord"].split(batch["sizes"].tolist())
        descriptors = global_descriptors(head, features)
        for scan_features, coord, descriptor in zip(features, coords, descriptors):
            yield ScanOutput(scan_indices[position], coord, scan_features, descriptor)
            position += 1


@torch.inference_mode()
def describe_teacher_sequence(teacher: Teacher, head: NetVLADHead, sequence: Sequence, mode: str = UPRIGHT,
                              workers: int = 4, indices: list[int] | None = None) -> torch.Tensor:
    """Unit global descriptors float32 (n, 256) of the teacher + NetVLAD ablation, one scan at a time, in scan order
    (of the scans ``indices`` only, if given)."""
    dataset = TeacherScanFrames(sequence, mode)
    if indices is not None:
        dataset = Subset(dataset, list(indices))
    loader = DataLoader(dataset, batch_size=None, num_workers=workers, prefetch_factor=4 if workers > 0 else None)
    descriptors = []
    for inputs in loader:
        features = teacher.voxel_features(inputs)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            descriptors.append(head(features).float())
    return F.normalize(torch.stack(descriptors), dim=-1)
