"""Per-point features of the teacher and of the student, compared in the teacher's feature space (Figs. 1 and 5).

The teacher's feature of a point is the concatenation of its voxel's features at Utonia's five encoder levels, 1386
values (``gold.models.teacher``). The student's is its voxel's 72 values mapped into the same space by the projection
head of the distillation (Sec. III-A), so both models are compared with the metric of the distillation loss (Eq. 1):
every level L2-normalized on its own, then the cosine per level.

A scan is described as it is given. The student's input features are computed on it, in float32 and without the
cache, so a rotated copy of a scan gets input features of its own, and the voxel representatives of both models are
drawn with the same seed for every copy.
"""
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from gold.datasets.frames import batch_frames, to_device
from gold.features.invariant import invariant_features, model_input
from gold.geometry.voxel_grid import voxelize
from gold.models.checkpoints import load_frozen_student, load_head
from gold.models.head import global_descriptors
from gold.models.student import TEACHER_LEVEL_DIMS
from gold.models.teacher import Teacher

VOXEL_SEED = 0          # seed of the voxel representatives, the same for every copy of a scan
FEATURE_WORKERS = 8     # threads of the neighbor search of the input features (the result does not depend on it)


def level_normalize(features: torch.Tensor) -> torch.Tensor:
    """(N, 1386) features with each of the five level blocks L2-normalized on its own."""
    return torch.cat([F.normalize(block, dim=-1) for block in features.split(TEACHER_LEVEL_DIMS, -1)], -1)


def level_cosines(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Cosine between the features of the same N points in ``a`` and ``b``, (N, 1386) each: (5, N), one row per
    level, finest first."""
    return torch.stack([F.cosine_similarity(x, y, dim=-1)
                        for x, y in zip(a.split(TEACHER_LEVEL_DIMS, -1), b.split(TEACHER_LEVEL_DIMS, -1))])


class PointFeatures:
    """The frozen teacher, the frozen student with its projector and, optionally, the student's NetVLAD head.

    Args:
        student: weight file of the student (with its projector).
        teacher: Utonia's ``utonia.pth``; None reads the environment variable ``GOLD_UTONIA_CKPT``.
        head: weight file of the NetVLAD head, needed only by ``global_descriptor``.
    """

    def __init__(self, student: Path, teacher: Path | None = None, head: Path | None = None, device: str = "cuda"):
        self.teacher = Teacher(teacher, device)
        self.student = load_frozen_student(student, device)
        self.head = load_head(head, device) if head is not None else None

    @torch.no_grad()
    def teacher_features(self, xyz: np.ndarray) -> torch.Tensor:
        """Level-normalized teacher feature of every point of a scan: float32 (N, 1386) on the GPU."""
        return level_normalize(self.teacher.point_features(xyz, seed=VOXEL_SEED))

    @torch.no_grad()
    def student_features(self, xyz: np.ndarray) -> tuple[torch.Tensor, torch.Tensor]:
        """Level-normalized student feature of every point of a scan in the teacher's space, float32 (N, 1386), and
        the student's features of the scan's voxels, float32 (M, 72), both on the GPU."""
        inputs = model_input(invariant_features(xyz, workers=FEATURE_WORKERS).cpu().numpy())
        sample = voxelize(xyz, inputs, np.arange(len(xyz)), seed=VOXEL_SEED)
        voxel_features = self.student(to_device(batch_frames([sample])))[0]
        point_features = self.student.project(voxel_features)[sample["inverse"].to(voxel_features.device)]
        return level_normalize(point_features), voxel_features

    @torch.no_grad()
    def global_descriptor(self, voxel_features: torch.Tensor) -> torch.Tensor:
        """Unit global descriptor (256,) of a scan from the student's voxel features."""
        if self.head is None:
            raise ValueError("no NetVLAD head was loaded")
        return global_descriptors(self.head, [voxel_features])[0]
