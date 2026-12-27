"""The teacher (Sec. III-A): Utonia, a Point Transformer V3 pretrained on upright scenes, kept frozen.

The teacher runs with its outdoor settings: coordinates scaled by 0.2 on its 0.01 grid, i.e. 5 cm voxels, with an
input of scaled coordinates, zero color and normals oriented toward the sensor. The teacher feature of a voxel is
the concatenation of the features of the voxel at the five encoder levels, finest first (54 + 108 + 216 + 432 +
576 = 1386 values); a point gets the feature of its voxel. Distillation targets come from the upright scan.

Utonia's serialization shuffle is turned off, so the forward pass is a deterministic function of its input. The
representative point of every voxel is drawn by NumPy's global generator, seeded with ``seed`` when one is given.
The teacher's weights are not part of this release: ``Teacher`` takes the path of ``utonia.pth``, by default from
the environment variable ``GOLD_UTONIA_CKPT``.
"""
import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import open3d as o3d
import torch
import utonia
from torch.utils.data import Dataset

from gold.datasets.registry import UPRIGHT
from gold.datasets.sequence import Sequence
from gold.geometry.rotations import mode_rotation
from gold.models.student import TEACHER_LEVEL_DIMS, set_serialization_shuffle

NUM_LEVELS = len(TEACHER_LEVEL_DIMS)
COORDINATE_SCALE = 0.2          # Utonia's outdoor setting: 0.2 x coordinates on a 0.01 grid = 5 cm voxels
NORMAL_RADIUS = 1.0             # meters, neighborhood of the normal estimate
NORMAL_MAX_NEIGHBORS = 30

_TRANSFORM = utonia.transform.default(COORDINATE_SCALE, apply_z_positive=False)


def normals_toward_sensor(xyz: np.ndarray) -> np.ndarray:
    """Unit normals float32 (N, 3) from local planes (Open3D), oriented toward the sensor at the origin."""
    cloud = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(xyz.astype(np.float64)))
    cloud.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(radius=NORMAL_RADIUS, max_nn=NORMAL_MAX_NEIGHBORS))
    cloud.orient_normals_towards_camera_location(np.zeros(3))
    return np.asarray(cloud.normals, dtype=np.float32)


def teacher_input(xyz: np.ndarray, seed: int | None = None) -> dict[str, torch.Tensor]:
    """Utonia's input for a scan given in the frame the teacher should see (upright for the targets).

    Returns CPU tensors: ``coord``, ``grid_coord``, ``color``, ``inverse`` (point -> level-0 voxel), ``offset``,
    ``feat`` (scaled coordinates, color, normal).
    """
    xyz = xyz.astype(np.float32)
    sample = {"coord": xyz, "color": np.zeros_like(xyz, dtype=np.float32), "normal": normals_toward_sensor(xyz)}
    if seed is not None:
        np.random.seed(seed)
    return _TRANSFORM(sample)


class TeacherScanFrames(Dataset):
    """Teacher input of every scan of a sequence under an evaluation mode (the "teacher + NetVLAD" ablation): scan
    ``i`` rotated by the mode's rotation, normals recomputed on the rotated scan, voxel representatives seeded by
    ``i``."""

    def __init__(self, sequence: Sequence, mode: str = UPRIGHT):
        self.sequence, self.mode = sequence, mode

    def __len__(self) -> int:
        return len(self.sequence)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        xyz = (self.sequence.scan(index) @ mode_rotation(self.mode, index).T).astype(np.float32)
        return teacher_input(xyz, seed=index)


@dataclass
class TeacherLevels:
    """The teacher's encoder features of one scan, level by level."""
    features: list[torch.Tensor]    # NUM_LEVELS tensors float32 (M_l, C_l), finest level first
    parents: list[torch.Tensor]     # NUM_LEVELS - 1 tensors (M_l,): voxel of level l -> its voxel of level l + 1
    inverse: torch.Tensor           # int64 (N,), CPU: point of the scan -> its voxel of level 0

    def concatenated(self) -> torch.Tensor:
        """Teacher features of the level-0 voxels: float32 (M_0, 1386), the levels concatenated finest first."""
        index = torch.arange(self.features[0].shape[0], device=self.features[0].device)
        parts = []
        for level, features in enumerate(self.features):
            parts.append(features[index])
            if level < NUM_LEVELS - 1:
                index = self.parents[level][index]
        return torch.cat(parts, dim=-1)


class Teacher:
    """Utonia, frozen, deterministic."""

    def __init__(self, checkpoint: Path | str | None = None, device: str = "cuda"):
        checkpoint = checkpoint or os.environ.get("GOLD_UTONIA_CKPT")
        if not checkpoint:
            raise ValueError("pass the path of Utonia's utonia.pth or set GOLD_UTONIA_CKPT")
        self.device = device
        self.model = utonia.load(str(checkpoint)).to(device).eval()
        set_serialization_shuffle(self.model, False)

    @torch.inference_mode()
    def levels(self, inputs: dict[str, torch.Tensor]) -> TeacherLevels:
        """Encoder features of every level for a ``teacher_input``."""
        point = self.model({key: (value.to(self.device, non_blocking=True) if isinstance(value, torch.Tensor)
                                  else value) for key, value in inputs.items()})
        features, parents = [point.feat], []
        while "pooling_parent" in point.keys():
            parents.append(point["pooling_inverse"])
            point = point["pooling_parent"]
            features.append(point.feat)
        if len(features) != NUM_LEVELS:
            raise RuntimeError(f"expected {NUM_LEVELS} encoder levels, got {len(features)}")
        return TeacherLevels(features[::-1], parents[::-1], inputs["inverse"])

    @torch.inference_mode()
    def voxel_features(self, inputs: dict[str, torch.Tensor]) -> torch.Tensor:
        """Teacher features of the level-0 voxels in float16 (M_0, 1386): the input of the teacher's NetVLAD head."""
        return self.levels(inputs).concatenated().half()

    @torch.inference_mode()
    def point_features(self, xyz: np.ndarray, seed: int | None = None) -> torch.Tensor:
        """Teacher feature of every point of a scan, float32 (N, 1386) on the device."""
        inputs = teacher_input(xyz, seed)
        voxel = self.levels(inputs).concatenated()
        return voxel.float()[inputs["inverse"].long().to(self.device)]
