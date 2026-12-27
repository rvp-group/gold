"""The student (Sec. III-A): LitePT-S on the orientation-free input features, 72 values per voxel.

During the distillation a projector maps the 72 values of a voxel to the teacher's 1386 target values (its
five encoder levels, concatenated). After training the projector only serves to compare student and teacher in the
teacher's feature space (Figs. 1 and 5); place recognition uses the 72-dimensional features of the frozen student.

Two properties of LitePT matter for repeatable outputs, and ``FrozenStudent`` takes care of both:

- LitePT permutes the order of its serialization curves on every forward pass, also in eval mode, with an unseeded
  generator; inference turns this permutation off (``set_serialization_shuffle``).
- spconv's bf16 kernels cannot be selected in eval mode, so the sparse-convolution modules stay flagged as training.
  The flag only selects kernels: these modules have no dropout and no batch normalization.
"""
import spconv.pytorch as spconv
import torch
from litept.model import LitePT
from torch import nn

from gold.features.invariant import IN_CHANNELS

FEATURE_DIM = 72
TEACHER_LEVEL_DIMS = (54, 108, 216, 432, 576)   # Utonia's encoder levels, finest first
TEACHER_DIM = sum(TEACHER_LEVEL_DIMS)            # 1386
PROJECTION_HIDDEN_DIM = 512


def set_serialization_shuffle(module: nn.Module, enabled: bool) -> None:
    """Turns the per-forward permutation of LitePT's (or Utonia's) serialization orders on or off."""
    for submodule in module.modules():
        if hasattr(submodule, "shuffle_orders"):
            submodule.shuffle_orders = enabled


class Student(nn.Module):
    """LitePT-S backbone (12.7 M parameters) and the projector of the distillation."""

    def __init__(self, in_channels: int = IN_CHANNELS):
        super().__init__()
        self.backbone = LitePT(in_channels=in_channels)
        self.projection = nn.Sequential(nn.Linear(FEATURE_DIM, PROJECTION_HIDDEN_DIM), nn.GELU(),
                                        nn.Linear(PROJECTION_HIDDEN_DIM, TEACHER_DIM))

    def forward(self, batch: dict, loss_index: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Features of every voxel of the batch, float (M, 72), and the projection of the voxels ``loss_index``
        into the teacher's space, (len(loss_index), 1386).

        ``batch`` holds ``coord``, ``grid_coord``, ``feat`` and ``offset`` of the concatenated scans.
        """
        point = self.backbone({key: batch[key] for key in ("coord", "grid_coord", "feat", "offset")})
        return point.feat, self.projection(point.feat[loss_index])


class FrozenStudent(nn.Module):
    """The trained student, frozen, as used after the distillation: by the head training and at inference.

    Eval mode except the sparse convolutions (see the module docstring), serialization shuffle off, parameters
    without gradients, forward in bf16 autocast. The projection is kept when the weights have one (``project``).
    """

    def __init__(self, backbone: LitePT, projection: nn.Module | None = None):
        super().__init__()
        self.backbone = backbone
        self.projection = projection
        for parameter in self.parameters():
            parameter.requires_grad_(False)
        set_serialization_shuffle(self.backbone, False)
        self.train()

    def train(self, mode: bool = True) -> "FrozenStudent":
        super().train(False)
        for module in self.backbone.modules():
            if isinstance(module, spconv.SparseModule):
                module.train(True)
        return self

    @torch.no_grad()
    def forward(self, batch: dict, chunk: int = 16) -> list[torch.Tensor]:
        """Student features of every scan of a batch (``gold.datasets.frames.batch_frames``, on the GPU).

        The backbone processes up to ``chunk`` scans per call. Returns one float32 (M_i, 72) tensor per scan, rows
        in the order of the scan's voxels.
        """
        sizes = batch["sizes"].tolist()
        features, start = [], 0
        for first in range(0, len(sizes), chunk):
            chunk_sizes = sizes[first:first + chunk]
            count = sum(chunk_sizes)
            part = {key: batch[key][start:start + count] for key in ("coord", "grid_coord", "feat")}
            part["offset"] = torch.cumsum(torch.tensor(chunk_sizes, device=batch["feat"].device), 0)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                output = self.backbone(part).feat.float()
            features += list(output.split(chunk_sizes))
            start += count
        return features

    @torch.no_grad()
    def project(self, features: torch.Tensor) -> torch.Tensor:
        """Student features (M, 72) -> their projection into the teacher's space (M, 1386), in float32."""
        if self.projection is None:
            raise ValueError("these weights have no projector")
        return self.projection(features)
