"""Cubic cells over the voxels of a scan, and seeded random subsets.

Every sampling of a scan in GOLD goes through a grid aligned with the axes of the frame the scan is given in: one
keypoint per 1 m cell, the 0.5 m cells whose mean plain feature the shell-context descriptors pool, the 0.3 m cells
of the cloud the verifier registers. A rotation of the scan resamples these grids, as a shift would (Sec. III-B).

When a scan has more cells than a stage keeps, a random subset is drawn with a generator seeded by the scan index,
so that a scan is always sampled the same way.
"""
import torch
import torch.nn.functional as F


def grid_cells(xyz: torch.Tensor, cell_size: float) -> tuple[torch.Tensor, torch.Tensor]:
    """Occupied cells of a grid of ``cell_size`` meters over the points ``xyz`` float32 (N, 3).

    Returns ``(first, inverse)``: for every occupied cell, in the order of its integer key, the lowest index of a point
    inside it (int64 (C,)), and for every point the index of its cell (int64 (N,)).
    """
    cell = torch.floor(xyz / cell_size).long()
    cell = cell - cell.min(0).values
    key = (cell[:, 0] * 100003 + cell[:, 1]) * 100019 + cell[:, 2]
    _, inverse = torch.unique(key, return_inverse=True)
    first = torch.full((int(inverse.max()) + 1,), len(key), device=key.device, dtype=torch.long)
    first.scatter_reduce_(0, inverse, torch.arange(len(key), device=key.device), reduce="amin")
    return first, inverse


def cell_means(features: torch.Tensor, inverse: torch.Tensor, num_cells: int) -> torch.Tensor:
    """Normalized sum of the features (N, D) of the points of each cell -> float32 (num_cells, D), unit rows."""
    sums = torch.zeros(num_cells, features.shape[1], device=features.device).index_add_(0, inverse, features)
    return F.normalize(sums, dim=-1)


def random_subset(count: int, size: int, seed: int, device: torch.device | str) -> torch.Tensor:
    """The first ``size`` entries of a random permutation of ``range(count)``, drawn on the CPU from a generator seeded
    with ``seed`` (int64 indices on ``device``). With ``size >= count`` it is a random order of all items."""
    generator = torch.Generator(device="cpu").manual_seed(seed)
    return torch.randperm(count, generator=generator)[:size].to(device)
