"""Keypoints and their shell-context descriptors (Sec. III-B, Eq. 2).

A point's own feature is ambiguous where structure repeats; the arrangement of the features around it is not. The
plain local features of a scan (the head's MLP output, normalized) are averaged within 0.5 m cells and normalized,
giving each occupied cell a centroid and a unit feature. Keypoints are one point per 1 m cell, at most 2000 per scan.
For a keypoint and the six shells with outer radii 1, 2, 4, 8, 16 and 32 m, the shell mean is the normalized sum of
the unit features of the cells whose centroid lies in the shell (zero for an empty shell). Each shell mean is centered
and projected on the 32 principal axes of its shell (fitted on KITTI 03-10, ``tools/fit_shell_pca.py``), the
projection normalized and zeroed for an empty shell, and the six projections concatenated and normalized: a
192-dimensional descriptor that uses distances only, with no reference frame.
"""
from dataclasses import dataclass

import torch
import torch.nn.functional as F

from gold.retrieval.cells import grid_cells, random_subset


@dataclass(frozen=True)
class KeypointConfig:
    cell_size: float = 1.0       # one keypoint per cell of this size (meters)
    max_keypoints: int = 2000    # random subset beyond this, seeded with the scan index


@dataclass(frozen=True)
class ShellConfig:
    """Shells of the descriptor; the shell PCA of a student is fitted for these values and stores them."""

    radii: tuple = (1.0, 2.0, 4.0, 8.0, 16.0, 32.0)   # outer radius of each shell (meters); the first starts at 0
    cell_size: float = 0.5                             # cells whose mean feature the shells pool (meters)
    dimensions: int = 32                               # principal axes kept per shell


def select_keypoints(coord: torch.Tensor, scan_index: int, config: KeypointConfig = KeypointConfig()) -> torch.Tensor:
    """Indices (into ``coord``) of the keypoints of a scan: the first voxel of every occupied 1 m cell, at most 2000
    (a random subset seeded with the scan index)."""
    first, _ = grid_cells(coord, config.cell_size)
    if len(first) > config.max_keypoints:
        first = first[random_subset(len(first), config.max_keypoints, scan_index, first.device)]
    return first


def cell_carriers(coord: torch.Tensor, plain_features: torch.Tensor, cell_size: float) -> tuple[torch.Tensor,
                                                                                                torch.Tensor]:
    """Centroid float32 (C, 3) and unit mean plain feature float32 (C, D) of every occupied cell of ``cell_size``."""
    first, inverse = grid_cells(coord, cell_size)
    count = torch.bincount(inverse, minlength=len(first)).float()
    centroids = torch.zeros(len(first), 3, device=coord.device).index_add_(0, inverse, coord) / count[:, None]
    features = F.normalize(torch.zeros(len(first), plain_features.shape[1], device=coord.device)
                           .index_add_(0, inverse, plain_features.float()), dim=-1)
    return centroids, features


def shell_means(keypoints: torch.Tensor, centroids: torch.Tensor, features: torch.Tensor, radii: tuple,
                chunk: int = 256) -> tuple[torch.Tensor, torch.Tensor]:
    """Shell means of every keypoint: float32 (K, S, D), unit rows or zero for an empty shell, and the number of cells
    in each shell, float32 (K, S). Shell s holds the cells whose centroid is at a distance in [r_{s-1}, r_s).

    The sums run in bf16 matrix products, ``chunk`` keypoints at a time.
    """
    means, counts = [], []
    features = features.to(torch.bfloat16)
    for start in range(0, len(keypoints), chunk):
        distance = torch.cdist(keypoints[start:start + chunk], centroids)
        sums, sizes, inner = [], [], 0.0
        for radius in radii:
            inside = ((distance >= inner) & (distance < radius)).to(torch.bfloat16)
            sums.append(inside @ features)
            sizes.append(inside.float().sum(1))
            inner = radius
        means.append(torch.stack(sums, 1).float())
        counts.append(torch.stack(sizes, 1))
    return F.normalize(torch.cat(means), dim=-1), torch.cat(counts)


def project_shells(means: torch.Tensor, counts: torch.Tensor, pca: dict[str, torch.Tensor]) -> torch.Tensor:
    """Shell-context descriptors float32 (K, S * P) from shell means (K, S, D) and their cell counts (K, S).

    ``pca``: ``mean`` (S, D) and ``axes`` (S, D, P), the principal axes of each shell as columns
    (``gold.models.load_shell_pca``).
    """
    shells = means.shape[1]
    projected = torch.einsum("ksd,sde->kse", means - pca["mean"][:shells], pca["axes"][:shells])
    projected = F.normalize(projected, dim=-1) * (counts > 0)[..., None]
    return F.normalize(projected.reshape(len(projected), -1), dim=-1)


def shell_context_descriptors(coord: torch.Tensor, plain_features: torch.Tensor, keypoints: torch.Tensor,
                              pca: dict[str, torch.Tensor], config: ShellConfig = ShellConfig()) -> torch.Tensor:
    """Shell-context descriptors float32 (K, 192) of the keypoints ``coord[keypoints]`` of a scan.

    coord: voxel coordinates float32 (M, 3) in the scan's frame; plain_features: unit plain local features of the
    same voxels, float32 (M, 256) (``gold.models.plain_local_features``); keypoints: voxel indices (K,).
    """
    centroids, features = cell_carriers(coord, plain_features, config.cell_size)
    means, counts = shell_means(coord[keypoints], centroids, features, config.radii)
    return project_shells(means, counts, pca)
