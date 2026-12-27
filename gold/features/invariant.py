"""Orientation-free input features of the student (Sec. III-A).

Per point: the log-range from the sensor and six eigen-features of the covariance of its 16 nearest neighbors.
Range and covariance eigenvalues do not change when the scan is rotated about the sensor origin, so the input
carries no orientation; no normal, height or intensity is used.

The neighbor search runs on the CPU (SciPy's k-d tree, multi-threaded; the result does not depend on the number
of threads); gathering, covariances, eigenvalues and the feature formulas run on the GPU. Covariances and features
are computed in float32, the eigenvalues in float64.
"""
import numpy as np
import torch
from scipy.spatial import cKDTree

NEIGHBORS = 16
NUM_FEATURES = 7
# The model input appends a constant channel to the seven features: the bf16 implicit-GEMM kernels of spconv, used
# by the student's first sparse convolution, need an even number of input channels.
IN_CHANNELS = NUM_FEATURES + 1
EIGENVALUE_FLOOR = 1e-9


def invariant_features(xyz: np.ndarray, neighbors: int = NEIGHBORS, workers: int = 8,
                       device: str = "cuda") -> torch.Tensor:
    """The seven input features of every point of a scan.

    Args:
        xyz: float32 (N, 3) points in the sensor frame (any orientation).
        neighbors: size of the neighborhood of the covariance.
        workers: threads of the k-d tree query.
        device: where the covariances and eigenvalues are computed.

    Returns:
        float32 (N, 7) tensor on ``device``, columns: log(1 + range) / 4, linearity (l1 - l2) / l1, planarity
        (l2 - l3) / l1, scattering l3 / l1, change of curvature l3 / (l1 + l2 + l3), log-anisotropy log(l1 / l3) / 10
        and log-scale log(l1 + l2 + l3) / 10 + 0.5, with l1 >= l2 >= l3 the covariance eigenvalues (floored at 1e-9).
    """
    _, neighbor_index = cKDTree(xyz).query(xyz, k=neighbors, workers=workers)
    x = torch.from_numpy(np.ascontiguousarray(xyz)).to(device, non_blocking=True)
    index = torch.from_numpy(neighbor_index).to(device, non_blocking=True)
    neighborhood = x[index]                                                         # (N, k, 3)
    centered = neighborhood - neighborhood.mean(1, keepdim=True)
    covariance = torch.einsum("nki,nkj->nij", centered, centered) / neighbors
    eigenvalues = torch.linalg.eigvalsh(covariance.double()).to(x.dtype).flip(-1).clamp(min=EIGENVALUE_FLOOR)
    l1, l2, l3 = eigenvalues.unbind(-1)
    total = l1 + l2 + l3
    distance = torch.linalg.vector_norm(x, dim=1)
    features = torch.stack([torch.log1p(distance) / 4.0, (l1 - l2) / l1, (l2 - l3) / l1, l3 / l1, l3 / total,
                            torch.log(l1 / l3) / 10.0, torch.log(total) / 10.0 + 0.5], 1)
    return features.float()


def model_input(features: np.ndarray) -> np.ndarray:
    """(N, 7) input features, any float dtype -> float32 (N, 8) input of the student (constant channel appended)."""
    features = features.astype(np.float32)
    return np.concatenate([features, np.ones((len(features), 1), np.float32)], 1)
