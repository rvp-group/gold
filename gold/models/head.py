"""The global-descriptor head (Sec. III-B): an MLP and a NetVLAD layer on the frozen student's voxel features.

The MLP maps each voxel feature to a 256-dimensional vector; normalized, it is the plain local feature of the
voxel's point, which the second list and the shell-context descriptors also use. NetVLAD aggregates the MLP outputs
of a scan as they are, before that normalization, over 64 clusters (soft assignment, residuals to the cluster
centroids, intra-normalization) and projects the result to the 256-dimensional global descriptor. The same head on
the teacher's 1386-dimensional features is the "teacher + NetVLAD" ablation.

Inference runs the head in bf16 autocast, as in training.
"""
import torch
import torch.nn.functional as F
from torch import nn

from gold.models.student import FEATURE_DIM


class NetVLADHead(nn.Module):
    def __init__(self, input_dim: int = FEATURE_DIM, mlp_dim: int = 256, clusters: int = 64,
                 descriptor_dim: int = 256):
        super().__init__()
        self.clusters = clusters
        self.mlp = nn.Sequential(nn.Linear(input_dim, mlp_dim), nn.ReLU(), nn.Linear(mlp_dim, mlp_dim))
        self.assignment = nn.Linear(mlp_dim, clusters)
        self.centroids = nn.Parameter(torch.randn(clusters, mlp_dim) * 0.01)
        self.projection = nn.Linear(clusters * mlp_dim, descriptor_dim)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        """Voxel features of one scan (N, input_dim) -> its global descriptor (descriptor_dim,), not normalized."""
        x = self.mlp(features)
        assignment = F.softmax(self.assignment(x), dim=1)                                     # (N, clusters)
        # Residual sums without the (N, clusters, dim) tensor: sum_n a_nk x_n - (sum_n a_nk) c_k.
        vlad = assignment.t() @ x - assignment.sum(0).unsqueeze(1) * self.centroids
        vlad = F.normalize(vlad, dim=1)
        return self.projection(F.normalize(vlad.flatten(), dim=0))


def global_descriptors(head: NetVLADHead, voxel_features: list[torch.Tensor]) -> torch.Tensor:
    """Unit global descriptors (B, descriptor_dim), float32, of the B scans whose voxel features are given.

    Gradients flow through the head when enabled (head training); wrap inference in ``torch.no_grad``.
    """
    with torch.autocast("cuda", dtype=torch.bfloat16):
        descriptors = torch.stack([head(features) for features in voxel_features])
    return F.normalize(descriptors.float(), dim=-1)


def plain_local_features(head: NetVLADHead, voxel_features: torch.Tensor) -> torch.Tensor:
    """Plain local features of voxels: the head's MLP output, normalized; (M, input_dim) -> float32 (M, mlp_dim)."""
    with torch.autocast("cuda", dtype=torch.bfloat16):
        return F.normalize(head.mlp(voxel_features).float(), dim=-1)
