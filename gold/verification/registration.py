"""Registration of a query to its candidates and the overlap of the aligned clouds (Sec. III-D).

The relative pose comes from a weighted Kabsch solution on the best mutual matches, refined by point-to-point ICP on
a random subset of the query's downsampled cloud. The overlap is the fraction of points with a neighbor within 0.3 m
in the other aligned cloud, each direction restricted to the other scan's reach, averaged over the two directions.

Everything is batched over k candidates: a pose maps query points into a candidate's frame, ``y = x R^T + t``.
Candidate clouds are padded with points far away (``FAR``), which are never a nearest neighbor.
"""
from dataclasses import dataclass

import torch

FAR = 1.0e4   # coordinate of the padding points of the candidate clouds (meters)


@dataclass(frozen=True)
class RegistrationConfig:
    icp_iterations: int = 3      # ICP iterations after the Kabsch solution
    icp_points: int = 1500       # query points used by ICP (the first of the cloud, stored in random order)
    overlap_distance: float = 0.3  # a point overlaps when the other cloud has a point within this distance (meters)
    icp_reach: float = 1.0       # inlier distance of the first ICP iteration, halved at each iteration but never
                                 # below 2 x overlap_distance: 1.0, 0.6 and 0.6 m in the three iterations
    min_icp_inliers: int = 10    # a candidate stops at its first iteration with fewer inliers (pose kept)


def weighted_kabsch(source: torch.Tensor, target: torch.Tensor, weights: torch.Tensor) -> tuple[torch.Tensor,
                                                                                                 torch.Tensor]:
    """Batched weighted Kabsch: source, target (k, n, 3), weights (k, n) -> R (k, 3, 3), t (k, 3) with
    R source + t ~ target, minimizing the weighted squared residuals (proper rotations only)."""
    weights = weights / weights.sum(1, keepdim=True).clamp(min=1e-9)
    source_center = (weights[..., None] * source).sum(1)
    target_center = (weights[..., None] * target).sum(1)
    covariance = ((source - source_center[:, None]) * weights[..., None]).transpose(1, 2) @ \
        (target - target_center[:, None])
    U, _, Vt = torch.linalg.svd(covariance)
    sign = torch.sign(torch.det(Vt.transpose(1, 2) @ U.transpose(1, 2)))
    correction = torch.diag_embed(torch.stack([torch.ones_like(sign), torch.ones_like(sign), sign], 1))
    R = Vt.transpose(1, 2) @ correction @ U.transpose(1, 2)
    return R, target_center - (R @ source_center[..., None]).squeeze(-1)


def refine_and_overlap(query_cloud: torch.Tensor, clouds: torch.Tensor, valid: torch.Tensor, R: torch.Tensor,
                       t: torch.Tensor, config: RegistrationConfig = RegistrationConfig()) -> tuple[torch.Tensor,
                                                                                                    torch.Tensor,
                                                                                                    torch.Tensor]:
    """ICP refinement of k poses and the overlap of the aligned clouds.

    query_cloud: (m, 3); clouds: the candidates' clouds (k, M, 3) padded with ``FAR``; valid: their real points
    (k, M); R (k, 3, 3), t (k, 3): initial poses. Returns (overlap (k,), R, t).
    """
    k = clouds.shape[0]
    query_reach = query_cloud.norm(dim=1).max()
    candidate_reach = clouds.norm(dim=2).masked_fill(~valid, 0).max(1).values
    sources = query_cloud[:config.icp_points][None].expand(k, -1, -1)
    active = torch.ones(k, dtype=torch.bool, device=query_cloud.device)
    for iteration in range(config.icp_iterations):
        moved = sources @ R.transpose(1, 2) + t[:, None]
        distance, nearest = torch.cdist(moved, clouds).min(2)
        inliers = distance < max(config.icp_reach * (0.5 ** iteration), 2 * config.overlap_distance)
        active = active & (inliers.sum(1) >= config.min_icp_inliers)
        if not bool(active.any()):
            break
        R_new, t_new = weighted_kabsch(sources, torch.gather(clouds, 1, nearest[..., None].expand(-1, -1, 3)),
                                       inliers.float())
        R = torch.where(active[:, None, None], R_new, R)
        t = torch.where(active[:, None], t_new, t)
    moved = query_cloud[None].expand(k, -1, -1) @ R.transpose(1, 2) + t[:, None]
    distance = torch.cdist(moved, clouds)
    query_inside = moved.norm(dim=2) < candidate_reach[:, None]
    candidate_inside = ((clouds - t[:, None]) @ R).norm(dim=2) < query_reach
    candidate_inside = candidate_inside & valid
    query_share = ((distance.min(2).values < config.overlap_distance) & query_inside).sum(1).float() / \
        query_inside.sum(1).clamp(min=1)
    candidate_share = ((distance.min(1).values < config.overlap_distance) & candidate_inside).sum(1).float() / \
        candidate_inside.sum(1).clamp(min=1)
    overlap = (torch.where(query_inside.any(1), query_share, 0.0) +
               torch.where(candidate_inside.any(1), candidate_share, 0.0)) / 2
    return overlap, R, t
