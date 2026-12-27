"""The verifier (Sec. III-D): registers a query to each candidate of its shortlist and scores the registration.

For every candidate, batched over chunks of candidates on the GPU:

1. **Mutual matches.** The local descriptors of the query keypoints and of the candidate keypoints are matched by
   k-mutual nearest neighbors (k = 2): a pair is kept when each descriptor is among the two most similar (dot
   product) of the other. Fewer than four matches: the candidate is not registered (scores 0, -1).
2. **Spectral consistency.** For matches i and j with query keypoints p and candidate keypoints q,
   M_ij = [1 - ((|p_i - p_j| - |q_i - q_j|) / sigma)^2]_+ with sigma = 0.5 m (zero diagonal). Twenty power iterations
   give the leading eigenvector v; lambda = v^T M v is a soft count of the largest set of mutually consistent matches.
3. **Pose.** Weighted Kabsch on the 50 matches with the largest entries of v (weights v), refined by three ICP
   iterations on 1500 random query points; the overlap of the aligned clouds at 0.3 m (``registration``).
4. **Free space.** The free-space consistency vis of the registration (``free_space``).

Candidates are ranked by lambda * overlap * vis^2 (``gold.evaluation.ranking``). The paper registers one
hypothesis per candidate (steps 2 to 4 once). With ``VerifierConfig.hypotheses`` above 1, the matches within 1 m of
a hypothesis' pose are removed and the next consistent set is registered; the hypothesis with the largest
overlap * vis is kept.
"""
from dataclasses import dataclass, field

import torch

from gold.verification.free_space import free_space_consistency
from gold.verification.registration import RegistrationConfig, refine_and_overlap, weighted_kabsch


@dataclass(frozen=True)
class VerifierConfig:
    mutual_neighbors: int = 2       # k of the k-mutual nearest neighbors
    sigma: float = 0.5              # tolerance of the pairwise distances (meters)
    power_iterations: int = 20
    pose_matches: int = 50          # matches with the largest eigenvector entries used by the Kabsch solution
    min_matches: int = 4            # fewer mutual matches: not registered
    hypotheses: int = 1             # registration hypotheses per candidate (1 in every run of the paper)
    hypothesis_radius: float = 1.0  # matches within this distance of a hypothesis' pose are removed (meters)
    chunk: int = 10                 # candidates verified together
    registration: RegistrationConfig = field(default_factory=RegistrationConfig)


@dataclass
class VerifierScores:
    """Scores of k candidates (GPU tensors): spectral lambda, overlap, number of mutual matches, norm of the
    registered translation (-1 if not registered), free-space consistency vis (-1 if not registered), and the pose
    R (k, 3, 3), t (k, 3) mapping query points into the candidate's frame (NaN if not registered)."""

    spectral: torch.Tensor
    overlap: torch.Tensor
    num_matches: torch.Tensor
    translation: torch.Tensor
    visibility: torch.Tensor
    rotation: torch.Tensor
    offset: torch.Tensor


@torch.no_grad()
def verify(query, database, candidates: torch.Tensor, config: VerifierConfig = VerifierConfig()) -> VerifierScores:
    """Verifies the candidates (int64 (k,) indices into ``database``) of one query.

    query: a ``ScanRepresentation`` (``keypoints``, ``local_descriptors``, ``cloud``, ``range_image``); database: a
    ``Map`` (padded ``keypoints``, ``local_descriptors``, ``clouds``, ``range_images`` and their counts).
    """
    xq = query.keypoints
    fq = query.local_descriptors.float()
    query_cloud = query.cloud
    count = len(candidates)
    device = xq.device
    spectral = torch.zeros(count, device=device)
    overlap = torch.zeros(count, device=device)
    num_matches = torch.zeros(count, dtype=torch.long, device=device)
    translation = torch.full((count,), -1.0, device=device)
    visibility = torch.full((count,), -1.0, device=device)
    rotation = torch.full((count, 3, 3), float("nan"), device=device)
    offset = torch.full((count, 3), float("nan"), device=device)
    num_query = len(xq)
    query_range = torch.arange(num_query, device=device)
    for start in range(0, count, config.chunk):
        chunk = candidates[start:start + config.chunk]
        k = len(chunk)
        keypoint_counts = database.keypoint_counts[chunk]
        width = int(keypoint_counts.max())
        xd = database.keypoints[chunk, :width]
        fd = database.local_descriptors[chunk, :width].float()
        real = torch.arange(width, device=device)[None] < keypoint_counts[:, None]

        # 1. k-mutual nearest neighbors in descriptor space
        similarity = torch.einsum("nd,kmd->knm", fq, fd).masked_fill(~real[:, None, :], float("-inf"))
        neighbors = min(config.mutual_neighbors, width, num_query)
        forward = similarity.topk(neighbors, dim=2).indices                       # (k, nq, neighbors)
        backward = similarity.topk(neighbors, dim=1).indices                      # (k, neighbors, width)
        query_side = query_range[None, :, None].expand(k, num_query, neighbors).reshape(k, -1)
        candidate_side = forward.reshape(k, -1)
        returned = torch.gather(backward, 2, candidate_side[:, None, :].expand(-1, neighbors, -1))
        mutual = (returned == query_side[:, None, :]).any(1) & torch.gather(real, 1, candidate_side)
        matches = mutual.sum(1)
        num_matches[start:start + k] = matches
        most = int(matches.max())
        if most < config.min_matches:
            continue
        order = torch.argsort((~mutual).to(torch.uint8), dim=1, stable=True)[:, :most]
        is_match = torch.arange(most, device=device)[None] < matches[:, None]
        p = xq[torch.gather(query_side, 1, order)]
        q = torch.gather(xd, 1, torch.gather(candidate_side, 1, order)[..., None].expand(-1, -1, 3))

        # 2. pairwise consistency of the matches
        consistency = (1 - ((torch.cdist(p, p) - torch.cdist(q, q)) / config.sigma) ** 2).clamp(min=0)
        consistency.diagonal(dim1=1, dim2=2).zero_()
        cloud_counts = database.cloud_counts[chunk]
        cloud_width = int(cloud_counts.max())
        clouds = database.clouds[chunk, :cloud_width]
        cloud_valid = torch.arange(cloud_width, device=device)[None] < cloud_counts[:, None]

        # 3.-4. registration hypotheses, the best overlap * vis kept
        alive = is_match.clone()
        best_key = torch.full((k,), -1.0, device=device)
        best_spectral, best_overlap, best_translation, best_visibility = (torch.zeros(k, device=device)
                                                                          for _ in range(4))
        best_R = torch.eye(3, device=device).expand(k, 3, 3).clone()
        best_t = torch.zeros(k, 3, device=device)
        for hypothesis in range(config.hypotheses):
            num_alive = alive.sum(1)
            if int(num_alive.max()) < config.min_matches:
                break
            M = consistency * (alive[:, :, None] & alive[:, None, :])
            v = alive.float() / num_alive.clamp(min=1).float().sqrt()[:, None]
            for _ in range(config.power_iterations):
                v = torch.bmm(M, v[..., None]).squeeze(-1)
                v = v / v.norm(dim=1, keepdim=True).clamp(min=1e-12)
            eigenvalue = (v * torch.bmm(M, v[..., None]).squeeze(-1)).sum(1)
            top_entries, top = v.masked_fill(~alive, -1.0).topk(min(config.pose_matches, most), dim=1)
            weights = torch.where(top_entries >= 0, top_entries.clamp(min=1e-6), torch.zeros_like(top_entries))
            gather3 = top[..., None].expand(-1, -1, 3)
            R0, t0 = weighted_kabsch(p.gather(1, gather3), q.gather(1, gather3), weights)
            overlap_k, R_k, t_k = refine_and_overlap(query_cloud, clouds, cloud_valid, R0, t0, config.registration)
            visibility_k = free_space_consistency(query_cloud, clouds, cloud_valid, query.range_image,
                                                  database.range_images[chunk], R_k, t_k)
            key = torch.where(num_alive >= config.min_matches, overlap_k * visibility_k,
                              torch.full_like(overlap_k, -1.0))
            better = key > best_key
            best_key = torch.where(better, key, best_key)
            best_spectral = torch.where(better, eigenvalue, best_spectral)
            best_overlap = torch.where(better, overlap_k, best_overlap)
            best_translation = torch.where(better, t_k.norm(dim=1), best_translation)
            best_visibility = torch.where(better, visibility_k, best_visibility)
            best_R = torch.where(better[:, None, None], R_k, best_R)
            best_t = torch.where(better[:, None], t_k, best_t)
            if hypothesis < config.hypotheses - 1:
                residual = (p @ R0.transpose(1, 2) + t0[:, None] - q).norm(dim=2)
                alive = alive & (residual > config.hypothesis_radius)
        registered = matches >= config.min_matches
        spectral[start:start + k] = torch.where(registered, best_spectral, 0.0)
        overlap[start:start + k] = torch.where(registered, best_overlap, 0.0)
        translation[start:start + k] = torch.where(registered, best_translation, -1.0)
        visibility[start:start + k] = torch.where(registered, best_visibility, -1.0)
        rotation[start:start + k] = torch.where(registered[:, None, None], best_R, rotation[start:start + k])
        offset[start:start + k] = torch.where(registered[:, None], best_t, offset[start:start + k])
    return VerifierScores(spectral, overlap, num_matches, translation, visibility, rotation, offset)
