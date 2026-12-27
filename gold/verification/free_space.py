"""Free-space consistency of a registration (Sec. III-D).

Every scan keeps a range image in its own sensor frame: the minimum range of its voxels in bins of 1 degree of
azimuth by 2 degrees of elevation. After registration, the points of each scan are looked up in the range image of
the other scan, in that scan's frame. A point is consistent when its range is within d = 0.5 m + 0.02 r of the
image's, and a violation when it lies more than d in front of it, in space the other sensor saw through. The
free-space consistency vis is consistent / (consistent + violations), averaged over the two directions. The range
images are read in each sensor's own frame, so the test does not depend on the orientation of either scan.
"""
import math

import torch

AZIMUTH_BINS, ELEVATION_BINS = 360, 90
TOLERANCE, TOLERANCE_PER_METER = 0.5, 0.02     # d = 0.5 m + 0.02 r


def range_image_bins(xyz: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Range and flat (azimuth, elevation) bin index of points (..., 3) in a sensor frame."""
    distance = xyz.norm(dim=-1)
    azimuth = torch.atan2(xyz[..., 1], xyz[..., 0])
    elevation = torch.asin((xyz[..., 2] / distance.clamp(min=1e-6)).clamp(-1, 1))
    azimuth_bin = ((azimuth + math.pi) / (2 * math.pi) * AZIMUTH_BINS).long().clamp(0, AZIMUTH_BINS - 1)
    elevation_bin = ((elevation + math.pi / 2) / math.pi * ELEVATION_BINS).long().clamp(0, ELEVATION_BINS - 1)
    return distance, azimuth_bin * ELEVATION_BINS + elevation_bin


def range_image(coord: torch.Tensor) -> torch.Tensor:
    """Minimum range per bin of a scan's voxels ``coord`` (M, 3) in its own frame, float32 (AZIMUTH_BINS *
    ELEVATION_BINS,); infinity for an empty bin."""
    distance, index = range_image_bins(coord)
    image = torch.full((AZIMUTH_BINS * ELEVATION_BINS,), float("inf"), device=coord.device)
    return image.scatter_reduce_(0, index, distance, reduce="amin")


def free_space_consistency(query_cloud: torch.Tensor, clouds: torch.Tensor, valid: torch.Tensor,
                           query_image: torch.Tensor, images: torch.Tensor, R: torch.Tensor,
                           t: torch.Tensor) -> torch.Tensor:
    """vis (k,) of k registrations of the query to its candidates.

    query_cloud (m, 3); clouds (k, M, 3) padded, valid (k, M); query_image (B,) and images (k, B) float16 range
    images; R (k, 3, 3), t (k, 3) map query points into each candidate's frame.
    """
    moved = query_cloud[None] @ R.transpose(1, 2) + t[:, None]
    distance, index = range_image_bins(moved)
    seen = torch.gather(images.float(), 1, index)
    known = torch.isfinite(seen)
    tolerance = TOLERANCE + TOLERANCE_PER_METER * distance
    consistent = (known & ((distance - seen).abs() < tolerance)).sum(1)
    violations = (known & (distance < seen - tolerance)).sum(1)
    back = (clouds - t[:, None]) @ R
    back_distance, back_index = range_image_bins(back)
    back_seen = query_image.float()[back_index]
    back_known = torch.isfinite(back_seen) & valid
    back_tolerance = TOLERANCE + TOLERANCE_PER_METER * back_distance
    back_consistent = (back_known & ((back_distance - back_seen).abs() < back_tolerance)).sum(1)
    back_violations = (back_known & (back_distance < back_seen - back_tolerance)).sum(1)
    return 0.5 * (consistent / (consistent + violations).clamp(min=1) +
                  back_consistent / (back_consistent + back_violations).clamp(min=1))
