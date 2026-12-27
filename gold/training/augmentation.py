"""Random sensor masks of the distillation (Sec. III-A, "Distillation").

A KITTI scan (Velodyne HDL-64E) is made to look like the scan of another sensor by removing points in the upright
frame, before the random rotation: beams are subsampled, the maximum range is reduced, the vertical field of view is
narrowed, points are dropped at random, and an azimuth sector is occluded (for instance by a handheld operator). Each
of the five masks is applied with its own probability. The kept points keep their index in the scan, so their
teacher targets, computed on the full upright scan, stay valid.
"""
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class SensorMask:
    """The random sensor mask. Angles in degrees, distances in meters; the beams of the scan are recovered by
    binning the elevation of the points between its 0.5 and 99.5 percentiles into ``beams`` rings."""
    beam_probability: float = 0.5           # subsample the beams ...
    beam_stride_probability: float = 0.6    # ... keeping every k-th ring (otherwise a random subset of the rings)
    beam_strides: tuple = (2, 3, 4)
    beam_subset: tuple = (0.3, 0.8)         # share of the rings kept by a random subset
    beams: int = 64
    range_probability: float = 0.5          # reduce the maximum range
    max_range: tuple = (25.0, 80.0)
    band_probability: float = 0.3           # narrow the vertical field of view
    band_bottom: tuple = (-25.0, -12.0)
    band_top: tuple = (-6.0, 3.0)
    density_probability: float = 0.5        # drop points at random
    density: tuple = (0.35, 1.0)            # share of the points kept
    sector_probability: float = 0.3         # occlude an azimuth sector
    sector_width: tuple = (20.0, 90.0)
    min_points: int = 20000                 # a mask that keeps fewer points is not applied

    def __call__(self, xyz: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        """Boolean mask of the kept points of an upright scan ``xyz`` (N, 3), drawn from ``rng``."""
        distance = np.linalg.norm(xyz, axis=1)
        elevation = np.degrees(np.arcsin(np.clip(xyz[:, 2] / np.maximum(distance, 1e-6), -1, 1)))
        keep = np.ones(len(xyz), bool)
        if rng.random() < self.beam_probability:
            low, high = np.percentile(elevation, [0.5, 99.5])
            ring = np.clip(((elevation - low) / max(high - low, 1e-6) * self.beams).astype(int), 0, self.beams - 1)
            if rng.random() < self.beam_stride_probability:
                stride = int(rng.choice(self.beam_strides))
                keep &= (ring % stride) == rng.integers(stride)
            else:
                kept_count = int(rng.uniform(*self.beam_subset) * self.beams)
                kept_rings = rng.choice(self.beams, size=kept_count, replace=False)
                keep &= np.isin(ring, kept_rings)
        if rng.random() < self.range_probability:
            keep &= distance < rng.uniform(*self.max_range)
        if rng.random() < self.band_probability:
            keep &= (elevation > rng.uniform(*self.band_bottom)) & (elevation < rng.uniform(*self.band_top))
        if rng.random() < self.density_probability:
            keep &= rng.random(len(xyz)) < rng.uniform(*self.density)
        if rng.random() < self.sector_probability:
            azimuth = np.degrees(np.arctan2(xyz[:, 1], xyz[:, 0]))
            center, width = rng.uniform(-180, 180), rng.uniform(*self.sector_width)
            keep &= np.abs((azimuth - center + 180) % 360 - 180) > width / 2
        if keep.sum() < self.min_points:
            return np.ones(len(xyz), bool)
        return keep
