"""Geometry of single scans.

- ``gold.geometry.rotations``: the tilts of the evaluation and the random rotations of training (NumPy only);
- ``gold.geometry.voxel_grid``: the 5 cm voxelization of the student and the teacher (imports Utonia).
"""
from gold.geometry.rotations import MODE_TILT_DEGREES, mode_rotation, random_rotation, tilt_rotation

__all__ = ["MODE_TILT_DEGREES", "mode_rotation", "random_rotation", "tilt_rotation"]
