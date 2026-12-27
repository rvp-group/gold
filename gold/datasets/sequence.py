"""Reader of one prepared sequence: single raw scans in the sensor frame and ground-truth poses.

Prepared layout, written by the ``tools/prepare_*.py`` scripts (KITTI keeps the layout of its odometry benchmark):

    <data root>/<dataset>/<sequence>/scans/frame_000000.npy    float32 (N, 3), sensor frame
    <data root>/<dataset>/<sequence>/poses.npy                 float64 (n, 4, 4), world <- sensor

    <data root>/kitti/sequences/<XX>/velodyne/000000.bin       float32 (N, 4)
    <data root>/kitti/sequences/<XX>/calib.txt
    <data root>/kitti/poses/<XX>.txt

Added by ``tools/prepare_kitti.py``: the loops of 00 (``kitti/loop_gt/``) and, for the training only, the SemanticKITTI
poses (``kitti/sequences/<XX>/poses.txt``) and the OverlapNet training pairs (``kitti/overlapnet/``), read by the
``kitti_*`` functions below.
"""
from pathlib import Path

import numpy as np

from gold.datasets.prepare.common import fused_product
from gold.paths import data_root


class Sequence:
    def __init__(self, dataset: str, name: str, root: Path | None = None):
        self.dataset, self.name = dataset, name
        base = Path(root) if root is not None else data_root()
        self.is_kitti = dataset == "kitti"
        if self.is_kitti:
            self.directory = base / "kitti" / "sequences" / name
            self._scans = self.directory / "velodyne"
            self._count = len(list(self._scans.glob("*.bin")))
        else:
            self.directory = base / dataset / name
            self._scans = self.directory / "scans"
            self._count = len(list(self._scans.glob("frame_*.npy")))
        if self._count == 0:
            raise FileNotFoundError(f"no scans in {self._scans}")

    def __len__(self) -> int:
        return self._count

    def __repr__(self) -> str:
        return f"Sequence({self.dataset}/{self.name}, {self._count} scans)"

    def scan(self, index: int) -> np.ndarray:
        """Points of one scan in the sensor frame, float32 (N, 3)."""
        if self.is_kitti:
            return np.fromfile(self._scans / f"{index:06d}.bin", dtype=np.float32).reshape(-1, 4)[:, :3]
        return np.load(self._scans / f"frame_{index:06d}.npy")

    def poses(self) -> np.ndarray:
        """Ground-truth poses, float64 (n, 4, 4), world <- sensor.

        The rotation is the identity where the ground truth has no orientation (NTU VIRAL) or its orientation is
        not used (YUTO MMS).
        """
        if not self.is_kitti:
            return np.load(self.directory / "poses.npy")
        # KITTI gives camera poses: T_lidar = inv(Tr) @ T_camera @ Tr, with Tr the LiDAR-to-camera calibration.
        camera = np.loadtxt(self.directory.parent.parent / "poses" / f"{self.name}.txt").reshape(-1, 3, 4)
        poses = np.tile(np.eye(4), (len(camera), 1, 1))
        poses[:, :3, :] = camera
        row = next(line for line in open(self.directory / "calib.txt") if line.startswith("Tr:")).split()[1:]
        calibration = np.eye(4)
        calibration[:3, :] = np.array(row, dtype=float).reshape(3, 4)
        return np.linalg.inv(calibration) @ poses @ calibration

    def positions(self) -> np.ndarray:
        """Sensor positions, float64 (n, 3)."""
        return self.poses()[:, :3, 3]


# KITTI data that only the training reads (docs/DATASETS.md): SemanticKITTI poses, OverlapNet training pairs and the
# validation ground truth of the head training.
KITTI_02_OVERLAPS = Path(__file__).resolve().parent / "prepare" / "kitti_02_overlaps.npz"


def _kitti_calibration(sequence_directory: Path) -> np.ndarray:
    """LiDAR-to-camera transform Tr of a KITTI sequence, float64 (4, 4)."""
    row = next(line for line in open(sequence_directory / "calib.txt") if line.startswith("Tr:")).split()[1:]
    calibration = np.eye(4)
    calibration[:3, :] = np.array(row, dtype=float).reshape(3, 4)
    return calibration


def kitti_training_poses(sequence: str, root: Path | None = None) -> np.ndarray:
    """LiDAR poses of a KITTI training or validation sequence as the paper's training used them, float64 (n, 4, 4).

    The SemanticKITTI poses of the sequence (``kitti/sequences/<XX>/poses.txt``, camera frame) times the
    LiDAR-to-camera calibration of sequence 00, for every sequence, with the rounding of the paper's runs. Only
    distances between these positions are used (mined negatives at least 25 m away, validation revisits within 4 m).
    The calibration of the sequence itself would move the positions of 03 to 10 by up to 5 cm and change a few of
    these decisions.
    """
    sequences = (Path(root) if root is not None else data_root()) / "kitti" / "sequences"
    camera = np.loadtxt(sequences / sequence / "poses.txt").reshape(-1, 3, 4)
    calibration = _kitti_calibration(sequences / "00")
    poses = np.tile(np.eye(4), (len(camera), 1, 1))
    poses[:, :3, :] = camera
    return np.stack([fused_product(pose, calibration) for pose in poses])


def kitti_training_pairs(sequence: str, root: Path | None = None) -> np.ndarray:
    """OverlapNet training pairs of a KITTI sequence, float32 (M, 3): frame i, frame j and the overlap of the two."""
    base = Path(root) if root is not None else data_root()
    return np.load(base / "kitti" / "overlapnet" / f"train_set{sequence}.npz")["overlaps"]


def kitti_validation_overlaps() -> np.ndarray:
    """Validation ground truth of the head training on KITTI 02, bool (n, n): the pairs of scans whose overlap exceeds
    0.3.

    The overlaps of the paper's runs (computed with the MAD-tree of mad-icp, published nowhere else), shipped with the
    code as the pairs i > j; the matrix is symmetric with a true diagonal.
    """
    data = np.load(KITTI_02_OVERLAPS)
    pairs = data["pairs"].astype(np.int64)
    overlapping = np.eye(int(data["frames"]), dtype=bool)
    overlapping[pairs[:, 0], pairs[:, 1]] = True
    overlapping[pairs[:, 1], pairs[:, 0]] = True
    return overlapping
