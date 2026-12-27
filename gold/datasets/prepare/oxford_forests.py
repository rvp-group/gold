"""Oxford forests (Oh et al., IROS 2024): backpack LiDAR in the Evo (Hesai XT32) and Wytham (Hesai QT64) forests.

Raw input, the single-session SLAM output of each forest (docs/DATASETS.md):

    <raw>/Single_session_SLAM/<forest>/slam_clouds/slam_poses.csv
    <raw>/Single_session_SLAM/<forest>/slam_clouds/individual_clouds/<cloud>.pcd    (or individual_clouds.zip)

Frame ``k`` is the ``k``-th row of ``slam_poses.csv``, a SLAM keyframe (about 0.8 Hz): its individual cloud, already
in the keyframe's sensor frame, with the points at 0.5 to 100 m, and its SLAM pose.
"""
import csv
import zipfile
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from gold.datasets.prepare.common import SequenceWriter, points_in_range

DATASET = "oxford_forests"
SEQUENCES = ("evo", "wytham")
MIN_RANGE, MAX_RANGE = 0.5, 100.0

# Scans per sequence of the paper's data (Table I: 1 627 in total).
EXPECTED_SCANS = {"evo": 1002, "wytham": 625}

COLUMNS = ("frame", "cloud", "timestamp", "points")


def pcd_xyz(data: bytes) -> np.ndarray:
    """x, y, z of a binary PCD file whose first three fields are float32 x, y, z: float32 (N, 3)."""
    end = data.index(b"DATA binary\n") + len(b"DATA binary\n")
    header = {line.split()[0]: line.split()[1:] for line in data[:end].decode().split("\n")
              if line and not line.startswith("#")}
    if header["FIELDS"][:3] != ["x", "y", "z"] or header["TYPE"][:3] != ["F"] * 3 or header["SIZE"][:3] != ["4"] * 3:
        raise ValueError("PCD without float32 x, y, z as first fields")
    point_size = sum(int(size) * int(count) for size, count in zip(header["SIZE"], header["COUNT"]))
    count = int(header["POINTS"][0])
    rows = np.frombuffer(data[end:end + count * point_size], np.uint8).reshape(count, point_size)
    return rows[:, :12].copy().view("<f4").astype(np.float32)


class _Clouds:
    """The individual clouds of one forest, from the extracted folder or, if absent, from the zip archive."""

    def __init__(self, slam_clouds: Path):
        self.folder = slam_clouds / "individual_clouds"
        self.archive = None if self.folder.is_dir() else zipfile.ZipFile(slam_clouds / "individual_clouds.zip")

    def read(self, name: str) -> bytes:
        if self.archive is None:
            return (self.folder / f"{name}.pcd").read_bytes()
        return self.archive.read(f"individual_clouds/{name}.pcd")


def prepare_sequence(raw: Path, out: Path, sequence: str) -> None:
    writer = SequenceWriter(out, DATASET, sequence)
    if writer.is_complete():
        print(f"{writer.name}: complete, skipped", flush=True)
        return
    slam_clouds = Path(raw) / "Single_session_SLAM" / sequence / "slam_clouds"
    with open(slam_clouds / "slam_poses.csv", newline="") as handle:
        keyframes = list(csv.DictReader(handle))
    clouds = _Clouds(slam_clouds)
    poses = np.tile(np.eye(4), (len(keyframes), 1, 1))
    table = []
    for frame, keyframe in enumerate(keyframes):
        if writer.has_scan(frame):
            points = len(np.load(writer.scan_path(frame), mmap_mode="r"))
        else:
            xyz = points_in_range(pcd_xyz(clouds.read(keyframe["individual_cloud"])), MIN_RANGE, MAX_RANGE)
            writer.write_scan(frame, xyz)
            points = len(xyz)
        poses[frame, :3, :3] = Rotation.from_quat([float(keyframe[c]) for c in ("qx", "qy", "qz", "qw")]).as_matrix()
        poses[frame, :3, 3] = [float(keyframe[c]) for c in "xyz"]
        table.append((frame, keyframe["individual_cloud"], keyframe["timestamp"], points))
        if frame % 200 == 0:
            print(f"{writer.name}: frame {frame}/{len(keyframes)}", flush=True)
    writer.finish(poses, COLUMNS, table)
    print(f"{writer.name}: {len(keyframes)} frames written", flush=True)
