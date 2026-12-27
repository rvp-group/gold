"""Newer College, multi-camera collection (Ramezani et al., IROS 2020): handheld Ouster OS0-128.

Raw input, as published on Hugging Face (``ori-drs/newer_college_dataset``, folder ``2021-ouster-os0-128-alphasense``):
the ROS bags of each sequence and its ground-truth CSV, one pose of the device's base frame per LiDAR scan with the
scan's stamp (``sec, nsec, x, y, z, qx, qy, qz, qw``). See ``RAW_FILES`` and docs/DATASETS.md.

Frames. Frame ``f`` is the ``3f``-th point cloud of ``/os_cloud_node/points`` (about 3.3 Hz) and its pose comes from
the ``3f``-th row of the ground truth; points at 0.7 to 50 m are kept, in the sensor frame. Pairing by index is how
the paper's data were built. In Stairs and Maths-Easy the ``k``-th ground-truth row has the stamp of the ``k``-th
scan. In Cloister and Underground-Easy the bags start with one scan before the first ground-truth row, so each pose
there belongs to the scan recorded 0.1 s later; ``frames.csv`` lists both stamps of every frame.

Poses (world <- sensor, world = the first LiDAR pose), the same values the paper used:

    relative_k = inv(B_0 L) B_k L          the LiDAR pose of row k relative to row 0, rounded to 1e-6
    pose_k     = relative_k L

with ``B_k`` the ground-truth pose of the base frame and ``L`` the LiDAR in the base frame, a translation of
(0.001, 0, 0.090683) m. ``L`` enters a second time on the right: the poses describe a point fixed 9.07 cm above
the LiDAR's origin along its z axis, with the LiDAR's orientation.
"""
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from gold.datasets.prepare.common import SequenceWriter, fused_product, points_in_range
from gold.datasets.prepare.rosbag import BagTopic, header_stamp, point_cloud_xyz

DATASET = "newer_college"
TOPIC = "/os_cloud_node/points"
STRIDE = 3
MIN_RANGE, MAX_RANGE = 0.7, 50.0
LIDAR_IN_BASE = (0.001, 0.0, 0.090683)


@dataclass(frozen=True)
class RawFiles:
    bags: tuple            # in recording order
    ground_truth: str


# Paths relative to the folder 2021-ouster-os0-128-alphasense of the Hugging Face dataset.
RAW_FILES = {
    "stairs": RawFiles(("collection 1 - newer college/2021-07-01-10-40-50_0-stairs.bag",),
                       "collection 1 - newer college/ground_truth/gt-nc-stairs.csv"),
    "cloister": RawFiles(("collection 2 - newer college/2021-12-02-10-15-59_0-cloister.bag",
                          "collection 2 - newer college/2021-12-02-10-19-05_1-cloister.bag"),
                         "collection 2 - newer college/ground_truth/gt-nc-cloister.csv"),
    "maths_easy": RawFiles(("collection 3 - maths institute/2021-04-07-13-49-03_0-math-easy.bag",
                            "collection 3 - maths institute/2021-04-07-13-52-31_1-math-easy.bag"),
                           "collection 3 - maths institute/ground_truth/gt_state_easy.csv"),
    "underground_easy": RawFiles(("collection 4 - underground mine/2021-04-12-11-06-47-easy.bag",),
                                 "collection 4 - underground mine/ground truth/tum_format/easy_gt_state_tum.csv"),
}

# Scans per sequence of the paper's data (Table I: 2 517 in total).
EXPECTED_SCANS = {"stairs": 397, "cloister": 929, "maths_easy": 720, "underground_easy": 471}

COLUMNS = ("frame", "message", "scan_stamp_ns", "ground_truth_row", "ground_truth_stamp_ns", "points")


def read_ground_truth(path: Path) -> tuple[np.ndarray, np.ndarray]:
    """Stamps (int64 ns) and poses (float64 (n, 4, 4), world <- base) of a ground-truth CSV. Lines starting with
    '#' are skipped; values are separated by commas or blanks."""
    stamps, values = [], []
    for line in open(path):
        if not line.strip() or line.startswith("#"):
            continue
        fields = line.replace(",", " ").split()
        if len(fields) != 9:
            raise ValueError(f"{path}: expected sec, nsec, x, y, z, qx, qy, qz, qw, got {line!r}")
        stamps.append(int(fields[0]) * 1_000_000_000 + int(fields[1]))
        values.append([float(value) for value in fields[2:]])
    values = np.array(values)
    poses = np.tile(np.eye(4), (len(values), 1, 1))
    poses[:, :3, :3] = Rotation.from_quat(values[:, 3:7]).as_matrix()
    poses[:, :3, 3] = values[:, :3]
    return np.array(stamps, np.int64), poses


def _round_micro(values: np.ndarray) -> np.ndarray:
    """Each value rounded to six decimals (correctly rounded, as decimal text); -0.0 becomes 0.0."""
    return np.array([float(f"{value:.6f}") + 0.0 for value in values.ravel()]).reshape(values.shape)


def frame_poses(base_poses: np.ndarray, rows: np.ndarray) -> np.ndarray:
    """Poses of the frames built from the ground-truth ``rows`` (see the module docstring)."""
    lidar = np.eye(4)
    lidar[:3, 3] = LIDAR_IN_BASE
    relative = np.linalg.inv(base_poses[0] @ lidar) @ (base_poses[rows] @ lidar)
    return np.stack([fused_product(_round_micro(pose), lidar) for pose in relative])


def prepare_sequence(raw: Path, out: Path, sequence: str) -> None:
    writer = SequenceWriter(out, DATASET, sequence)
    if writer.is_complete():
        print(f"{writer.name}: complete, skipped", flush=True)
        return
    files = RAW_FILES[sequence]
    stamps, base_poses = read_ground_truth(Path(raw) / files.ground_truth)
    rows = np.arange(0, len(stamps), STRIDE)
    table = []
    with BagTopic([Path(raw) / bag for bag in files.bags], TOPIC) as bag:
        if len(bag) <= rows[-1]:
            raise RuntimeError(f"{writer.name}: {len(bag)} point clouds in the bags, {len(stamps)} ground-truth rows")
        for message, connection, data in bag.messages():
            if message % STRIDE:
                continue
            frame = message // STRIDE
            if frame == len(rows):
                break
            if writer.has_scan(frame):
                points = len(np.load(writer.scan_path(frame), mmap_mode="r"))
            else:
                xyz = points_in_range(point_cloud_xyz(bag.deserialize(connection, data)), MIN_RANGE, MAX_RANGE)
                writer.write_scan(frame, xyz)
                points = len(xyz)
            sec, nanosec = header_stamp(data)
            row = rows[frame]
            table.append((frame, message, sec * 1_000_000_000 + nanosec, row, stamps[row], points))
            if frame % 100 == 0:
                print(f"{writer.name}: frame {frame}/{len(rows)}", flush=True)
    writer.finish(frame_poses(base_poses, rows), COLUMNS, table)
    print(f"{writer.name}: {len(rows)} frames written", flush=True)
