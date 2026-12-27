"""HeLiPR (Jung et al., IJRR 2024): vehicle with a Velodyne VLP-16 and an Ouster OS2-128, among other LiDARs.

Sequences of the paper: Town01 with the VLP-16 and with the OS2-128, Town03 with the VLP-16. Raw input, per town,
the scan archives of the two sensors extracted in place and the LiDAR ground truth (docs/DATASETS.md):

    <raw>/Town01/LiDAR/VLP/<stamp>.bin       from LiDAR/Velodyne.tar.gz
    <raw>/Town01/LiDAR/ouster/<stamp>.bin    from LiDAR/Ouster.tar.gz
    <raw>/Town01/LiDAR_GT/global_Velodyne_gt.txt, global_Ouster_gt.txt

Frame ``k`` is every third scan (about 3.3 Hz) among the scans that have a ground-truth pose, in time order, with the
points at 0.5 to 100 m in the sensor frame. Poses are the global ground truth (UTM, the same frame for every town,
so the inter-session test needs no alignment) minus a fixed offset of (320 000, 4 161 000, 0) m.
"""
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from gold.datasets.prepare.common import SequenceWriter, points_in_range

DATASET = "helipr"
STRIDE = 3
MIN_RANGE, MAX_RANGE = 0.5, 100.0
UTM_OFFSET = np.array([320000.0, 4161000.0, 0.0])


@dataclass(frozen=True)
class Sensor:
    folder: str          # scans: <town>/LiDAR/<folder>/<stamp>.bin
    ground_truth: str    # <town>/LiDAR_GT/<ground_truth>
    point_bytes: int     # bytes per point; x, y, z are the first three float32


# Point layouts (HeLiPR documentation): VLP-16 x y z intensity (float32), ring (uint16), time (float32);
# OS2-128 x y z intensity (float32), t (uint32), reflectivity, ring, ambient (uint16).
VLP16 = Sensor("VLP", "global_Velodyne_gt.txt", 22)
OS2 = Sensor("ouster", "global_Ouster_gt.txt", 26)
SEQUENCES = {"town01_vlp16": ("Town01", VLP16), "town03_vlp16": ("Town03", VLP16), "town01_os2": ("Town01", OS2)}

# Scans per sequence of the paper's data (Table I: 24 454 in total).
EXPECTED_SCANS = {"town01_vlp16": 7979, "town03_vlp16": 8428, "town01_os2": 8047}

COLUMNS = ("frame", "stamp", "points")


def read_ground_truth(path: Path) -> dict[int, np.ndarray]:
    """Stamp (ns) -> x, y, z, qx, qy, qz, qw."""
    poses = {}
    for line in open(path):
        values = line.split()
        if values:
            poses[int(values[0])] = np.array([float(value) for value in values[1:8]])
    return poses


def read_scan(path: Path, point_bytes: int) -> np.ndarray:
    data = np.fromfile(path, np.uint8)
    if len(data) % point_bytes:
        raise ValueError(f"{path}: {len(data)} bytes is not a whole number of {point_bytes}-byte points")
    return data.reshape(-1, point_bytes)[:, :12].copy().view("<f4").astype(np.float32)


def prepare_sequence(raw: Path, out: Path, sequence: str) -> None:
    writer = SequenceWriter(out, DATASET, sequence)
    if writer.is_complete():
        print(f"{writer.name}: complete, skipped", flush=True)
        return
    town, sensor = SEQUENCES[sequence]
    ground_truth = read_ground_truth(Path(raw) / town / "LiDAR_GT" / sensor.ground_truth)
    scans = Path(raw) / town / "LiDAR" / sensor.folder
    stamps = sorted(int(path.stem) for path in scans.glob("*.bin"))
    stamps = [stamp for stamp in stamps if stamp in ground_truth][::STRIDE]
    poses = np.tile(np.eye(4), (len(stamps), 1, 1))
    table = []
    for frame, stamp in enumerate(stamps):
        if writer.has_scan(frame):
            points = len(np.load(writer.scan_path(frame), mmap_mode="r"))
        else:
            xyz = points_in_range(read_scan(scans / f"{stamp}.bin", sensor.point_bytes), MIN_RANGE, MAX_RANGE)
            writer.write_scan(frame, xyz)
            points = len(xyz)
        pose = ground_truth[stamp]
        poses[frame, :3, :3] = Rotation.from_quat(pose[3:7]).as_matrix()
        poses[frame, :3, 3] = pose[:3] - UTM_OFFSET
        table.append((frame, stamp, points))
        if frame % 1000 == 0:
            print(f"{writer.name}: frame {frame}/{len(stamps)}", flush=True)
    writer.finish(poses, COLUMNS, table)
    print(f"{writer.name}: {len(stamps)} frames written", flush=True)
