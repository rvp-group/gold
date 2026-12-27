"""YUTO MMS (Zhang et al., IJRR 2025): vehicle with a Velodyne HDL-32E mounted about 45 degrees off vertical.

Sequences of the paper: B and C, each in two versions with the same frames and poses:

    <data root>/yuto_mms/B, C                    the scans as recorded by the tilted sensor
    <data root>/yuto_mms/B_leveled, C_leveled    the same scans rotated by one fixed rotation per sequence that takes
                                                 the ground normal of the mount to +z (what a user who knows the
                                                 mount would do)

Raw input: the extracted archives of the download (docs/DATASETS.md). Every folder ``<raw>/Sequence <X>*`` is
searched, so the official folders and a single merged ``Sequence <X>`` folder both work:

    <raw>/Sequence B Lidar Other Files/{LidarData/*.bin, LidarScanTimestamp.txt, GroundTruth_*.txt}
    <raw>/Sequence C Files/{LidarScanTimestamp.txt, GroundTruth_*.txt}
    <raw>/Sequence C Lidar1/LidarData/*.bin, <raw>/Sequence C Lidar2/LidarData/*.bin

Scan ``i`` (files in the numeric order of their names) was recorded at line ``i`` of LidarScanTimestamp.txt (GPS
seconds). Frame ``k``: the scan nearest to each tick of a 0.3 s grid (about 3.3 Hz) over the time span shared by
scans and ground truth, kept when the two ground-truth samples around it are less than 1 s apart. Points at 0.5 to
100 m in the sensor frame. Pose: the ground-truth position (panoramic camera, UTM zone 17N, minus a fixed offset of
(618 000, 4 849 000, 0) m) interpolated at the scan time; the rotation is the identity (only positions are used, the
camera-LiDAR lever arm of less than 1 m is ignored).
"""
from pathlib import Path

import numpy as np

from gold.datasets.prepare.common import SequenceWriter, points_in_range

DATASET = "yuto_mms"
SEQUENCES = ("B", "C")
LEVELED = "{}_leveled"
TICK = 1.0 / (10.0 / 3.0)     # seconds between frames
MIN_RANGE, MAX_RANGE = 0.5, 100.0
MAX_GROUND_TRUTH_GAP = 1.0    # seconds between the two ground-truth samples around a frame
UTM_OFFSET = np.array([618000.0, 4849000.0, 0.0])

# Leveling rotation of each sequence: the rotation about the axis n x z that takes the ground normal n of the mount
# to +z. n is the median of RANSAC ground-plane normals (300 iterations, inliers within 0.1 m, points within 30 m)
# fitted to every 40th scan, wall fits (|n_z| <= 0.5) dropped:
#   B: n = (0.03147593757367634, -0.7138124279223791, 0.6994739024140186), 45.61 degrees from vertical, 435 fits
#   C: n = (0.036788398858326396, -0.7114327899083823, 0.7013096937448537), 45.45 degrees from vertical, 568 fits
# The matrices are stored rather than recomputed so that the leveled scans are the same on every platform.
LEVELING = {
    "B": np.array([[0.9994169338564273, 0.013222794670017548, -0.03147935866774133],
                   [0.013222794670017548, 0.7001329938073737, 0.7138900116148417],
                   [0.03147935866774133, -0.7138900116148417, 0.699549927663801]]),
    "C": np.array([[0.9992040769208062, 0.015391965792367738, -0.0368008159404959],
                   [0.015391965792367738, 0.7023423278624112, 0.7116729177661993],
                   [0.0368008159404959, -0.7116729177661993, 0.7015464047832174]]),
}

# Scans per sequence of the paper's data (Table I: 7 888 in total).
EXPECTED_SCANS = {"B": 3460, "C": 4428}

COLUMNS = ("frame", "file", "time", "points")


def _one(paths: list[Path], what: str) -> Path:
    if len(paths) != 1:
        raise FileNotFoundError(f"expected one {what}, found {len(paths)}: {[str(path) for path in paths]}")
    return paths[0]


def raw_files(raw: Path, sequence: str) -> tuple[list[Path], np.ndarray, np.ndarray]:
    """Scan files in recording order, their GPS times (s) and the ground truth (time, east, north, height)."""
    folders = sorted(path for path in Path(raw).glob(f"Sequence {sequence}*") if path.is_dir())
    files = [path for folder in folders for path in (folder / "LidarData").glob("*.bin")]
    if not files:
        raise FileNotFoundError(f"no scans in {raw}/Sequence {sequence}*/LidarData")
    if len({path.name for path in files}) != len(files):
        raise ValueError(f"scan files of sequence {sequence} found twice under {raw}: extract each archive once")
    files = sorted(files, key=lambda path: int(path.stem))
    times = np.loadtxt(_one([folder / "LidarScanTimestamp.txt" for folder in folders
                             if (folder / "LidarScanTimestamp.txt").is_file()], "LidarScanTimestamp.txt"))
    count = min(len(files), len(times))
    files, times = files[:count], times[:count]
    ground_truth = np.genfromtxt(_one([path for folder in folders for path in folder.glob("GroundTruth_*.txt")],
                                      "GroundTruth_*.txt"), skip_header=1, usecols=(5, 8, 9, 10))
    if not (np.all(np.diff(times) > 0) and np.all(np.diff(ground_truth[:, 0]) > 0)):
        raise ValueError(f"sequence {sequence}: scan or ground-truth times are not increasing")
    return files, times, ground_truth


def select_frames(times: np.ndarray, ground_truth: np.ndarray) -> np.ndarray:
    """Indices of the scans that become frames (see the module documentation)."""
    ground_truth_time = ground_truth[:, 0]
    ticks = np.arange(max(times[0], ground_truth_time[0]), min(times[-1], ground_truth_time[-1]), TICK)
    after = np.searchsorted(times, ticks).clip(1, len(times) - 1)
    nearest = np.unique(np.where(ticks - times[after - 1] < times[after] - ticks, after - 1, after))
    sample = np.searchsorted(ground_truth_time, times[nearest])
    covered = (sample > 0) & (sample < len(ground_truth_time))
    covered[covered] &= (ground_truth_time[sample[covered]] - ground_truth_time[sample[covered] - 1]) < \
        MAX_GROUND_TRUTH_GAP
    return nearest[covered]


def prepare_sequence(raw: Path, out: Path, sequence: str) -> None:
    variants = ((SequenceWriter(out, DATASET, sequence), np.eye(3)),
                (SequenceWriter(out, DATASET, LEVELED.format(sequence)), LEVELING[sequence]))
    if all(writer.is_complete() for writer, _ in variants):
        print(f"{DATASET}/{sequence}: complete, skipped", flush=True)
        return
    files, times, ground_truth = raw_files(raw, sequence)
    frames = select_frames(times, ground_truth)
    poses = np.tile(np.eye(4), (len(frames), 1, 1))
    poses[:, :3, 3] = np.stack([np.interp(times[frames], ground_truth[:, 0], ground_truth[:, axis])
                                for axis in (1, 2, 3)], 1) - UTM_OFFSET
    table = []
    for frame, index in enumerate(frames):
        if all(writer.has_scan(frame) for writer, _ in variants):
            points = len(np.load(variants[0][0].scan_path(frame), mmap_mode="r"))
        else:
            xyz = points_in_range(np.fromfile(files[index], np.float32).reshape(-1, 4)[:, :3], MIN_RANGE, MAX_RANGE)
            for writer, rotation in variants:
                writer.write_scan(frame, (xyz @ rotation.T).astype(np.float32))
            points = len(xyz)
        table.append((frame, files[index].stem, repr(float(times[index])), points))
        if frame % 1000 == 0:
            print(f"{DATASET}/{sequence}: frame {frame}/{len(frames)}", flush=True)
    for writer, _ in variants:
        writer.finish(poses, COLUMNS, table)
    print(f"{DATASET}/{sequence}: {len(frames)} frames written, as recorded and leveled", flush=True)
