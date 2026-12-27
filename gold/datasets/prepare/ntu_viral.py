"""NTU VIRAL (Nguyen et al., IJRR 2022): aerial vehicle with two Ouster OS1-16, one horizontal and one vertical.

Every flight gives two sequences with paired frames: ``<flight>_horizontal`` and ``<flight>_vertical`` (the
vertical sensor spins about a horizontal axis: a real 90 degree mount). Raw input (docs/DATASETS.md):

    <raw>/<flight>/<flight>.bag                    from <flight>.zip
    <raw>/ground_truth/<flight>/ground_truth.csv   Leica prism positions

Frame ``k``: the candidates are every third horizontal scan of the bag (about 3.3 Hz) inside the time span of the
ground truth, with a ground-truth sample within 0.2 s; a candidate is kept when a vertical scan lies within 0.05 s,
and that nearest vertical scan is frame ``k`` of the vertical sequence. Points at 0.5 to 100 m, each scan in its own
sensor frame. Pose of both: the prism position interpolated at the horizontal scan's stamp, relative to the
flight's start; the rotation is the identity (the ground truth has no orientation).
"""
from pathlib import Path

import numpy as np

from gold.datasets.prepare.common import SequenceWriter, points_in_range
from gold.datasets.prepare.rosbag import BagTopic, header_stamp, point_cloud_xyz

DATASET = "ntu_viral"
FLIGHTS = tuple(f"{site}_0{run}" for site in ("eee", "nya", "rtp", "sbs", "spms", "tnp") for run in (1, 2, 3))
HORIZONTAL, VERTICAL = "/os1_cloud_node1/points", "/os1_cloud_node2/points"
STRIDE = 3
MIN_RANGE, MAX_RANGE = 0.5, 100.0
MAX_PAIR_GAP = 0.05          # seconds between the paired horizontal and vertical scans
MAX_GROUND_TRUTH_GAP = 0.2   # seconds between a scan and its nearest ground-truth sample

# Frames per flight of the paper's data (Table I: 19 175 per sensor in total).
EXPECTED_SCANS = {
    "eee_01": 1121, "eee_02": 719, "eee_03": 503, "nya_01": 1154, "nya_02": 1286, "nya_03": 1306,
    "rtp_01": 1347, "rtp_02": 792, "rtp_03": 1120, "sbs_01": 955, "sbs_02": 1037, "sbs_03": 1053,
    "spms_01": 1103, "spms_02": 933, "spms_03": 692, "tnp_01": 1603, "tnp_02": 1315, "tnp_03": 1136,
}

COLUMNS = ("frame", "message", "stamp_ns", "points")


def _seconds(sec: int, nanosec: int) -> float:
    """Stamp in seconds, with the floating-point evaluation the paper's frame selection used."""
    return sec + 1e-9 * nanosec


def prepare_flight(raw: Path, out: Path, flight: str) -> None:
    horizontal = SequenceWriter(out, DATASET, f"{flight}_horizontal")
    vertical = SequenceWriter(out, DATASET, f"{flight}_vertical")
    if horizontal.is_complete() and vertical.is_complete():
        print(f"{DATASET}/{flight}: complete, skipped", flush=True)
        return
    ground_truth = np.loadtxt(Path(raw) / "ground_truth" / flight / "ground_truth.csv", delimiter=",", skiprows=1)
    ground_truth_time, ground_truth_position = ground_truth[:, 2] * 1e-9, ground_truth[:, 3:6]
    bag_path = Path(raw) / flight / f"{flight}.bag"

    # Every vertical scan, kept in memory: its stamp, message index and points.
    vertical_scans = []
    with BagTopic([bag_path], VERTICAL) as bag:
        for message, connection, data in bag.messages():
            xyz = points_in_range(point_cloud_xyz(bag.deserialize(connection, data)), MIN_RANGE, MAX_RANGE)
            vertical_scans.append((header_stamp(data), message, xyz))
    vertical_time = np.array([_seconds(*stamp) for stamp, _, _ in vertical_scans])

    poses, rows_horizontal, rows_vertical = [], [], []
    with BagTopic([bag_path], HORIZONTAL) as bag:
        for message, connection, data in bag.messages():
            if message % STRIDE:
                continue
            sec, nanosec = header_stamp(data)
            time = _seconds(sec, nanosec)
            if time < ground_truth_time[0] or time > ground_truth_time[-1]:
                continue
            nearest = int(np.argmin(np.abs(vertical_time - time)))
            if abs(vertical_time[nearest] - time) > MAX_PAIR_GAP:
                continue
            if np.min(np.abs(ground_truth_time - time)) > MAX_GROUND_TRUTH_GAP:
                continue
            frame = len(poses)
            if horizontal.has_scan(frame):
                points = len(np.load(horizontal.scan_path(frame), mmap_mode="r"))
            else:
                xyz = points_in_range(point_cloud_xyz(bag.deserialize(connection, data)), MIN_RANGE, MAX_RANGE)
                horizontal.write_scan(frame, xyz)
                points = len(xyz)
            (vertical_sec, vertical_nanosec), vertical_message, vertical_xyz = vertical_scans[nearest]
            if not vertical.has_scan(frame):
                vertical.write_scan(frame, vertical_xyz)
            pose = np.eye(4)
            pose[:3, 3] = [np.interp(time, ground_truth_time, ground_truth_position[:, axis]) for axis in range(3)]
            poses.append(pose)
            rows_horizontal.append((frame, message, sec * 1_000_000_000 + nanosec, points))
            rows_vertical.append((frame, vertical_message, vertical_sec * 1_000_000_000 + vertical_nanosec,
                                  len(vertical_xyz)))
            if frame % 500 == 0:
                print(f"{DATASET}/{flight}: frame {frame}", flush=True)
    poses = np.stack(poses)
    horizontal.finish(poses, COLUMNS, rows_horizontal)
    vertical.finish(poses, COLUMNS, rows_vertical)
    print(f"{DATASET}/{flight}: {len(poses)} paired frames written", flush=True)
