"""The evaluation datasets of the paper and the constants of their protocol.

A dataset is a directory of prepared sequences under the data root (see ``gold.paths`` and docs/DATASETS.md).
Recognition is within a session: the database of query ``i`` holds the scans ``j < i - frame_gap`` of the same
sequence. A revisit is a database scan within ``revisit_radius`` meters whose travelled distance to the query
exceeds ``recent_distance``; scans closer than that along the trajectory are too recent to be a loop closure.
"""
from dataclasses import dataclass, field

UPRIGHT, TILT30, TILT90 = "upright", "tilt30", "tilt90"
TILT_MODES = (UPRIGHT, TILT30, TILT90)


@dataclass(frozen=True)
class DatasetSpec:
    name: str                               # directory under the data root
    title: str                              # name in the paper
    sequences: tuple                        # sequence directories, averaged with equal weight in the tables
    frame_gap: int                          # database of query i = scans j < i - frame_gap
    recent_distance: float = 15.0           # meters of travel before the query that are too recent
    recent_distance_per_sequence: dict = field(default_factory=dict)   # overrides of recent_distance
    revisit_radius: float = 4.0             # meters
    modes: tuple = TILT_MODES               # query modes evaluated in the paper
    first_query: int = 0                    # queries before this frame are left out of the precision-recall sweep
    same_direction_only: bool = False       # revisits must share the heading (within 60 degrees)
    loop_ground_truth: str = ""             # file of precomputed positives, relative to the dataset directory

    def recent(self, sequence: str) -> float:
        return self.recent_distance_per_sequence.get(sequence, self.recent_distance)


NTU_FLIGHTS = tuple(f"{site}_0{run}" for site in ("eee", "nya", "rtp", "sbs", "spms", "tnp") for run in (1, 2, 3))

DATASETS = {
    spec.name: spec
    for spec in (
        DatasetSpec(
            name="newer_college", title="Newer College",
            sequences=("stairs", "cloister", "maths_easy", "underground_easy"), frame_gap=33,
            recent_distance_per_sequence={"stairs": 10.0, "cloister": 20.0, "maths_easy": 30.0, "underground_easy": 10.0},
        ),
        DatasetSpec(name="oxford_forests", title="Oxford forests", sequences=("evo", "wytham"), frame_gap=8),
        DatasetSpec(name="helipr", title="HeLiPR", sequences=("town01_vlp16", "town03_vlp16", "town01_os2"), frame_gap=33),
        # Each NTU VIRAL flight has two sequences, <flight>_horizontal and <flight>_vertical, with paired frames.
        # The settings hh, vv and hv name the sensor of the database and of the queries.
        DatasetSpec(name="ntu_viral", title="NTU VIRAL", sequences=NTU_FLIGHTS, frame_gap=33, modes=("hh", "vv", "hv")),
        # YUTO MMS: <sequence> holds the raw scans of the tilted sensor, <sequence>_leveled the scans rotated by the
        # known mount. Its half-azimuth sensor cannot recognize opposite-direction revisits.
        DatasetSpec(name="yuto_mms", title="YUTO MMS", sequences=("B", "C"), frame_gap=33, same_direction_only=True),
        DatasetSpec(
            name="kitti", title="KITTI 00", sequences=("00",), frame_gap=100, first_query=150,
            loop_ground_truth="loop_gt/loop_gt_seq00_0.3overlap_inactive.npz",
        ),
    )
}

# Inter-session recognition: every scan of the database sequence is searchable, revisits within 5 m.
INTER_SESSION = {"dataset": "helipr", "database": "town01_vlp16", "queries": "town03_vlp16", "revisit_radius": 5.0}

# KITTI sequences used for training, fitting and selection.
KITTI_TRAIN = ("03", "04", "05", "06", "07", "08", "09", "10")
KITTI_VALIDATION = "02"


def get_dataset(name: str) -> DatasetSpec:
    if name not in DATASETS:
        raise KeyError(f"unknown dataset '{name}', expected one of {sorted(DATASETS)}")
    return DATASETS[name]
