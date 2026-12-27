"""Prepare the Oxford forests (Evo, Wytham) from the public download.

    python tools/prepare_oxford_forests.py --raw <download dir> [--data-root <dir>]

<download dir> holds Single_session_SLAM/<forest>/slam_clouds/ with slam_poses.csv and the individual clouds (the
folder individual_clouds/ or the archive individual_clouds.zip). Writes <data root>/oxford_forests/<forest>/
{scans/, poses.npy, frames.csv}; finished sequences are skipped when run again. See docs/DATASETS.md.
"""
import argparse
from pathlib import Path

from gold.datasets.prepare import oxford_forests
from gold.datasets.prepare.common import summarize
from gold.paths import data_root


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--raw", type=Path, required=True, help="folder that holds Single_session_SLAM/")
    parser.add_argument("--data-root", type=Path, default=None, help="data root (default: $GOLD_DATA)")
    parser.add_argument("--sequence", nargs="+", choices=oxford_forests.SEQUENCES,
                        default=list(oxford_forests.SEQUENCES), help="default: both forests")
    args = parser.parse_args()
    out = args.data_root or data_root()
    for sequence in args.sequence:
        oxford_forests.prepare_sequence(args.raw, out, sequence)
    summarize(out, oxford_forests.DATASET, {s: oxford_forests.EXPECTED_SCANS[s] for s in args.sequence})


if __name__ == "__main__":
    main()
