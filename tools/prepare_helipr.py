"""Prepare HeLiPR (Town01 VLP-16, Town03 VLP-16, Town01 OS2-128) from the dataset files.

    python tools/prepare_helipr.py --raw <download dir> [--data-root <dir>] [--sequence ...]

<download dir> holds Town01/ and Town03/ with LiDAR/VLP/ and LiDAR/ouster/ (the extracted Velodyne.tar.gz and
Ouster.tar.gz) and LiDAR_GT/. Writes <data root>/helipr/<sequence>/{scans/, poses.npy, frames.csv} (about 16 GB);
finished sequences are skipped when run again. See docs/DATASETS.md.
"""
import argparse
from pathlib import Path

from gold.datasets.prepare import helipr
from gold.datasets.prepare.common import summarize
from gold.paths import data_root


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--raw", type=Path, required=True, help="folder that holds Town01/ and Town03/")
    parser.add_argument("--data-root", type=Path, default=None, help="data root (default: $GOLD_DATA)")
    parser.add_argument("--sequence", nargs="+", choices=list(helipr.SEQUENCES), default=list(helipr.SEQUENCES),
                        help="default: all three")
    args = parser.parse_args()
    out = args.data_root or data_root()
    for sequence in args.sequence:
        helipr.prepare_sequence(args.raw, out, sequence)
    summarize(out, helipr.DATASET, {s: helipr.EXPECTED_SCANS[s] for s in args.sequence})


if __name__ == "__main__":
    main()
