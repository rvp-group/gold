"""Prepare NTU VIRAL (all 18 flights, horizontal and vertical OS1-16) from the public download.

    python tools/prepare_ntu_viral.py --raw <download dir> [--data-root <dir>] [--flight eee_01 ...]

<download dir> holds <flight>/<flight>.bag (the unzipped <flight>.zip) and ground_truth/<flight>/ground_truth.csv.
Writes <data root>/ntu_viral/<flight>_horizontal/ and <flight>_vertical/, each {scans/, poses.npy, frames.csv};
finished flights are skipped when run again. See docs/DATASETS.md.
"""
import argparse
from pathlib import Path

from gold.datasets.prepare import ntu_viral
from gold.datasets.prepare.common import summarize
from gold.paths import data_root


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--raw", type=Path, required=True, help="folder with <flight>/<flight>.bag and ground_truth/")
    parser.add_argument("--data-root", type=Path, default=None, help="data root (default: $GOLD_DATA)")
    parser.add_argument("--flight", nargs="+", choices=ntu_viral.FLIGHTS, default=list(ntu_viral.FLIGHTS),
                        help="default: all 18")
    args = parser.parse_args()
    out = args.data_root or data_root()
    for flight in args.flight:
        ntu_viral.prepare_flight(args.raw, out, flight)
    expected = {f"{flight}_{sensor}": ntu_viral.EXPECTED_SCANS[flight]
                for flight in args.flight for sensor in ("horizontal", "vertical")}
    summarize(out, ntu_viral.DATASET, expected)


if __name__ == "__main__":
    main()
