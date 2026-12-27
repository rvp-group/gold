"""Prepare Newer College (Stairs, Cloister, Maths-Easy, Underground-Easy) from the public download.

    python tools/prepare_newer_college.py --raw <dir>/2021-ouster-os0-128-alphasense [--data-root <dir>]

Writes <data root>/newer_college/<sequence>/{scans/, poses.npy, frames.csv}. Reads each bag once (about 41 GB in
total); finished sequences are skipped when run again. See docs/DATASETS.md.
"""
import argparse
from pathlib import Path

from gold.datasets.prepare import newer_college
from gold.datasets.prepare.common import summarize
from gold.paths import data_root


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--raw", type=Path, required=True,
                        help="the folder 2021-ouster-os0-128-alphasense of the Hugging Face download")
    parser.add_argument("--data-root", type=Path, default=None, help="data root (default: $GOLD_DATA)")
    parser.add_argument("--sequence", nargs="+", choices=list(newer_college.RAW_FILES),
                        default=list(newer_college.RAW_FILES), help="default: all four")
    args = parser.parse_args()
    out = args.data_root or data_root()
    for sequence in args.sequence:
        newer_college.prepare_sequence(args.raw, out, sequence)
    summarize(out, newer_college.DATASET, {s: newer_college.EXPECTED_SCANS[s] for s in args.sequence})


if __name__ == "__main__":
    main()
