"""Prepare YUTO MMS (sequences B and C, as recorded and leveled) from the dataset files.

    python tools/prepare_yuto_mms.py --raw <download dir> [--data-root <dir>] [--sequence B C]

<download dir> holds the extracted archives: "Sequence B Lidar Other Files/", "Sequence C Files/",
"Sequence C Lidar1/" and "Sequence C Lidar2/". Writes <data root>/yuto_mms/<X>/ and <X>_leveled/, each
{scans/, poses.npy, frames.csv} (about 5.7 GB in total); finished sequences are skipped when run again.
See docs/DATASETS.md.
"""
import argparse
from pathlib import Path

from gold.datasets.prepare import yuto_mms
from gold.datasets.prepare.common import summarize
from gold.paths import data_root


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--raw", type=Path, required=True, help="folder that holds the extracted 'Sequence X' folders")
    parser.add_argument("--data-root", type=Path, default=None, help="data root (default: $GOLD_DATA)")
    parser.add_argument("--sequence", nargs="+", choices=yuto_mms.SEQUENCES, default=list(yuto_mms.SEQUENCES),
                        help="default: B and C")
    args = parser.parse_args()
    out = args.data_root or data_root()
    for sequence in args.sequence:
        yuto_mms.prepare_sequence(args.raw, out, sequence)
    expected = {}
    for sequence in args.sequence:
        expected[sequence] = expected[yuto_mms.LEVELED.format(sequence)] = yuto_mms.EXPECTED_SCANS[sequence]
    summarize(out, yuto_mms.DATASET, expected)


if __name__ == "__main__":
    main()
