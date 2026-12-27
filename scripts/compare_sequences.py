"""Per-sequence metrics of the runs next to those of the paper's runs (reference/paper/sequence_metrics.csv).

    <work>/results/metrics.csv (tools/evaluate.py)  ->  printed table

One line per scored run that the paper also made: R@1, R@25, AUC and R100 of the run, then of the paper's run, and
"=" when all four are equal at the four decimals the evaluation writes. The tables of the paper average these
per-sequence values over the sequences of a dataset (tools/make_tables.py), except the per-sequence tables of its
appendix; this view shows a reproduction that covers only some sequences, e.g. scripts/reproduce.sh quick.
"""
import argparse
import csv
import sys
from pathlib import Path

from gold.paths import REPOSITORY, work_root

KEY = ("variant", "dataset", "sequence", "mode")
METRICS = ("r1", "r25", "auc", "r100")
TITLES = ("R@1", "R@25", "AUC", "R100")


def read_metrics(path: Path) -> dict:
    with open(path, newline="") as handle:
        return {tuple(row[name] for name in KEY): row for row in csv.DictReader(handle)}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--work-root", type=Path, default=None, help="work root (default: $GOLD_WORK)")
    parser.add_argument("--variant", nargs="+", default=None, help="only these variants")
    parser.add_argument("--dataset", nargs="+", default=None, help="only these datasets")
    parser.add_argument("--sequence", nargs="+", default=None, help="only these sequences (NTU VIRAL: flights)")
    parser.add_argument("--mode", nargs="+", default=None, help="only these modes")
    args = parser.parse_args()
    results = (args.work_root or work_root()) / "results" / "metrics.csv"
    if not results.exists():
        sys.exit(f"no {results}: score the runs first (python tools/evaluate.py)")
    runs = read_metrics(results)
    paper = read_metrics(REPOSITORY / "reference" / "paper" / "sequence_metrics.csv")
    selection = (args.variant, args.dataset, args.sequence, args.mode)
    keys = [key for key in sorted(runs) if key in paper
            and all(chosen is None or value in chosen for value, chosen in zip(key, selection))]
    if not keys:
        sys.exit(f"no run of {results} matches the selection and the paper's runs")
    header = KEY + TITLES + tuple(f"paper {title}" for title in TITLES) + ("",)
    lines = [header]
    for key in keys:
        run, reference = runs[key], paper[key]
        equal = all(float(run[name]) == float(reference[name]) for name in METRICS)
        lines.append(key + tuple(f"{float(run[name]):.4f}" for name in METRICS)
                     + tuple(f"{float(reference[name]):.4f}" for name in METRICS) + ("=" if equal else "",))
    widths = [max(len(line[column]) for line in lines) for column in range(len(header))]
    for line in lines:
        print("  ".join(value.ljust(width) for value, width in zip(line, widths)).rstrip())
    equal = sum(line[-1] == "=" for line in lines[1:])
    print(f"{equal} of {len(keys)} runs equal to the paper's at four decimals (see docs/REPRODUCE.md, repeatability)")


if __name__ == "__main__":
    main()
