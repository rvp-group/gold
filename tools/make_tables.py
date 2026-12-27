"""The GOLD numbers of the paper's Tables I-VII and of Tables VIII-XVIII in its appendix from the evaluation results,
each next to the value printed in the paper (reference/paper/cells.csv) with OK or DIFF, and a summary.

    <work>/results/metrics.csv, inter_session.csv, datasets.csv     tools/evaluate.py (and tools/derive_rankings.py)
    <work>/results/real_tilts.csv                                   tools/evaluate_real_tilts.py
    <work>/results/pose.csv                                         tools/evaluate_pose.py
    <work>/results/cost.json                                        Table VI (see gold.evaluation.tables)
        ->  <work>/results/tables.md (also printed) and tables.csv
"""
import argparse
import csv
from pathlib import Path

from gold.evaluation.tables import SEED_VARIANTS, Results, all_cells, compare, markdown, read_reference
from gold.paths import REPOSITORY, work_root


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--work-root", type=Path, default=None, help="work root (default: $GOLD_WORK)")
    parser.add_argument("--reference", type=Path, default=REPOSITORY / "reference" / "paper" / "cells.csv",
                        help="values printed in the paper")
    parser.add_argument("--seed-variants", nargs=3, default=list(SEED_VARIANTS),
                        help="the three runs of the run spread of Table V(a)")
    args = parser.parse_args()
    results = (args.work_root or work_root()) / "results"
    records = compare(all_cells(Results(results), tuple(args.seed_variants)), read_reference(args.reference))
    text = markdown(records)
    results.mkdir(parents=True, exist_ok=True)
    (results / "tables.md").write_text(text)
    with open(results / "tables.csv", "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    print(text, flush=True)
    print(f"written {results / 'tables.md'} and {results / 'tables.csv'}", flush=True)


if __name__ == "__main__":
    main()
