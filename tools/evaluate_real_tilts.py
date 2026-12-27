"""Upright R@1 in thirds of the real tilt between a query and its nearest revisit (Table IV).

    runs/<variant>/{newer_college,oxford_forests,helipr}/<sequence>/upright/predictions.npz  ->  results/real_tilts.csv

One row per dataset and tilt third: queries, median and largest tilt (degrees), share of opposite-direction revisits
and R@1, with four decimals. Variants already in the results are skipped unless --force is given.
"""
import argparse
import csv
from pathlib import Path

from gold.datasets import Sequence, get_dataset
from gold.evaluation.protocol import ground_truth
from gold.evaluation.real_tilts import DATASETS, pooled_thirds, sequence_tilts
from gold.evaluation.runs import PREDICTIONS, load_predictions, run_directory
from gold.paths import work_root

FIELDS = ("variant", "dataset", "third", "queries", "tilt_median", "tilt_max", "opposite", "r1")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--work-root", type=Path, default=None, help="work root (default: $GOLD_WORK)")
    parser.add_argument("--variant", nargs="+", default=["gold"], help="variants to evaluate")
    parser.add_argument("--force", action="store_true", help="evaluate again the variants already in the results")
    args = parser.parse_args()
    work = args.work_root or work_root()
    output = work / "results" / "real_tilts.csv"
    rows = list(csv.DictReader(open(output, newline=""))) if output.exists() else []
    done = {row["variant"] for row in rows}
    for variant in args.variant:
        if variant in done and not args.force:
            print(f"{variant}: already in {output}", flush=True)
            continue
        rows = [row for row in rows if row["variant"] != variant]
        for dataset in DATASETS:
            per_sequence = []
            for sequence in get_dataset(dataset).sequences:
                predictions = load_predictions(run_directory(variant, dataset, sequence, "upright", work) / PREDICTIONS)
                per_sequence.append(sequence_tilts(predictions, ground_truth(dataset, sequence),
                                                   Sequence(dataset, sequence).poses()))
                print(f"{variant} {dataset} {sequence}: {len(per_sequence[-1].query)} queries with a revisit",
                      flush=True)
            for third in pooled_thirds(per_sequence):
                rows.append(dict(variant=variant, dataset=dataset, third=third["third"], queries=third["queries"],
                                 **{name: f"{third[name]:.4f}" for name in FIELDS[4:]}))
    output.parent.mkdir(parents=True, exist_ok=True)
    # Written under a temporary name, then renamed: an interrupted run never leaves a truncated file behind.
    temporary = output.with_suffix(".tmp")
    with open(temporary, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(output)
    print(f"written {output}", flush=True)


if __name__ == "__main__":
    main()
