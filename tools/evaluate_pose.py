"""Accuracy of the verifier's registration on the queries GOLD and BEVPlace++ both recognize (Table VII).

    runs/<variant>/<dataset>/<sequence>/<mode>/predictions.npz, verification.npz (with the registrations)
    reference/bevplace/recognized_queries.csv     the queries BEVPlace++ recognizes in the paper's runs
        ->  results/pose.csv

Rows: Newer College upright (per sequence and pooled, sequence 'all'), HeLiPR Town03 upright and KITTI 00 upright
with planar errors, KITTI 00 at 90 degrees with 6-DoF errors. Median translation error (m), median rotation error
(degrees), success rate (< 1 m and < 5 degrees), four decimals. Variants already in the results are skipped unless
--force is given.
"""
import argparse
import csv
from pathlib import Path

import numpy as np

from gold.datasets import Sequence
from gold.evaluation.pose import (TABLE_SETTINGS, accuracy, pose_errors, recognized_queries, registrations,
                                  relative_ground_truth)
from gold.evaluation.protocol import ground_truth
from gold.evaluation.runs import PREDICTIONS, VERIFICATION, load_predictions, load_verification, run_directory
from gold.paths import REPOSITORY, work_root

FIELDS = ("variant", "setting", "dataset", "sequence", "mode", "queries", "translation", "rotation", "success",
          "unregistered")


def read_recognized(path: Path) -> dict:
    recognized = {}
    with open(path, newline="") as handle:
        for row in csv.DictReader(handle):
            recognized.setdefault((row["dataset"], row["sequence"], row["mode"]), []).append(int(row["query"]))
    return recognized


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--work-root", type=Path, default=None, help="work root (default: $GOLD_WORK)")
    parser.add_argument("--variant", nargs="+", default=["gold"],
                        help="variants to evaluate (their verification files must hold the registrations)")
    parser.add_argument("--recognized", type=Path, default=REPOSITORY / "reference" / "bevplace" /
                        "recognized_queries.csv", help="queries recognized by the method compared with")
    parser.add_argument("--force", action="store_true", help="evaluate again the variants already in the results")
    args = parser.parse_args()
    work = args.work_root or work_root()
    output = work / "results" / "pose.csv"
    rows = list(csv.DictReader(open(output, newline=""))) if output.exists() else []
    done = {row["variant"] for row in rows}
    recognized = read_recognized(args.recognized)
    for variant in args.variant:
        if variant in done and not args.force:
            print(f"{variant}: already in {output}", flush=True)
            continue
        rows = [row for row in rows if row["variant"] != variant]
        for setting in TABLE_SETTINGS:
            pooled = []
            for sequence in setting.sequences:
                directory = run_directory(variant, setting.dataset, sequence, setting.mode, work)
                query, top1 = recognized_queries(load_predictions(directory / PREDICTIONS),
                                                 ground_truth(setting.dataset, sequence))
                both = np.isin(query, recognized[(setting.dataset, sequence, setting.mode)])
                query, top1 = query[both], top1[both]
                estimate = registrations(load_verification(directory / VERIFICATION), query, top1)
                truth = relative_ground_truth(Sequence(setting.dataset, sequence).poses(), setting.mode, query, top1)
                pooled.append(pose_errors(estimate, truth, setting.planar))
                results = [(sequence, accuracy(*pooled[-1]))]
                if len(setting.sequences) > 1 and sequence == setting.sequences[-1]:
                    results.append(("all", accuracy(np.concatenate([t for t, _ in pooled]),
                                                    np.concatenate([r for _, r in pooled]))))
                for name, result in results:
                    rows.append(dict(variant=variant, setting=setting.name, dataset=setting.dataset, sequence=name,
                                     mode=setting.mode, queries=result.queries, unregistered=result.unregistered,
                                     **{key: f"{getattr(result, key):.4f}" for key in ("translation", "rotation",
                                                                                         "success")}))
                    print(f"{variant} {setting.name} {name}: {result.queries} queries, translation "
                          f"{result.translation:.3f} m, rotation {result.rotation:.3f} deg, success "
                          f"{result.success:.3f}", flush=True)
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
