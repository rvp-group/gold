"""Score the runs of the work root (Sec. IV-A).

    runs/<variant>/<dataset>/<sequence>/<mode>/predictions.npz   ->  results/metrics.csv        AUC, R100, maximum F1,
                                                                                                R@1, R@5, R@25
    runs/<variant>/helipr/inter_session/<mode>/predictions.npz    ->  results/inter_session.csv  R@1 across sessions
    the ground truth of every sequence of the paper               ->  results/datasets.csv       Table I

Values are written with four decimals: the tables average these per-sequence values, except the per-sequence tables
of the appendix, which print them (tools/make_tables.py).
Runs and sequences already in the results are skipped unless --force is given; sequences that are not prepared
are left out of Table I until they are.
"""
import argparse
import csv
import os
from multiprocessing import Pool
from pathlib import Path

from gold.datasets import DATASETS, Sequence
from gold.evaluation.metrics import score_inter_session, score_sequence
from gold.evaluation.protocol import inter_session_ground_truth, ntu_sequence, sequence_ground_truth
from gold.evaluation.runs import INTER_SESSION_SEQUENCE, PREDICTIONS, load_predictions
from gold.paths import work_root

METRIC_FIELDS = ("variant", "dataset", "sequence", "mode", "auc", "r100", "f1", "r1", "r5", "r25", "queries",
                 "revisits")
INTER_SESSION_FIELDS = ("variant", "mode", "r1", "queries")
DATASET_FIELDS = ("dataset", "sequence", "sensors", "scans", "queries", "revisits")


def four(value: float) -> str:
    return f"{value:.4f}"


def read_rows(path: Path, key_fields: tuple) -> dict:
    if not path.exists():
        return {}
    with open(path, newline="") as handle:
        return {tuple(row[name] for name in key_fields): row for row in csv.DictReader(handle)}


def write_rows(path: Path, rows: dict, fields: tuple) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    with open(temporary, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows[key] for key in sorted(rows))
    temporary.replace(path)


def score_group(job: tuple) -> list[dict]:
    """Score the runs of one sequence (every variant and mode), computing its ground truth once."""
    dataset, sequence, runs = job
    rows = []
    if sequence == INTER_SESSION_SEQUENCE:
        truth = inter_session_ground_truth()
        for variant, mode, path in runs:
            result = score_inter_session(load_predictions(path), truth)
            rows.append(dict(variant=variant, mode=mode, r1=four(result.r1), queries=result.queries))
        return rows
    truth = sequence_ground_truth(dataset, sequence)
    for variant, mode, path in runs:
        result = score_sequence(load_predictions(path), truth).as_dict()
        rows.append(dict(variant=variant, dataset=dataset, sequence=sequence, mode=mode,
                         **{name: value if name in ("queries", "revisits") else four(value)
                            for name, value in result.items()}))
    return rows


def describe_sequence(job: tuple) -> dict:
    """Scans, queries of the precision-recall sweep and those with a revisit, of one sequence (Table I)."""
    dataset, sequence = job
    truth = sequence_ground_truth(dataset, sequence)
    queries = truth.swept_queries()
    sensors = 2 if dataset == "ntu_viral" else 1
    scan_sequence = ntu_sequence(sequence, "horizontal") if dataset == "ntu_viral" else sequence
    if dataset == "ntu_viral" and len(Sequence(dataset, ntu_sequence(sequence, "vertical"))) != truth.num_scans:
        raise ValueError(f"the two sensors of {sequence} do not have paired frames")
    return dict(dataset=dataset, sequence=sequence, sensors=sensors, scans=len(Sequence(dataset, scan_sequence)),
                queries=len(queries), revisits=sum(truth.has_revisit(query) for query in queries.tolist()))


def is_prepared(dataset: str, sequence: str) -> bool:
    """Whether the scans of a sequence are in the data root (NTU VIRAL: those of both sensors of the flight)."""
    names = [ntu_sequence(sequence, sensor) for sensor in ("horizontal", "vertical")] if dataset == "ntu_viral" \
        else [sequence]
    try:
        for name in names:
            Sequence(dataset, name)
    except FileNotFoundError:
        return False
    return True


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--work-root", type=Path, default=None, help="work root (default: $GOLD_WORK)")
    parser.add_argument("--variant", nargs="*", default=None, help="only these variants (default: every run found)")
    parser.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 1), help="parallel processes")
    parser.add_argument("--force", action="store_true", help="score again the runs already in the results")
    args = parser.parse_args()
    work = args.work_root or work_root()
    results = work / "results"
    metrics_path, inter_path, datasets_path = (results / "metrics.csv", results / "inter_session.csv",
                                               results / "datasets.csv")
    metrics = read_rows(metrics_path, METRIC_FIELDS[:4])
    inter = read_rows(inter_path, INTER_SESSION_FIELDS[:2])

    groups = {}
    for path in sorted((work / "runs").glob(f"*/*/*/*/{PREDICTIONS}")):
        variant, dataset, sequence, mode = path.parent.relative_to(work / "runs").parts
        if args.variant and variant not in args.variant:
            continue
        done = (variant, mode) in inter if sequence == INTER_SESSION_SEQUENCE else \
            (variant, dataset, sequence, mode) in metrics
        if args.force or not done:
            groups.setdefault((dataset, sequence), []).append((variant, mode, path))
    total = sum(len(runs) for runs in groups.values())
    print(f"{total} runs to score in {len(groups)} sequences under {work / 'runs'}", flush=True)
    scored = 0
    with Pool(args.workers) as pool:
        for rows in pool.imap_unordered(score_group, [(d, s, runs) for (d, s), runs in sorted(groups.items())]):
            for row in rows:
                if "dataset" in row:
                    metrics[tuple(row[name] for name in METRIC_FIELDS[:4])] = row
                else:
                    inter[(row["variant"], row["mode"])] = row
            scored += len(rows)
            write_rows(metrics_path, metrics, METRIC_FIELDS)
            if inter:
                write_rows(inter_path, inter, INTER_SESSION_FIELDS)
            print(f"  {scored}/{total} runs scored", flush=True)

        described = {} if args.force else read_rows(datasets_path, DATASET_FIELDS[:2])
        missing = [(name, sequence) for name, spec in DATASETS.items() for sequence in spec.sequences
                   if (name, sequence) not in described]
        prepared = [job for job in missing if is_prepared(*job)]
        left_out = sorted({name for name, sequence in missing if (name, sequence) not in prepared})
        if left_out:
            print(f"Table I: sequences of {', '.join(left_out)} are not prepared and left out", flush=True)
        if prepared:
            print(f"describing {len(prepared)} sequences for Table I", flush=True)
            described.update({(row["dataset"], row["sequence"]): row
                              for row in pool.map(describe_sequence, prepared)})
            write_rows(datasets_path, described, DATASET_FIELDS)
    print(f"results in {results}", flush=True)


if __name__ == "__main__":
    main()
