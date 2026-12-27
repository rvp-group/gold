"""The GOLD numbers of the paper's tables (I to VII, and VIII to XVIII in its appendix), computed from the evaluation
results and compared with the paper.

A cell is aggregated as in the paper: the plain mean, over the sequences of a dataset, of the per-sequence values that
the evaluation tools write with four decimals, then printed with the paper's precision: recalls with three decimals
and no leading zero, AUC, R100 and the maximum F1 in percent with one decimal. The per-sequence tables of the appendix
(XIII to XVIII) print the per-sequence values themselves, with the queries with a revisit of each sequence. The values
printed in the paper are in ``reference/paper/cells.csv``, under the same (table, row, column) keys.

Results read (``<work>/results``): metrics.csv, inter_session.csv and datasets.csv (tools/evaluate.py),
real_tilts.csv (tools/evaluate_real_tilts.py), pose.csv (tools/evaluate_pose.py) and cost.json (Table VI):

    {"gold": {"kitti_00_ms": ..., "description_ms": ..., "retrieval_ms": ..., "verification_ms": ...,
              "helipr_ms": ..., "gpu_mib": ..., "kb_per_scan": ...},
     "gold_global_only": {"kitti_00_ms": ..., "helipr_ms": ..., "gpu_mib": ..., "kb_per_scan": ...}}

with the median time per query on KITTI 00 (and its split into description, retrieval and verification) and on
HeLiPR Town03 in milliseconds, the peak GPU memory in MiB and the storage per database scan in kB.
"""
import csv
import json
from dataclasses import dataclass
from decimal import Decimal
from pathlib import Path

import numpy as np

from gold.datasets import DATASETS
from gold.evaluation.pose import TABLE_SETTINGS
from gold.evaluation.real_tilts import DATASETS as TILT_DATASETS
from gold.evaluation.real_tilts import THIRDS

MISSING = "--"

# Column groups of the tables: the dataset of the runs and the sequences averaged.
GROUPS = {
    "newer_college": ("newer_college", DATASETS["newer_college"].sequences),
    "oxford_forests": ("oxford_forests", DATASETS["oxford_forests"].sequences),
    "helipr": ("helipr", DATASETS["helipr"].sequences),
    "yuto_mms": ("yuto_mms", DATASETS["yuto_mms"].sequences),
    "yuto_mms_leveled": ("yuto_mms", tuple(f"{sequence}_leveled" for sequence in DATASETS["yuto_mms"].sequences)),
    "kitti": ("kitti", DATASETS["kitti"].sequences),
    "ntu_viral": ("ntu_viral", DATASETS["ntu_viral"].sequences),
}
TILT_GROUPS = ("newer_college", "oxford_forests", "helipr", "yuto_mms", "kitti")
TILT_MODES = ("upright", "tilt30", "tilt90")
UPRIGHT_COLUMNS = (("newer_college", "upright"), ("oxford_forests", "upright"), ("helipr", "upright"),
                   ("yuto_mms", "upright"), ("yuto_mms_leveled", "upright"), ("kitti", "upright"),
                   ("ntu_viral", "hh"), ("ntu_viral", "vv"), ("ntu_viral", "hv"))
ABLATION_COLUMNS = (("newer_college", "upright", "auc"), ("newer_college", "upright", "r1"),
                    ("oxford_forests", "upright", "auc"), ("oxford_forests", "upright", "r1"),
                    ("helipr", "upright", "auc"), ("helipr", "upright", "r1"),
                    ("newer_college", "tilt90", "r1"), ("kitti", "tilt90", "r1"))
# Rows of Table V: (a) recipe and verifier, (b) ranking keys. The variant names are those of the runs.
ABLATION_ROWS = ("teacher_netvlad", "no_distillation", "no_sensor_augmentation", "netvlad_only", "verifier_plain",
                 "shell_matching_plain_list", "gold", "no_second_list", "bevplace_shortlist")
RANKING_ROWS = ("ranking_mutual_matches", "ranking_spectral", "ranking_spectral_visibility", "gold")
SEED_VARIANTS = ("gold", "seed_a", "seed_b")
COST_COLUMNS = {"gold": ("kitti_00_ms", "description_ms", "retrieval_ms", "verification_ms", "helipr_ms", "gpu_mib",
                         "kb_per_scan"),
                "gold_global_only": ("kitti_00_ms", "helipr_ms", "gpu_mib", "kb_per_scan")}
# Tables XIII to XVIII: the sequences (NTU VIRAL: flights) in the paper's order, which is not always that of DATASETS.
SEQUENCE_TABLES = {"XIII": ("newer_college", ("cloister", "maths_easy", "stairs", "underground_easy")),
                   "XIV": ("oxford_forests", ("evo", "wytham")),
                   "XV": ("helipr", ("town01_vlp16", "town01_os2", "town03_vlp16")),
                   "XVI": ("yuto_mms", ("B", "C"))}
SEQUENCE_COLUMNS = (("upright", "auc"), ("upright", "r100"), ("upright", "r1"), ("tilt30", "r1"), ("tilt90", "r1"))
FLIGHTS = tuple(f"{site}_0{run}" for site in ("eee", "nya", "sbs", "rtp", "tnp", "spms") for run in (1, 2, 3))
TABLE_TITLES = {"I": "Table I, evaluation data", "II": "Table II, R@1 under tilt",
                "III": "Table III, upright AUC / R100", "IV": "Table IV, real tilts",
                "Va": "Table V(a), recipe and verifier", "Vb": "Table V(b), ranking keys", "VI": "Table VI, cost",
                "VII": "Table VII, pose accuracy", "VIII": "Table VIII, upright maximum F1",
                "IX": "Table IX, leveling from the scan alone (row of GOLD)", "X": "Table X, AUC under tilt",
                "XI": "Table XI, R100 under tilt", "XII": "Table XII, upright R@1 / R@5 / R@25",
                "XIII": "Table XIII, Newer College per sequence", "XIV": "Table XIV, Oxford forests per sequence",
                "XV": "Table XV, HeLiPR per sequence", "XVI": "Table XVI, YUTO per sequence",
                "XVII": "Table XVII, NTU VIRAL per flight, AUC", "XVIII": "Table XVIII, NTU VIRAL per flight, R@1"}


def recall_text(value: float) -> str:
    return f"{value:.3f}"[1:] if value < 1 else "1.00"


def one_decimal(value: float) -> str:
    return f"{value:.1f}"


def two_decimals(value: float) -> str:
    return f"{value:.2f}"


def integer_text(value: float) -> str:
    return f"{value:.0f}"


def share_percent_text(value: float) -> str:
    """A share with four decimals as a whole percentage, halves rounded up."""
    return str(int(Decimal(f"{value:.4f}") * 100 + Decimal("0.5")))


METRIC_TEXT = {"auc": one_decimal, "r100": one_decimal, "f1": one_decimal, "r1": recall_text, "r5": recall_text,
               "r25": recall_text}


@dataclass(frozen=True)
class Cell:
    table: str
    row: str
    column: str
    printed: str            # MISSING when an input is missing
    value: float | None


def _read_csv(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with open(path, newline="") as handle:
        return list(csv.DictReader(handle))


class Results:
    """The evaluation results of a work root."""

    def __init__(self, directory: Path):
        self.metrics = {(r["variant"], r["dataset"], r["sequence"], r["mode"]): r
                        for r in _read_csv(directory / "metrics.csv")}
        self.inter_session = {(r["variant"], r["mode"]): r for r in _read_csv(directory / "inter_session.csv")}
        self.datasets = {(r["dataset"], r["sequence"]): r for r in _read_csv(directory / "datasets.csv")}
        self.real_tilts = {(r["variant"], r["dataset"], r["third"]): r for r in _read_csv(directory / "real_tilts.csv")}
        self.pose = {(r["variant"], r["setting"], r["sequence"]): r for r in _read_csv(directory / "pose.csv")}
        cost = directory / "cost.json"
        self.cost = json.loads(cost.read_text()) if cost.exists() else {}

    def aggregate(self, variant: str, group: str, mode: str, metric: str) -> float | None:
        """Plain mean over the sequences of a column group; None unless every sequence has a value of the metric."""
        dataset, sequences = GROUPS[group]
        values = [self.sequence_value(variant, dataset, sequence, mode, metric) for sequence in sequences]
        if any(value is None for value in values):
            return None
        return float(np.mean(values))

    def sequence_value(self, variant: str, dataset: str, sequence: str, mode: str, metric: str) -> float | None:
        """The four-decimal value of one run, not averaged; None if the run, or its value of the metric, is not in
        the results."""
        row = self.metrics.get((variant, dataset, sequence, mode))
        return float(row[metric]) if row is not None and row.get(metric) else None


def _cell(table: str, row: str, column: str, value: float | None, text) -> Cell:
    return Cell(table, row, column, MISSING if value is None else text(value), value)


def datasets_table(results: Results) -> list[Cell]:
    cells = []
    for name, spec in DATASETS.items():
        rows = [results.datasets.get((name, sequence)) for sequence in spec.sequences]
        if any(row is None for row in rows):
            cells += [Cell("I", name, column, MISSING, None) for column in ("sequences", "scans", "queries",
                                                                             "revisits")]
            continue
        scans = sum(int(row["scans"]) for row in rows)
        sensors = int(rows[0]["sensors"])
        cells += [Cell("I", name, "sequences", str(len(rows)), float(len(rows))),
                  Cell("I", name, "scans", f"{scans}x{sensors}" if sensors > 1 else str(scans), float(scans)),
                  Cell("I", name, "queries", str(sum(int(row["queries"]) for row in rows)),
                       float(sum(int(row["queries"]) for row in rows))),
                  Cell("I", name, "revisits", str(sum(int(row["revisits"]) for row in rows)),
                       float(sum(int(row["revisits"]) for row in rows)))]
    return cells


def tilt_table(results: Results, variant: str = "gold") -> list[Cell]:
    cells = [_cell("II", variant, f"{group}:{mode}:r1", results.aggregate(variant, group, mode, "r1"), recall_text)
             for group in TILT_GROUPS for mode in TILT_MODES]
    for mode in TILT_MODES:
        row = results.inter_session.get((variant, mode))
        cells.append(_cell("II", variant, f"inter_session:{mode}:r1", None if row is None else float(row["r1"]),
                           recall_text))
    return cells


def upright_table(results: Results, variant: str = "gold") -> list[Cell]:
    return [_cell("III", variant, f"{group}:{mode}:{metric}", results.aggregate(variant, group, mode, metric),
                  one_decimal) for group, mode in UPRIGHT_COLUMNS for metric in ("auc", "r100")]


def real_tilts_table(results: Results, variant: str = "gold") -> list[Cell]:
    cells = []
    for row_name, field, text in (("median_tilt", "tilt_median", one_decimal),
                                  ("opposite_percent", "opposite", share_percent_text), (variant, "r1", recall_text)):
        for dataset in TILT_DATASETS:
            for third in THIRDS:
                row = results.real_tilts.get((variant, dataset, third))
                cells.append(_cell("IV", row_name, f"{dataset}:{third}", None if row is None else float(row[field]),
                                   text))
    for dataset in TILT_DATASETS:
        rows = [results.real_tilts.get((variant, dataset, third)) for third in THIRDS]
        largest = None if any(row is None for row in rows) else max(float(row["tilt_max"]) for row in rows)
        cells.append(_cell("IV", "max_tilt", dataset, largest, one_decimal))
    return cells


def _row(results: Results, table: str, variant: str, columns) -> list[Cell]:
    """The cells (group, mode, metric) of one variant, each a mean over the sequences of its group."""
    return [_cell(table, variant, f"{group}:{mode}:{metric}", results.aggregate(variant, group, mode, metric),
                  METRIC_TEXT[metric]) for group, mode, metric in columns]


def ablation_tables(results: Results, seed_variants: tuple = SEED_VARIANTS) -> list[Cell]:
    cells = [cell for variant in ABLATION_ROWS for cell in _row(results, "Va", variant, ABLATION_COLUMNS)]
    for group, mode, metric in ABLATION_COLUMNS:
        values = [results.aggregate(variant, group, mode, metric) for variant in seed_variants]
        spread = None if any(value is None for value in values) else max(values) - min(values)
        cells.append(_cell("Va", "seed_spread", f"{group}:{mode}:{metric}", spread, METRIC_TEXT[metric]))
    cells += [cell for variant in RANKING_ROWS for cell in _row(results, "Vb", variant, ABLATION_COLUMNS)]
    for group, mode, metric in ABLATION_COLUMNS:
        if metric == "r1":
            cells.append(_cell("Vb", "shortlist_ceiling", f"{group}:{mode}:r25",
                               results.aggregate("gold", group, mode, "r25"), recall_text))
    return cells


def cost_table(results: Results) -> list[Cell]:
    return [_cell("VI", row, column, results.cost.get(row, {}).get(column), integer_text)
            for row, columns in COST_COLUMNS.items() for column in columns]


def pose_table(results: Results, variant: str = "gold") -> list[Cell]:
    cells = []
    for setting in TABLE_SETTINGS:
        row = results.pose.get((variant, setting.name, "all" if len(setting.sequences) > 1 else setting.sequences[0]))
        for column, text in (("queries", integer_text), ("translation", two_decimals), ("rotation", two_decimals),
                             ("success", recall_text)):
            cells.append(_cell("VII", setting.name, column, None if row is None else float(row[column]), text))
    return cells


def appendix_tables(results: Results, variant: str = "gold") -> list[Cell]:
    """Tables VIII to XII: further metrics of the runs of Tables II and III, each cell a mean over the sequences as in
    these two tables."""
    tilted = [(group, mode) for group in TILT_GROUPS for mode in TILT_MODES]
    return (_row(results, "VIII", variant, [(group, mode, "f1") for group, mode in UPRIGHT_COLUMNS])
            + _row(results, "IX", variant, [(group, mode, metric) for metric in ("r1", "auc", "r100")
                                             for group, mode in tilted])
            + _row(results, "X", variant, [(group, mode, "auc") for group, mode in tilted])
            + _row(results, "XI", variant, [(group, mode, "r100") for group, mode in tilted])
            + _row(results, "XII", variant, [(group, mode, metric) for group, mode in UPRIGHT_COLUMNS
                                              for metric in ("r1", "r5", "r25")]))


def _sequence_table(results: Results, table: str, variant: str, dataset: str, sequences: tuple,
                    columns) -> list[Cell]:
    """The row "revisits", the queries with a revisit of each sequence (datasets.csv), then the values of single runs
    in the columns (sequence, mode, metric)."""
    cells = []
    for sequence in sequences:
        row = results.datasets.get((dataset, sequence))
        cells.append(_cell(table, "revisits", sequence, None if row is None else float(row["revisits"]),
                           integer_text))
    return cells + [_cell(table, variant, f"{sequence}:{mode}:{metric}",
                          results.sequence_value(variant, dataset, sequence, mode, metric), METRIC_TEXT[metric])
                    for sequence, mode, metric in columns]


def sequence_tables(results: Results, variant: str = "gold") -> list[Cell]:
    """Tables XIII to XVIII: the values of single sequences (NTU VIRAL: flights) of the runs of Tables II and III."""
    cells = []
    for table, (dataset, sequences) in SEQUENCE_TABLES.items():
        columns = [(sequence, mode, metric) for sequence in sequences for mode, metric in SEQUENCE_COLUMNS]
        if dataset == "yuto_mms":   # and the leveled sequences, upright only
            columns += [(f"{sequence}_leveled", mode, metric) for sequence in sequences
                        for mode, metric in SEQUENCE_COLUMNS[:3]]
        cells += _sequence_table(results, table, variant, dataset, sequences, columns)
    for table, metric in (("XVII", "auc"), ("XVIII", "r1")):
        cells += _sequence_table(results, table, variant, "ntu_viral", FLIGHTS,
                                 [(flight, mode, metric) for mode in ("hh", "vv", "hv") for flight in FLIGHTS])
    return cells


def all_cells(results: Results, seed_variants: tuple = SEED_VARIANTS) -> list[Cell]:
    return (datasets_table(results) + tilt_table(results) + upright_table(results) + real_tilts_table(results)
            + ablation_tables(results, seed_variants) + cost_table(results) + pose_table(results)
            + appendix_tables(results) + sequence_tables(results))


def read_reference(path: Path) -> dict:
    """{(table, row, column): printed value} of the paper."""
    return {(r["table"], r["row"], r["column"]): r["printed"] for r in _read_csv(path)}


def compare(cells: list[Cell], reference: dict) -> list[dict]:
    """One record per cell: computed, paper, status (OK, DIFF, MISSING, or NEW for a cell the paper does not print)."""
    records = []
    for cell in cells:
        paper = reference.get((cell.table, cell.row, cell.column))
        status = "NEW" if paper is None else "MISSING" if cell.printed == MISSING else \
            "OK" if cell.printed == paper else "DIFF"
        records.append(dict(table=cell.table, row=cell.row, column=cell.column, computed=cell.printed,
                            paper="" if paper is None else paper, status=status))
    return records


def markdown(records: list[dict]) -> str:
    """Every number of every table next to the paper's value, with a summary per table and overall."""
    lines = []
    for table, title in TABLE_TITLES.items():
        rows = [r for r in records if r["table"] == table]
        counts = {status: sum(r["status"] == status for r in rows) for status in ("OK", "DIFF", "MISSING")}
        lines += [f"## {title}", "", f"{counts['OK']} OK, {counts['DIFF']} DIFF, {counts['MISSING']} MISSING", "",
                  "| row | column | computed | paper | status |", "|---|---|---|---|---|"]
        lines += [f"| {r['row']} | {r['column']} | {r['computed']} | {r['paper']} | {r['status']} |" for r in rows]
        lines.append("")
    total = {status: sum(r["status"] == status for r in records) for status in ("OK", "DIFF", "MISSING")}
    compared = sum(total.values())
    lines.append(f"**Summary: {total['OK']} of {compared} numbers equal to the paper, {total['DIFF']} differ, "
                 f"{total['MISSING']} missing.**")
    return "\n".join(lines) + "\n"
