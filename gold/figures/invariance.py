"""Fig. 5: features under rotation (Sec. IV-B, "Feature invariance").

A scan and a perturbed copy of it are described by the teacher and by the student
(``gold.figures.point_features``). For each model, the cosine between the feature of each point in the scan and the
feature of the same point in the copy is averaged over the points and the five levels; for the student's global
descriptor, the cosine between the descriptors of the scan and of the copy is taken.

Perturbations of a scan:

- a tilt by each angle of ``TILT_DEGREES`` about a horizontal axis through the sensor. The axis of a scan is drawn
  from ``np.random.default_rng(frame)`` and is the same at every angle;
- a shift by half a voxel along each axis, without rotation. A rotation moves the points across the borders of the
  axis-aligned voxel grid, which alone changes the features; the shift shows how much.

Scans: five evenly spaced frames of each sequence of ``SEQUENCES``, the first and last frame excluded, 35 scans of
Newer College, the Oxford forests, HeLiPR and NTU VIRAL. The figure shows the mean and the standard deviation over
the scans.
"""
import csv
from collections import defaultdict
from collections.abc import Iterator
from pathlib import Path

import numpy as np

from gold.datasets.sequence import Sequence
from gold.figures.point_features import PointFeatures, level_cosines
from gold.figures.style import GRID_COLOR, INK, NETVLAD_COLOR, PDF_METADATA, STUDENT_COLOR, TEACHER_COLOR, pyplot
from gold.geometry.rotations import tilt_rotation
from gold.geometry.voxel_grid import VOXEL_SIZE

SEQUENCES = (("newer_college", "stairs"), ("newer_college", "maths_easy"), ("oxford_forests", "evo"),
             ("oxford_forests", "wytham"), ("helipr", "town01_os2"), ("helipr", "town03_vlp16"),
             ("ntu_viral", "eee_01_horizontal"))
FRAMES_PER_SEQUENCE = 5
TILT_DEGREES = (15, 30, 45, 60, 90, 120, 150, 180)
SHIFT = np.float32(VOXEL_SIZE / 2)          # meters, added to every coordinate
SHIFT_ROW, TILT_ROW = "shift", "tilt"
PERTURBATIONS = ((SHIFT_ROW, 0),) + tuple((TILT_ROW, degrees) for degrees in TILT_DEGREES)
MEASURES = ("teacher", "student", "netvlad")
FIELDS = ("dataset", "sequence", "frame", "points", "perturbation", "degrees") + MEASURES


def scan_frames(length: int, count: int = FRAMES_PER_SEQUENCE) -> list[int]:
    """``count`` evenly spaced frames of a sequence of ``length`` scans, without its first and last frame."""
    return [int(frame) for frame in np.linspace(0, length - 1, count + 2).astype(int)[1:-1]]


def figure_scans() -> list[tuple[str, str, int]]:
    """(dataset, sequence, frame) of the scans of the figure, in order."""
    return [(dataset, name, frame) for dataset, name in SEQUENCES
            for frame in scan_frames(len(Sequence(dataset, name)))]


def perturbed_copies(xyz: np.ndarray, frame: int) -> Iterator[tuple[str, int, np.ndarray]]:
    """(perturbation, degrees, copy of ``xyz``) for every perturbation of the figure, in the order of the CSV."""
    for perturbation, degrees in PERTURBATIONS:
        if perturbation == SHIFT_ROW:
            yield perturbation, degrees, xyz + SHIFT
        else:
            rotation = tilt_rotation(degrees, np.random.default_rng(frame))
            yield perturbation, degrees, (xyz @ rotation.T).astype(np.float32)


def measure_scan(models: PointFeatures, xyz: np.ndarray, frame: int) -> list[dict]:
    """One row per perturbation of the scan: the mean cosine of the teacher's and of the student's point features
    between the scan and the copy, and the cosine of the student's global descriptors."""
    teacher = models.teacher_features(xyz)
    student, voxel_features = models.student_features(xyz)
    descriptor = models.global_descriptor(voxel_features)
    rows = []
    for perturbation, degrees, copy in perturbed_copies(xyz, frame):
        teacher_copy = models.teacher_features(copy)
        student_copy, voxel_features_copy = models.student_features(copy)
        rows.append({"perturbation": perturbation, "degrees": degrees,
                     "teacher": level_cosines(teacher, teacher_copy).mean().item(),
                     "student": level_cosines(student, student_copy).mean().item(),
                     "netvlad": float(descriptor @ models.global_descriptor(voxel_features_copy))})
    return rows


def read_rows(path: Path) -> list[dict]:
    """Rows of the CSV, values parsed; [] if the file does not exist."""
    if not path.exists():
        return []
    with open(path, newline="") as handle:
        return [{**row, "frame": int(row["frame"]), "points": int(row["points"]), "degrees": int(row["degrees"]),
                 **{measure: float(row[measure]) for measure in MEASURES}} for row in csv.DictReader(handle)]


def write_rows(path: Path, rows: list[dict]) -> None:
    """Writes the CSV (values with four decimals) atomically."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    with open(temporary, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: (f"{row[key]:.4f}" if key in MEASURES else row[key]) for key in FIELDS})
    temporary.replace(path)


def complete_scans(rows: list[dict]) -> list[dict]:
    """The rows of the scans that have every perturbation."""
    count = defaultdict(int)
    for row in rows:
        count[(row["dataset"], row["sequence"], row["frame"])] += 1
    return [row for row in rows if count[(row["dataset"], row["sequence"], row["frame"])] == len(PERTURBATIONS)]


def compute(path: Path, models_factory, verbose: bool = True) -> list[dict]:
    """Measures the scans of the figure that are not yet in the CSV at ``path`` and returns every row as written in
    the CSV (four decimals), from which the figure is drawn.

    ``models_factory()`` returns the ``PointFeatures``; it is called only if a scan is missing. The CSV is rewritten
    after every scan, so an interrupted run resumes from the last finished scan.
    """
    rows = complete_scans(read_rows(path))
    done = {(row["dataset"], row["sequence"], row["frame"]) for row in rows}
    missing = [scan for scan in figure_scans() if scan not in done]
    if not missing:
        return rows
    models = models_factory()
    sequences = {}
    for count, (dataset, name, frame) in enumerate(missing, 1):
        sequence = sequences.setdefault((dataset, name), Sequence(dataset, name))
        xyz = sequence.scan(frame)
        for row in measure_scan(models, xyz, frame):
            rows.append({"dataset": dataset, "sequence": name, "frame": frame, "points": len(xyz), **row})
        write_rows(path, rows)
        if verbose:
            tilt90 = next(row for row in rows[-len(PERTURBATIONS):] if row["degrees"] == 90)
            print(f"[{count}/{len(missing)}] {dataset}/{name} frame {frame} ({len(xyz)} points): at 90 degrees "
                  f"teacher {tilt90['teacher']:.3f}, student {tilt90['student']:.3f}, NetVLAD {tilt90['netvlad']:.3f}",
                  flush=True)
    return read_rows(path)


def curves(rows: list[dict]) -> dict[tuple[str, int], dict[str, tuple[float, float]]]:
    """(perturbation, degrees) -> measure -> (mean, standard deviation) over the scans of the figure."""
    scans = len(SEQUENCES) * FRAMES_PER_SEQUENCE
    values = defaultdict(lambda: defaultdict(list))
    for row in rows:
        for measure in MEASURES:
            values[(row["perturbation"], row["degrees"])][measure].append(row[measure])
    if set(values) != set(PERTURBATIONS) or any(len(v) != scans for by in values.values() for v in by.values()):
        raise ValueError(f"expected {scans} scans for each of {len(PERTURBATIONS)} perturbations")
    return {key: {measure: (float(np.mean(v)), float(np.std(v))) for measure, v in by.items()}
            for key, by in values.items()}


def summary(rows: list[dict]) -> str:
    """Mean and standard deviation over the scans, per perturbation: the numbers of the figure."""
    table = curves(rows)
    lines = [f"{'perturbation':>12s} " + " ".join(f"{measure:>15s}" for measure in MEASURES)]
    for perturbation, degrees in PERTURBATIONS:
        name = "half voxel" if perturbation == SHIFT_ROW else f"tilt {degrees:3d}"
        lines.append(f"{name:>12s} " + " ".join(
            f"{table[(perturbation, degrees)][m][0]:>8.3f} ± {table[(perturbation, degrees)][m][1]:.3f}"
            for m in MEASURES))
    return "\n".join(lines)


def draw(rows: list[dict], pdf: Path, png: Path | None = None) -> None:
    """Fig. 5: the teacher's and the student's mean cosine with a band of one standard deviation, the student's
    NetVLAD descriptor, and the half-voxel-shift level of each model dashed."""
    table = curves(rows)
    plt = pyplot()
    fig, ax = plt.subplots(figsize=(3.45, 1.55))
    fig.subplots_adjust(left=0.115, right=0.775, bottom=0.215, top=0.93)    # the right margin holds the names
    degrees = list(TILT_DEGREES)
    for measure, color, label in (("teacher", TEACHER_COLOR, "Utonia teacher"),
                                  ("student", STUDENT_COLOR, "LitePT-S student")):
        mean = np.array([table[(TILT_ROW, d)][measure][0] for d in degrees])
        deviation = np.array([table[(TILT_ROW, d)][measure][1] for d in degrees])
        ax.axhline(table[(SHIFT_ROW, 0)][measure][0], color=color, lw=0.7, ls=(0, (3, 2)), zorder=1)
        ax.fill_between(degrees, mean - deviation, mean + deviation, color=color, alpha=0.16, lw=0, zorder=2)
        ax.plot(degrees, mean, color=color, lw=1.1, marker="o", ms=2.6, mec="white", mew=0.4, zorder=3)
        ax.annotate(label, (degrees[-1], mean[-1]), xytext=(5, -4 if measure == "student" else 0),
                    textcoords="offset points", ha="left", va="center", color=INK, annotation_clip=False)
    # The descriptor varies by less than 0.002 over the scans and the shift leaves it at 1: no band, no shift level.
    netvlad = np.array([table[(TILT_ROW, d)]["netvlad"][0] for d in degrees])
    ax.plot(degrees, netvlad, color=NETVLAD_COLOR, lw=1.1, marker="s", ms=2.4, mec="white", mew=0.4, zorder=4,
            clip_on=False)
    ax.annotate("NetVLAD", (degrees[-1], netvlad[-1]), xytext=(5, 2), textcoords="offset points", ha="left",
                va="center", color=INK, annotation_clip=False)
    ax.text(178, table[(SHIFT_ROW, 0)]["teacher"][0] - 0.012, "half-voxel shift", ha="right", va="top", fontsize=6,
            color=INK)
    ax.set_xlim(0, 180)
    ax.set_ylim(0.2, 1.0)
    ax.set_xticks(range(0, 181, 30))
    ax.set_xticklabels([f"{d}°" for d in range(0, 181, 30)])
    ax.set_yticks([0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_xlabel("rotation about a horizontal axis", labelpad=1.5)
    ax.set_ylabel("cosine similarity", labelpad=2)
    ax.grid(axis="y", color=GRID_COLOR, lw=0.4)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_linewidth(0.5)
        ax.spines[side].set_color(INK)
    ax.tick_params(length=2, width=0.5, pad=1.5, colors=INK)
    pdf.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(pdf, metadata=PDF_METADATA)
    if png is not None:
        fig.savefig(png, dpi=400)
    plt.close(fig)
