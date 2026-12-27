"""Fig. 1: the features of one scan, upright and tilted by 90 degrees, for the teacher and for the student.

The scan, HeLiPR Town01 from the Ouster OS2-128 at frame 2500, and its copy tilted by 90 degrees about a horizontal
axis (the axis drawn from ``np.random.default_rng(0)``) are described by both models
(``gold.figures.point_features``). The features of Utonia's middle level (level 2, 216 values, L2-normalized) are
projected on three principal axes and shown as RGB. Each model has its own basis, fitted on its features of the
upright scan over a spatially uniform subsample (one point per 0.5 m cell), and its own range, the 5th to 95th
percentile of its upright projection. The upright scan and the tilted copy of a model share basis and range, so
their colors can be compared; the colors of the two models cannot.

The four clouds are drawn as range images of the upright scan, 128 x 1024 pixels like the sensor: the tilted copy's
colors are shown at the pixel of the same point in the upright image, so the four strips have the same layout and
differ only in their colors.
"""
from pathlib import Path

import numpy as np

from gold.datasets.sequence import Sequence
from gold.figures.point_features import PointFeatures
from gold.figures.style import PDF_METADATA, pyplot
from gold.geometry.rotations import tilt_rotation
from gold.models.student import TEACHER_LEVEL_DIMS

DATASET, SEQUENCE, FRAME = "helipr", "town01_os2", 2500
TILT_DEGREES = 90.0
AXIS_SEED = 0
COLOR_LEVEL = 2
# Columns of that level in the teacher's 1386 concatenated values (finest level first).
COLOR_COLUMNS = slice(sum(TEACHER_LEVEL_DIMS[:COLOR_LEVEL]), sum(TEACHER_LEVEL_DIMS[:COLOR_LEVEL + 1]))
SUBSAMPLE_CELL = 0.5                # meters
CLIP_PERCENTILES = (5, 95)
IMAGE_HEIGHT, IMAGE_WIDTH = 128, 1024
STRIPS = (("teacher", "upright", "Utonia teacher, upright"), ("teacher", "tilted", "Utonia teacher, rotated 90°"),
          ("student", "upright", "Distilled student, upright"),
          ("student", "tilted", "Distilled student, rotated 90°"))


def strip_key(model: str, orientation: str) -> str:
    return f"{model}_{orientation}"


def uniform_subsample(xyz: np.ndarray, cell: float = SUBSAMPLE_CELL) -> np.ndarray:
    """Index of one point per occupied ``cell`` of ``xyz`` (the first in the order of the cells)."""
    cells = np.floor(xyz / cell).astype(np.int64)
    _, index = np.unique(cells, axis=0, return_index=True)
    return index


def pca_colors(upright: np.ndarray, tilted: np.ndarray, subsample: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """RGB uint8 (N, 3) of one model's upright and tilted features (N, C): their projection on the three principal
    axes of the upright features at ``subsample``, scaled so that the percentiles ``CLIP_PERCENTILES`` of the
    upright projection map to 0 and 255."""
    reference = upright[subsample]
    mean = reference.mean(0, keepdims=True)
    _, _, axes = np.linalg.svd(reference - mean, full_matrices=False)
    basis = axes[:3].T
    projections = [(features - mean) @ basis for features in (upright, tilted)]
    low, high = (np.percentile(projections[0], q, axis=0) for q in CLIP_PERCENTILES)
    return tuple((np.clip((p - low) / (high - low), 0, 1) * 255).round().astype(np.uint8) for p in projections)


def compute(models: PointFeatures) -> dict[str, np.ndarray]:
    """The data of the figure: ``xyz`` float16 (N, 3), the upright scan, and ``<model>_<orientation>`` uint8 (N, 3),
    the color of every point in each strip."""
    xyz = Sequence(DATASET, SEQUENCE).scan(FRAME)
    rotation = tilt_rotation(TILT_DEGREES, np.random.default_rng(AXIS_SEED))
    clouds = {"upright": xyz, "tilted": (xyz @ rotation.T).astype(np.float32)}
    features = {}
    for orientation, cloud in clouds.items():
        features[strip_key("teacher", orientation)] = models.teacher_features(cloud)[:, COLOR_COLUMNS]
    for orientation, cloud in clouds.items():
        features[strip_key("student", orientation)] = models.student_features(cloud)[0][:, COLOR_COLUMNS]
    # Features and points are rounded to float16, as for the paper's figure: with float32 features 0.5 % of the color
    # values would change by one level, and range images drawn from float32 points differ in 5 % of their pixels.
    features = {key: value.half().cpu().numpy().astype(np.float32) for key, value in features.items()}
    subsample = uniform_subsample(xyz)
    data = {"xyz": xyz.astype(np.float16)}
    for model in ("teacher", "student"):
        upright, tilted = pca_colors(features[strip_key(model, "upright")], features[strip_key(model, "tilted")],
                                     subsample)
        data[strip_key(model, "upright")], data[strip_key(model, "tilted")] = upright, tilted
    return data


def range_image(xyz: np.ndarray, rgb: np.ndarray) -> np.ndarray:
    """Spherical projection of the colored points, uint8 (IMAGE_HEIGHT, IMAGE_WIDTH, 3), white background.

    Columns are azimuth, rows elevation between the 0.2nd and 99.8th percentile of the elevation of the points farther
    than 0.5 m; where several points fall in a pixel, the nearest wins. A pixel left empty between two rows of the
    sensor takes the color of the pixel above, else of the pixel below.
    """
    distance = np.linalg.norm(xyz, axis=1)
    azimuth = np.arctan2(xyz[:, 1], xyz[:, 0])
    elevation = np.arcsin(np.clip(xyz[:, 2] / np.maximum(distance, 1e-6), -1, 1))
    valid = distance > 0.5
    low, high = np.percentile(elevation[valid], [0.2, 99.8])
    column = ((azimuth + np.pi) / (2 * np.pi) * IMAGE_WIDTH).astype(int) % IMAGE_WIDTH
    row = np.clip(((high - elevation) / (high - low) * (IMAGE_HEIGHT - 1)).round().astype(int), 0, IMAGE_HEIGHT - 1)
    image = np.full((IMAGE_HEIGHT, IMAGE_WIDTH, 3), 255, np.uint8)
    filled = np.zeros((IMAGE_HEIGHT, IMAGE_WIDTH), bool)
    order = np.flatnonzero(valid)[np.argsort(-distance[valid])]         # far points first, near points overwrite
    image[row[order], column[order]] = rgb[order]
    filled[row[order], column[order]] = True
    for step in (1, -1):
        empty = ~filled & np.roll(filled, step, 0)
        image[empty] = np.roll(image, step, 0)[empty]
        filled |= empty
    return image


def save(data: dict[str, np.ndarray], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.stem + ".tmp.npz")
    np.savez_compressed(temporary, **data)
    temporary.replace(path)


def load(path: Path) -> dict[str, np.ndarray]:
    with np.load(path) as data:
        return {key: data[key] for key in data.files}


def draw(data: dict[str, np.ndarray], pdf: Path, png: Path | None = None) -> None:
    """Fig. 1: the four range images, one under the other, each labeled in its upper left corner."""
    xyz = data["xyz"].astype(np.float32)
    plt = pyplot()
    gap = 0.035                                         # space between strips, fraction of a strip's height
    height = 1 / (4 + 3 * gap)                          # strip height, fraction of the figure's height
    fig = plt.figure(figsize=(3.5, 3.5 / 8 * (4 + 3 * gap)))
    for position, (model, orientation, label) in enumerate(STRIPS):
        ax = fig.add_axes([0, 1 - (position + 1) * height - position * gap * height, 1, height])
        ax.imshow(range_image(xyz, data[strip_key(model, orientation)]), interpolation="nearest", aspect="auto")
        ax.axis("off")
        ax.text(0.006, 0.93, label, transform=ax.transAxes, ha="left", va="top", fontsize=6,
                bbox=dict(boxstyle="square,pad=0.2", fc="white", ec="none", alpha=0.85))
    pdf.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(pdf, dpi=300, metadata=PDF_METADATA)
    if png is not None:
        fig.savefig(png, dpi=400)
    plt.close(fig)
