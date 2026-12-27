"""Validation of the global-descriptor heads on KITTI 02, which selects their epoch (Sec. IV-A).

OverlapTransformer's KITTI protocol: the database of query ``i`` holds the scans ``j <= i - 100`` of the sequence, a
retrieved scan is correct when its overlap with the query exceeds 0.3 (``kitti_validation_overlaps``), and the
confidence of the top-1 is ``1 - d / 2`` for the descriptor distance ``d`` (in [0, 1] for unit descriptors). The
precision-recall curve sweeps this confidence from 0 to 1 in steps of 1e-4 over the queries from scan 150 on; a query
is accepted when its confidence reaches the threshold. Precision is 1 when nothing false is accepted, recall is 1 when
nothing true is missed, and the AUC is the area under the curve with the points ordered by recall, in percent. R@1 and
R@1% count the queries with a correct scan in their database.

The database is upright; the queries are upright or tilted by 90 degrees (the evaluation's ``tilt90``). The epoch
with the highest upright AUC, as logged with two decimals, is kept; the earliest wins a tie.
"""
from collections.abc import Callable

import numpy as np
import torch

from gold.datasets.frames import frame_loader, to_device
from gold.datasets.registry import UPRIGHT
from gold.datasets.sequence import Sequence, kitti_validation_overlaps

FRAME_GAP = 100           # the database of query i: scans j <= i - FRAME_GAP
FIRST_QUERY = 150         # queries before this scan are left out of the precision-recall sweep
THRESHOLD_STEP = 1e-4
_trapezoid = getattr(np, "trapezoid", None) or np.trapz


def precision_recall_metrics(confidence: np.ndarray, correct: np.ndarray,
                             has_revisit: np.ndarray) -> tuple[float, float]:
    """(AUC in percent, maximum F1) of the top-1 results of the queries: float32 confidence in [0, 1], whether the
    top-1 is correct, whether the query has a correct scan in its database."""
    confidence = np.asarray(confidence, dtype=np.float32)
    correct, has_revisit = np.asarray(correct, dtype=bool), np.asarray(has_revisit, dtype=bool)
    thresholds = np.arange(0.0, 1.0, THRESHOLD_STEP)
    precision, recall = np.empty(len(thresholds)), np.empty(len(thresholds))
    for k, threshold in enumerate(thresholds):
        # The threshold is compared in float32, the precision of the confidence.
        accepted = confidence >= np.float32(threshold)
        true_positives = int((accepted & correct).sum())
        false_positives = int((accepted & ~correct).sum())
        false_negatives = int((~accepted & has_revisit).sum())
        precision[k] = 1.0 if false_positives == 0 else true_positives / (true_positives + false_positives)
        recall[k] = 1.0 if false_negatives == 0 else true_positives / (true_positives + false_negatives)
    curve = np.array(sorted(zip(recall, precision)))
    auc = float(_trapezoid(curve[:, 1], curve[:, 0])) * 100.0
    f1 = 2.0 * precision * recall / (precision + recall + 1e-10)
    return auc, float(f1.max())


def retrieval_metrics(queries: torch.Tensor, database: torch.Tensor, overlapping: np.ndarray) -> dict[str, float]:
    """Metrics of one validation pass: ``queries`` and ``database`` (n, D) unit descriptors of the same n scans,
    ``overlapping`` the bool (n, n) ground truth. Returns auc, f1, r1, r1pct."""
    count = database.shape[0]
    top_count = max(1, int(count * 0.01))
    scores = -torch.cdist(queries, database)
    query_index = torch.arange(FRAME_GAP, count)
    valid = torch.arange(count).unsqueeze(0) <= (query_index.unsqueeze(1) - FRAME_GAP)
    truth = torch.from_numpy(overlapping)[FRAME_GAP:] & valid
    scores = scores[FRAME_GAP:].cpu()
    scores[~valid] = float("-inf")
    top_scores, top = scores.max(dim=1)
    top_values, top_candidates = scores.topk(min(top_count, count), dim=1)
    rows = int(query_index.numel())
    top_correct = truth[torch.arange(rows), top]
    hit_in_top = (torch.gather(truth, 1, top_candidates) & torch.isfinite(top_values)).any(dim=1)
    has_revisit = truth.any(dim=1)
    confidence = (1.0 + top_scores / 2.0).clamp_(0.0, 1.0)
    swept = slice(FIRST_QUERY - FRAME_GAP, None)
    auc, f1 = precision_recall_metrics(confidence[swept].numpy(), top_correct[swept].numpy(),
                                       has_revisit[swept].numpy())
    revisits = max(1, int(has_revisit.sum()))
    return {"auc": auc, "f1": f1, "r1": int((top_correct & has_revisit).sum()) / revisits,
            "r1pct": int((hit_in_top & has_revisit).sum()) / revisits}


@torch.no_grad()
def sequence_descriptors(describe_batch: Callable[[dict], torch.Tensor], sequence: Sequence, mode: str, workers: int,
                         indices: list[int] | None = None) -> torch.Tensor:
    """Descriptors (n, D) of the scans of a sequence under an evaluation mode, in batches of 8 consecutive scans
    (``gold.datasets.frames.frame_loader``); ``describe_batch`` maps a batch on the GPU to its descriptors."""
    return torch.cat([describe_batch(to_device(batch)) for batch in frame_loader(sequence, mode, workers, indices)])


def validate(describe: Callable[..., torch.Tensor], sequence: str, modes: tuple, overlapping: np.ndarray,
             scans: int | None = None) -> dict[str, dict[str, float]]:
    """{mode: metrics} of a validation pass on the first ``scans`` scans (all if None) of a KITTI sequence, with
    ``overlapping`` their ground truth: upright database, queries upright or rotated by each mode.
    ``describe(sequence, mode, indices)`` gives the unit descriptors of the scans ``indices``."""
    indices = None if scans is None else list(range(scans))
    database = describe(sequence, UPRIGHT, indices)
    return {mode: retrieval_metrics(database if mode == UPRIGHT else describe(sequence, mode, indices), database,
                                    overlapping) for mode in modes}


def format_metrics(prefix: str, metrics: dict) -> dict[str, str]:
    """Log columns of a validation pass, with the precision of the logs (AUC in percent with two decimals)."""
    return {f"{prefix}_auc": f"{metrics['auc']:.2f}", f"{prefix}_f1": f"{metrics['f1']:.4f}",
            f"{prefix}_r1": f"{metrics['r1']:.4f}", f"{prefix}_r1pct": f"{metrics['r1pct']:.4f}"}


def metric_fields(prefixes) -> list[str]:
    return [f"{prefix}_{name}" for prefix in prefixes for name in ("auc", "f1", "r1", "r1pct")]


def validation_overlaps(scans: int | None = None) -> np.ndarray:
    """Ground truth of the validation on the first ``scans`` scans of KITTI 02 (all if None)."""
    overlapping = kitti_validation_overlaps()
    return overlapping if scans is None else overlapping[:scans, :scans]
