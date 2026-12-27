"""Metrics of the within-session protocol (Sec. IV-A): AUC, recall at full precision, maximum F1, recall at N.

Every candidate that is too recent to be a loop closure is removed from the candidate lists first; the top-1 of a query
is then its first remaining candidate, and a query whose list is emptied is never accepted. The precision-recall curve
sweeps the method's own confidence: at a threshold, a query is accepted if the distance of its top-1 is below it; an
accepted query is a true positive if its top-1 is a revisit and a false positive otherwise; a rejected query with a
revisit is a false negative. Precision is 1 while nothing is accepted and recall is 1 when there is no false negative.
The thresholds are the distinct top-1 distances (and one below all of them).

AUC is the area under the curve (trapezoid rule over recall), R100 the largest recall at full precision and the
maximum F1 the largest harmonic mean of precision and recall over the thresholds, all three in percent. R@N is the
share of the queries with a revisit that have one among their first N remaining candidates.

Across sessions nothing is too recent: R@1 is the share of the queries with a database scan within the inter-session
radius whose top-1 is one.
"""
from dataclasses import dataclass

import numpy as np

from gold.evaluation.protocol import GroundTruth, InterSessionGroundTruth
from gold.evaluation.runs import Predictions

RECALL_AT = (1, 5, 25)
_trapezoid = getattr(np, "trapezoid", None) or np.trapz


@dataclass(frozen=True)
class SequenceMetrics:
    auc: float           # area under the precision-recall curve, percent
    r100: float          # recall at full precision, percent
    f1: float            # maximum F1 over the thresholds, percent
    r1: float            # recall at 1
    r5: float            # recall at 5
    r25: float           # recall at 25, the shortlist ceiling of a 25-candidate shortlist
    queries: int         # queries in the precision-recall sweep
    revisits: int        # of which with a revisit

    def as_dict(self) -> dict:
        return dict(auc=self.auc, r100=self.r100, f1=self.f1, r1=self.r1, r5=self.r5, r25=self.r25,
                    queries=self.queries, revisits=self.revisits)


def remove_too_recent(predictions: Predictions, truth: GroundTruth) -> Predictions:
    """Drop every candidate whose arc length to its query is below the sequence's recent distance."""
    apart = truth.arc_length[predictions.query] - truth.arc_length[predictions.candidate]
    return predictions.select(np.flatnonzero(apart >= truth.recent_distance))


def top_candidates(predictions: Predictions, truth: GroundTruth) -> tuple[dict, dict]:
    """After the removal of the too recent candidates: ({query: top-1 candidate, -1 if the list is empty},
    {query: distance of the top-1, inf if the list is empty}) for every query of the predictions."""
    kept = remove_too_recent(predictions, truth)
    first = kept.first_rows()
    top = {int(q): int(c) for q, c in zip(kept.query[first], kept.candidate[first])}
    distance = {int(q): float(d) for q, d in zip(kept.query[first], kept.distance[first])}
    for query in np.unique(predictions.query).tolist():
        top.setdefault(query, -1)
        distance.setdefault(query, np.inf)
    return top, distance


def precision_recall(distance: np.ndarray, correct: np.ndarray, has_revisit: np.ndarray,
                     thresholds: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Precision and recall at each threshold; a query is accepted when its top-1 distance is at most the threshold."""
    order = np.argsort(distance, kind="stable")
    sorted_distance, sorted_correct, sorted_revisit = distance[order], correct[order], has_revisit[order]
    accepted = np.searchsorted(sorted_distance, thresholds, side="right")
    true_positives = np.r_[0, np.cumsum(sorted_correct)][accepted]
    false_positives = accepted - true_positives
    false_negatives = sorted_revisit.sum() - np.r_[0, np.cumsum(sorted_revisit)][accepted]
    precision = np.where(false_positives == 0, 1.0, true_positives / np.maximum(true_positives + false_positives, 1))
    recall = np.where(false_negatives == 0, 1.0, true_positives / np.maximum(true_positives + false_negatives, 1))
    return precision, recall


def area_under_curve(precision: np.ndarray, recall: np.ndarray) -> float:
    """Trapezoid rule over recall, in percent. Points of equal recall keep their threshold order."""
    order = np.argsort(recall, kind="stable")
    return float(_trapezoid(precision[order], recall[order]) * 100)


def recall_at_full_precision(precision: np.ndarray, recall: np.ndarray) -> float:
    full = precision >= 1.0 - 1e-9
    return float(recall[full].max() * 100) if full.any() else 0.0


def maximum_f1(precision: np.ndarray, recall: np.ndarray) -> float:
    """The largest F1 over the thresholds, in percent. The small constant keeps a threshold with zero precision and
    zero recall at an F1 of zero."""
    return float(np.max(2 * precision * recall / (precision + recall + 1e-10)) * 100)


def counted_revisit(truth: GroundTruth, query: int) -> bool:
    """Whether a query counts in R@N: it has a revisit other than the first scan of its sequence. This is the test of
    the evaluation code of OverlapTransformer (``gt_idxes.any()`` on the revisit indices), which the protocol
    extends."""
    return bool(truth.positives[query].any())


def recall_at(lists: dict, truth: GroundTruth, ns=RECALL_AT) -> dict:
    """{N: share of the queries with a revisit that have one among their first N candidates}."""
    hits, total = {n: 0 for n in ns}, 0
    for query in truth.query_range():
        if not counted_revisit(truth, query):
            continue
        total += 1
        candidates = lists.get(query, np.zeros(0, dtype=np.int64))
        revisit = np.isin(candidates, truth.positives[query])
        for n in ns:
            hits[n] += bool(revisit[:n].any())
    return {n: hits[n] / max(total, 1) for n in ns}


def score_sequence(predictions: Predictions, truth: GroundTruth) -> SequenceMetrics:
    """Metrics of one run (sequence and mode)."""
    missing = sorted(set(truth.query_range()) - set(np.unique(predictions.query).tolist()))
    if missing:
        raise ValueError(f"{len(missing)} queries have no candidate list (first: {missing[:5]})")
    kept = remove_too_recent(predictions, truth)
    top, distance = top_candidates(predictions, truth)
    queries = truth.swept_queries()
    top1 = np.array([top[q] for q in queries.tolist()], dtype=np.int64)
    top1_distance = np.array([distance[q] for q in queries.tolist()], dtype=np.float64)
    has_revisit = np.array([truth.has_revisit(q) for q in queries.tolist()], dtype=bool)
    is_revisit = np.array([c in truth.positives[q] for q, c in zip(queries.tolist(), top1.tolist())], dtype=bool)
    thresholds = np.r_[-np.inf, np.unique(top1_distance[np.isfinite(top1_distance)])]
    precision, recall = precision_recall(top1_distance, has_revisit & is_revisit, has_revisit, thresholds)
    recall_n = recall_at(kept.lists(), truth)
    return SequenceMetrics(auc=area_under_curve(precision, recall), r100=recall_at_full_precision(precision, recall),
                           f1=maximum_f1(precision, recall), r1=recall_n[1], r5=recall_n[5], r25=recall_n[25],
                           queries=int(len(queries)), revisits=int(has_revisit.sum()))


@dataclass(frozen=True)
class InterSessionMetrics:
    r1: float            # recall at 1
    queries: int         # queries with a database scan within the radius

    def as_dict(self) -> dict:
        return dict(r1=self.r1, queries=self.queries)


def score_inter_session(predictions: Predictions, truth: InterSessionGroundTruth) -> InterSessionMetrics:
    """R@1 of an inter-session run; queries without a database scan within the radius are not scored."""
    lists = predictions.lists()
    queries = truth.queries.tolist()
    missing = [query for query in queries if query not in lists]
    if missing:
        raise ValueError(f"{len(missing)} queries have no candidate list (first: {missing[:5]})")
    hits = sum(bool(truth.near[query, lists[query][0]]) for query in queries)
    return InterSessionMetrics(r1=hits / max(len(queries), 1), queries=len(queries))
