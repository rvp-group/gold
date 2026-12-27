"""From the verifier's scores to ranked predictions (Sec. III-D and Table V(b)).

The verified shortlist of a query is ranked by a key computed from the verifier's scores, larger first, ties broken by
the smaller global distance. The confidence of each verified candidate (the distance the precision-recall sweep
thresholds) is computed from its scores as well. The candidates of the list that were not verified follow the
shortlist in retrieval order, with the confidence ``UNVERIFIED_OFFSET + global distance``: less confident than any
verified candidate. When the protocol removes every verified candidate of a query as too recent, they are its
remaining candidates.

Keys (Table V(b)), with the confidence they use by default:

    full                   lambda * overlap * vis^2   the method's score               confidence 1 / (1 + lambda)
    spectral_visibility    lambda * vis^2                                                1 / (1 + lambda)
    spectral               lambda, the spectral consistency of the mutual matches       1 / (1 + lambda)
    mutual_matches         number of mutual matches                                     1 / (1 + matches)
"""
import numpy as np

from gold.evaluation.runs import Predictions, Verification

UNVERIFIED_OFFSET = 10.0


def _visibility(rows: dict) -> np.ndarray:
    # A pair with too few mutual matches has no free-space test (stored as -1): it contributes nothing.
    return np.clip(rows["visibility"], 0, None)


KEYS = {
    "full": lambda rows: rows["spectral"] * rows["overlap"] * _visibility(rows) ** 2,
    "spectral_visibility": lambda rows: rows["spectral"] * _visibility(rows) ** 2,
    "spectral": lambda rows: rows["spectral"],
    "mutual_matches": lambda rows: rows["num_matches"],
}
CONFIDENCES = {
    "spectral": lambda rows: 1.0 / (1.0 + rows["spectral"]),
    "mutual_matches": lambda rows: 1.0 / (1.0 + rows["num_matches"]),
}
DEFAULT_CONFIDENCE = {"full": "spectral", "spectral_visibility": "spectral", "spectral": "spectral",
                      "mutual_matches": "mutual_matches"}


def rank(verification: Verification, key: str = "full", confidence: str | None = None,
         shortlist_size: int | None = None) -> Predictions:
    """Ranked predictions of every query of ``verification``.

    key: ranking key of the verified candidates (``KEYS``); confidence: name in ``CONFIDENCES`` (default: the key's).
    shortlist_size: rank only the first ``shortlist_size`` candidates of each list as verified, the others following as
    unverified (any size up to the verified one); None keeps the verified flags of the file.
    """
    if key not in KEYS:
        raise KeyError(f"unknown ranking key '{key}', expected one of {sorted(KEYS)}")
    confidence = confidence or DEFAULT_CONFIDENCE[key]
    if confidence not in CONFIDENCES:
        raise KeyError(f"unknown confidence '{confidence}', expected one of {sorted(CONFIDENCES)}")
    starts = verification.list_starts()
    position = np.arange(len(verification)) - np.repeat(starts[:-1], np.diff(starts))
    verified = verification.verified.copy()
    if shortlist_size is not None:
        if np.any(~verified & (position < shortlist_size)):
            raise ValueError(f"shortlist size {shortlist_size} exceeds the verified shortlist")
        verified &= position < shortlist_size
    fields = ("global_distance", "spectral", "overlap", "visibility", "num_matches")
    columns = {name: getattr(verification, name) for name in fields}
    query, candidate, distance = [], [], []
    for start, end in zip(starts[:-1], starts[1:]):
        rows = np.arange(start, end)
        shortlist, rest = rows[verified[rows]], rows[~verified[rows]]
        scores = {name: values[shortlist] for name, values in columns.items()}
        order = np.lexsort((scores["global_distance"], -KEYS[key](scores)))
        shortlist = shortlist[order]
        scores = {name: values[order] for name, values in scores.items()}
        query += [verification.query[shortlist], verification.query[rest]]
        candidate += [verification.candidate[shortlist], verification.candidate[rest]]
        distance += [CONFIDENCES[confidence](scores), UNVERIFIED_OFFSET + verification.global_distance[rest]]
    if not query:
        empty = np.zeros(0, dtype=np.int64)
        return Predictions(empty, empty, np.zeros(0))
    return Predictions(query=np.concatenate(query), candidate=np.concatenate(candidate),
                       distance=np.concatenate(distance).astype(np.float32).astype(np.float64))
