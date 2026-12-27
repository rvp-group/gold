"""The shortlist (Sec. III-C): two lists of database scans, interleaved.

The first list holds the database scans nearest to the query in global-descriptor (NetVLAD) space, the second the
scans with the largest match-kernel similarity. Their first 25 entries are interleaved, first list first,
duplicates dropped, and the result is filled from the first list's ranking up to the length of the candidate list
(50). The first 25 candidates are the shortlist that the verifier registers and the ranking orders; the others
follow in list order, so that a query whose shortlist is all too recent for the evaluation protocol still has
candidates left (the runs Table VII is scored from register them too, ``gold.pipeline.variants``).

Every candidate carries its global-descriptor distance, the confidence of a candidate that was not verified.
"""
import itertools
from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class ShortlistConfig:
    per_list: int = 25          # entries taken from each list
    shortlist: int = 25         # candidates verified and ranked
    candidates: int = 50        # length of the candidate list (the verified shortlist first)


def nearest_descriptors(query: torch.Tensor, database: torch.Tensor, count: int) -> tuple[torch.Tensor, torch.Tensor]:
    """The ``count`` database scans nearest to the query in descriptor space: (L2 distances of all database scans
    float32 (N,), indices of the nearest in increasing distance int64 (min(count, N),))."""
    distance = torch.cdist(query[None], database).squeeze(0)
    _, nearest = torch.topk(distance, min(count, distance.numel()), largest=False)
    return distance, nearest


def interleave(lists: list[list[int]], fill: list[int], length: int) -> list[int]:
    """Round robin over ``lists`` (first entries first), duplicates dropped, then ``fill``, cut at ``length``."""
    merged, seen = [], set()
    for item in [entry for group in itertools.zip_longest(*lists) for entry in group if entry is not None] + fill:
        if item not in seen:
            seen.add(item)
            merged.append(item)
        if len(merged) == length:
            break
    return merged


def candidate_list(descriptor: torch.Tensor, descriptors: torch.Tensor, kernel_similarities: torch.Tensor | None,
                   config: ShortlistConfig = ShortlistConfig()) -> tuple[list[int], list[float]]:
    """Candidate list of one query over a database: (scan indices in verification order, their global distances).

    descriptor: the query's global descriptor (256,); descriptors: those of the database scans (N, 256);
    kernel_similarities: the query's match-kernel similarity to every database scan (N,), or None for the first list
    alone (the list is then the global-descriptor ranking).
    """
    distance, nearest = nearest_descriptors(descriptor, descriptors, config.candidates)
    nearest = nearest.tolist()
    if kernel_similarities is None:
        return nearest, distance[nearest].tolist()
    second = torch.topk(kernel_similarities, min(config.per_list, kernel_similarities.numel())).indices.tolist()
    merged = interleave([nearest[:config.per_list], second], nearest[config.per_list:], config.candidates)
    return merged, distance[merged].tolist()
