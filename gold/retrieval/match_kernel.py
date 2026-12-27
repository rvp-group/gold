"""The aggregated selective match kernel of the second list (Sec. III-C).

A vocabulary of C words w_c (unit vectors, spherical k-means on KITTI 03-10, ``tools/fit_vocabulary.py``) quantizes
the local descriptors of a scan. The scan is represented by one vector per word, the normalized sum of the residuals
d - w_c of its descriptors assigned to that word, zero for a word it does not use. The similarity of two scans sums,
over the words both use, the cube of the positive part of the dot product of their vectors, divided by the square
root of the product of their numbers of used words.

The method quantizes the shell-context descriptors of the keypoints (1024 words). Two ablation rows of Table V(a)
quantize plain local features instead, averaged in 0.5 m cells (``plain_cells``, 256 words).

The representation of a scan is stored dense, (C, D) in float16, which is what the map holds per scan.
"""
import torch
import torch.nn.functional as F

from gold.retrieval.cells import cell_means, grid_cells, random_subset

SELECTIVITY = 3.0        # exponent of the kernel (Sec. III-C)
ACTIVE_NORM = 0.5        # a word vector with a larger norm is in use (used words have unit norm, the others zero)
PLAIN_CELL_LIMIT = 4000  # plain-feature cells per scan at most (random subset seeded with the scan index)


def word_representation(descriptors: torch.Tensor, words: torch.Tensor) -> torch.Tensor:
    """Per-word representation float16 (C, D) of a scan from its descriptors float32 (N, D) and the vocabulary
    (C, D): each descriptor is assigned to its nearest word (largest dot product)."""
    assignment = (descriptors @ words.T).argmax(1)
    residuals = torch.zeros_like(words).index_add_(0, assignment, descriptors - words[assignment])
    used = torch.bincount(assignment, minlength=len(words)) > 0
    return (F.normalize(residuals, dim=-1) * used[:, None]).half()


def used_word_counts(representations: torch.Tensor, chunk: int = 64) -> torch.Tensor:
    """Number of words in use of each scan, float32 (N,), from representations float16 (C, N, D)."""
    counts = torch.zeros(representations.shape[1], device=representations.device)
    for start in range(0, representations.shape[0], chunk):
        norms = torch.linalg.vector_norm(representations[start:start + chunk], dim=2, dtype=torch.float32)
        counts += (norms > ACTIVE_NORM).float().sum(0)
    return counts


@torch.no_grad()
def similarities(queries: torch.Tensor, database: torch.Tensor, database_counts: torch.Tensor,
                 chunk: int = 128) -> torch.Tensor:
    """Match-kernel similarities float32 (Nq, Nd) between query representations float16 (C, Nq, D) and database
    representations float16 (C, Nd, D), whose word counts ``used_word_counts(database)`` are computed once per map.

    The per-word dot products run as batched matrix products over ``chunk`` words at a time.
    """
    query_counts = used_word_counts(queries)
    total = torch.zeros(queries.shape[1], database.shape[1], device=queries.device)
    for start in range(0, queries.shape[0], chunk):
        products = torch.bmm(queries[start:start + chunk], database[start:start + chunk].transpose(1, 2))
        total += products.float().clamp(min=0).pow(SELECTIVITY).sum(0)
    return total / query_counts.clamp(min=1).sqrt()[:, None] / database_counts.clamp(min=1).sqrt()[None, :]


def plain_cell_descriptors(coord: torch.Tensor, plain_features: torch.Tensor, scan_index: int,
                           cell_size: float) -> torch.Tensor:
    """Descriptors quantized by the plain-feature vocabulary (ablation): the unit mean plain feature float32 (C, D)
    of every occupied cell of ``cell_size``, at most ``PLAIN_CELL_LIMIT`` (random subset seeded with the scan index)."""
    first, inverse = grid_cells(coord, cell_size)
    means = cell_means(plain_features, inverse, len(first))
    if len(first) > PLAIN_CELL_LIMIT:
        means = means[random_subset(len(first), PLAIN_CELL_LIMIT, scan_index, means.device)]
    return means
