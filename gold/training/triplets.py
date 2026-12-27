"""The triplet recipe of the global-descriptor heads (Sec. III-B): OverlapTransformer's training pairs, mined negatives
and a triplet loss on the hardest positive.

Training pairs: OverlapNet's pairs of KITTI 03-10 (scan i, scan j, overlap), as OverlapTransformer trains on them. A
pair is positive when its overlap exceeds 0.3, negative otherwise; grouped by anchor (sequence, scan i), every anchor
with at least one positive and one negative is a training item ("anchor group"). The pairs of all sequences are
shuffled with a fixed seed before grouping, which fixes the order of the groups and of their members.

A triplet of an anchor group holds up to 6 positives and 6 negatives drawn without replacement. From the second epoch
on, up to half of the negatives are drawn from the anchor's mined negatives: the 10 scans of its sequence nearest to
it in descriptor space (upright scans, current head) among those at least 25 m away; the others from its pair
negatives.

Loss: per anchor, the distance to the hardest positive (the farthest from the anchor) plus a margin of 0.5 is compared
with the distance to every negative, and the excesses (a hinge at zero) are summed over the negatives; the loss of a
batch is the mean over its anchors. Distances are Euclidean, not squared, between unit descriptors.
"""
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset

from gold.datasets.frames import batch_frames
from gold.datasets.sequence import kitti_training_pairs, kitti_training_poses
from gold.training.common import item_generator

OVERLAP_THRESHOLD = 0.3
PAIR_SHUFFLE_SEED = 42


@dataclass(frozen=True)
class TripletRecipe:
    positives: int = 6                  # per anchor
    negatives: int = 6                  # per anchor; up to half of them mined
    margin: float = 0.5
    mined_candidates: int = 10          # mined negatives kept per anchor
    negative_distance: float = 25.0     # meters: mined negatives lie at least this far from the anchor


@dataclass(frozen=True)
class AnchorGroup:
    sequence: str                       # KITTI sequence
    anchor: int                         # scan index
    positives: list                     # scans whose overlap with the anchor exceeds 0.3
    negatives: list                     # the other scans paired with the anchor


def anchor_groups(sequences: tuple, data: Path | None = None) -> list[AnchorGroup]:
    """The anchor groups of OverlapNet's pairs of ``sequences``, in the order of the training recipe."""
    rows = []
    for sequence in sequences:
        rows += [(sequence, int(i), int(j), float(overlap)) for i, j, overlap in kitti_training_pairs(sequence, data)]
    np.random.default_rng(PAIR_SHUFFLE_SEED).shuffle(rows)
    positives, negatives = {}, {}
    for sequence, anchor, other, overlap in rows:
        (positives if overlap > OVERLAP_THRESHOLD else negatives).setdefault((sequence, anchor), []).append(other)
    return [AnchorGroup(sequence, anchor, positives[(sequence, anchor)], negatives[(sequence, anchor)])
            for sequence, anchor in positives if (sequence, anchor) in negatives]


def draw_triplet(group: AnchorGroup, mined: dict, recipe: TripletRecipe,
                 rng: np.random.Generator) -> tuple[list[int], list[int]]:
    """(positives, negatives) of one triplet of ``group``: positives first, then the mined negatives, then pair
    negatives that were not already drawn, in this order from ``rng``."""
    positives = list(rng.choice(group.positives, size=min(recipe.positives, len(group.positives)), replace=False))
    hard = mined.get((group.sequence, group.anchor), [])
    hard_count = min(len(hard), recipe.negatives // 2)
    negatives = list(rng.choice(hard, size=hard_count, replace=False)) if hard_count else []
    pool = [scan for scan in group.negatives if scan not in negatives]
    negatives += list(rng.choice(pool, size=min(recipe.negatives - hard_count, len(pool)), replace=False))
    return [int(scan) for scan in positives], [int(scan) for scan in negatives]


class TripletScans(Dataset):
    """Training items of the triplet recipe: for the key ``(epoch, i)``, a triplet of anchor group ``i`` and the
    input of each of its scans, the anchor first, then the positives, then the negatives.

    The triplet members and then, scan after scan, the randomness of each scan's input are drawn from the item's own
    generator (``gold.training.common.item_generator``). ``scan_input(sequence, scan, rng)`` builds the input of one
    scan. Returns (inputs, number of positives, number of negatives).
    """

    def __init__(self, groups: list[AnchorGroup], mined: dict, recipe: TripletRecipe, seed: int,
                 scan_input: Callable[[str, int, np.random.Generator], object]):
        self.groups, self.mined, self.recipe, self.seed, self.scan_input = groups, mined, recipe, seed, scan_input

    def __len__(self) -> int:
        return len(self.groups)

    def __getitem__(self, key: tuple[int, int]) -> tuple[list, int, int]:
        epoch, index = key
        return self.sample(index, item_generator(self.seed, epoch, index))

    def sample(self, index: int, rng: np.random.Generator) -> tuple[list, int, int]:
        group = self.groups[index]
        positives, negatives = draw_triplet(group, self.mined, self.recipe, rng)
        inputs = [self.scan_input(group.sequence, scan, rng) for scan in [group.anchor] + positives + negatives]
        return inputs, len(positives), len(negatives)


def collate_triplets(items: list[tuple[list, int, int]]) -> dict:
    """A batch of triplets whose scan inputs are student inputs: all scans concatenated (``batch_frames``) and the
    (positives, negatives) of every triplet in ``counts``."""
    batch = batch_frames([scan for scans, _, _ in items for scan in scans])
    batch["counts"] = [(positives, negatives) for _, positives, negatives in items]
    return batch


def triplet_loss(anchor: torch.Tensor, positives: torch.Tensor, negatives: torch.Tensor, margin: float) -> torch.Tensor:
    """Loss of one anchor (D,) with its positives (P, D) and negatives (N, D)."""
    positive_distance = (positives - anchor).norm(dim=1)
    negative_distance = (negatives - anchor).norm(dim=1)
    return F.relu(margin + positive_distance.max() - negative_distance).sum()


def batch_triplet_loss(descriptors: torch.Tensor, counts: list[tuple[int, int]], margin: float) -> torch.Tensor:
    """Mean loss of the triplets of a batch; ``descriptors`` holds, triplet after triplet, the anchor, its positives
    and its negatives, and ``counts`` the (positives, negatives) of every triplet."""
    loss, start = 0.0, 0
    for positives, negatives in counts:
        loss = loss + triplet_loss(descriptors[start], descriptors[start + 1:start + 1 + positives],
                                   descriptors[start + 1 + positives:start + 1 + positives + negatives], margin)
        start += 1 + positives + negatives
    return loss / len(counts)


@torch.no_grad()
def mine_negatives(groups: list[AnchorGroup], describe: Callable[[str], torch.Tensor], recipe: TripletRecipe,
                   data: Path | None = None) -> dict:
    """{(sequence, anchor): mined negatives} for every anchor of ``groups``.

    ``describe(sequence)`` returns the descriptors (n, D) of every scan of a KITTI sequence, upright. The candidates of
    an anchor are the scans at least ``negative_distance`` from it (ground-truth positions), ranked by descriptor
    distance; the ``mined_candidates`` nearest are kept.
    """
    anchors_of = {}
    for group in groups:
        anchors_of.setdefault(group.sequence, set()).add(group.anchor)
    mined = {}
    for sequence, anchors in anchors_of.items():
        descriptors = describe(sequence)
        positions = kitti_training_poses(sequence, data)[:, :3, 3]
        anchors = np.array(sorted(anchors))
        distance = torch.cdist(descriptors[anchors], descriptors).cpu().numpy()
        far = np.linalg.norm(positions[anchors][:, None] - positions[None], axis=-1) >= recipe.negative_distance
        distance[~far] = np.inf
        nearest = np.argsort(distance, axis=1)[:, :recipe.mined_candidates]
        for row, anchor in enumerate(anchors):
            mined[(sequence, int(anchor))] = [int(scan) for scan in nearest[row] if np.isfinite(distance[row, scan])]
    return mined
