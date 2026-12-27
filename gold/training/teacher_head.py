"""Training of the "teacher + NetVLAD" ablation of Table V(a): the head of the method on the frozen teacher's features.

The head (``gold.models.NetVLADHead`` on 1386 input values) and its training recipe are those of the head on the
student (``gold.training.head``), with two differences forced by the teacher. Its input is the teacher's feature of
every 5 cm voxel, rebuilt from the teacher cache of the upright scans (``gold.training.teacher_cache``), and the scans
are not rotated: the cache holds upright scans only, and the teacher is not invariant to rotations. Validation is
upright only. The evaluation runs the teacher online on rotated scans.

The 1386 values of all voxels of a scan take about 250 MB on the GPU, so in training the head's forward pass of every
scan is recomputed during the backward pass (activation checkpointing) and only the per-level features stay in
memory. A triplet's per-level features take about 0.7 GB; each data-loading worker loads one triplet and the main
process groups them into batches.
"""
from dataclasses import dataclass
from itertools import islice
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
from torch.utils.data import DataLoader, Dataset

from gold.datasets.registry import UPRIGHT
from gold.datasets.sequence import Sequence
from gold.models.checkpoints import HEAD
from gold.models.head import NetVLADHead
from gold.models.student import TEACHER_DIM
from gold.training.common import EpochBatches, EpochItems, head_config, seed_everything
from gold.training.teacher_cache import FEATURE_KEYS, POOLING_KEYS, load_entry, require_cache, teacher_features
from gold.training.triplet_training import TripletConfig, TripletTrainer, finished, train_triplets
from gold.training.triplets import TripletScans, anchor_groups, batch_triplet_loss

WEIGHTS = "head.pt"
LEVEL_KEYS = FEATURE_KEYS + POOLING_KEYS
VALIDATION_BATCH = 8


@dataclass(frozen=True)
class TeacherHeadConfig(TripletConfig):
    learning_rate: float = 1e-4               # Adam


def _head_on_levels(head: NetVLADHead, *levels: torch.Tensor) -> torch.Tensor:
    """Global descriptor (not normalized) of a scan from its per-level teacher features (``LEVEL_KEYS`` order)."""
    entry = dict(zip(LEVEL_KEYS, levels))
    with torch.autocast("cuda", dtype=torch.bfloat16):
        features = teacher_features(entry, torch.arange(entry["feat_l0"].shape[0], device=entry["feat_l0"].device))
        return head(features).float()


def teacher_descriptors(head: NetVLADHead, entries: list[dict[str, torch.Tensor]], training: bool) -> torch.Tensor:
    """Unit global descriptors (B, D) of the scans whose cached teacher features (on the GPU) are given."""
    descriptors = []
    for entry in entries:
        levels = [entry[key] for key in LEVEL_KEYS]
        descriptors.append(checkpoint(_head_on_levels, head, *levels, use_reentrant=False) if training
                           else _head_on_levels(head, *levels))
    return F.normalize(torch.stack(descriptors), dim=-1)


def to_device(entries: list[dict[str, torch.Tensor]]) -> list[dict[str, torch.Tensor]]:
    return [{key: value.cuda(non_blocking=True) for key, value in entry.items()} for entry in entries]


class CachedScans(Dataset):
    """The cached teacher features of the scans ``indices`` of a KITTI sequence."""

    def __init__(self, sequence: str, indices: list[int], teacher_cache: Path | None = None):
        self.sequence, self.indices, self.teacher_cache = sequence, indices, teacher_cache

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, position: int) -> dict[str, torch.Tensor]:
        return load_entry(self.sequence, self.indices[position], self.teacher_cache, LEVEL_KEYS)


def cached_descriptors(head: NetVLADHead, workers: int, teacher_cache: Path | None = None):
    """``describe(sequence, mode, indices)`` for mining and validation; upright scans only (``mode`` must be
    upright)."""

    @torch.no_grad()
    def describe(sequence: str, mode: str = UPRIGHT, indices: list[int] | None = None) -> torch.Tensor:
        if mode != UPRIGHT:
            raise ValueError("the teacher cache holds upright scans only")
        indices = list(range(len(Sequence("kitti", sequence)))) if indices is None else indices
        loader = DataLoader(CachedScans(sequence, indices, teacher_cache), batch_size=VALIDATION_BATCH,
                            num_workers=workers, collate_fn=list)
        return torch.cat([teacher_descriptors(head, to_device(entries), training=False) for entries in loader])

    return describe


def training_step(head: NetVLADHead, optimizer: torch.optim.Optimizer, items: list, margin: float) -> float:
    """One Adam step on a batch of triplets of cached teacher features; returns the loss."""
    entries = to_device([entry for scans, _, _ in items for entry in scans])
    loss = batch_triplet_loss(teacher_descriptors(head, entries, training=True),
                              [(positives, negatives) for _, positives, negatives in items], margin)
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    optimizer.step()
    return loss.item()


def train_teacher_head(config: TeacherHeadConfig, out: Path, teacher_cache: Path | None = None) -> Path:
    """Trains the NetVLAD head on the cached teacher features (``teacher_cache``: root of the teacher cache, by default
    ``<work root>/cache/teacher``); returns the path of the head's weights, ``<out>/head.pt``."""
    if finished(out, WEIGHTS):
        print(f"{Path(out) / WEIGHTS} exists, nothing to do", flush=True)
        return Path(out) / WEIGHTS
    validation_count = config.validation_scans or len(Sequence("kitti", config.validation_sequence))
    require_cache(config.validation_sequence, range(validation_count), teacher_cache)
    for name in config.train_sequences:
        require_cache(name, range(len(Sequence("kitti", name))), teacher_cache)
    seed_everything(config.seed)
    groups = anchor_groups(config.train_sequences)
    head = NetVLADHead(TEACHER_DIM).cuda()
    optimizer = torch.optim.Adam(head.parameters(), lr=config.learning_rate)
    batches = EpochBatches(len(groups), config.batch_size, config.seed, config.epoch_steps)

    def epoch_batches(epoch: int, mined: dict):
        batches.set_epoch(epoch)
        loader = iter(DataLoader(
            TripletScans(groups, mined, config.triplets, config.seed,
                         lambda sequence, index, _: load_entry(sequence, index, teacher_cache, LEVEL_KEYS)),
            sampler=EpochItems(batches), batch_size=None, num_workers=config.workers,
            prefetch_factor=2 if config.workers > 0 else None))
        for _ in range(len(batches)):
            items = list(islice(loader, config.batch_size))
            yield items
            # Free this batch's shared memory (about 3 GB) before the next one is loaded.
            items.clear()

    trainer = TripletTrainer(
        trained=head, weights_kind=HEAD, weights_config=head_config(head), optimizer=optimizer,
        epoch_batches=epoch_batches,
        step=lambda items, _: training_step(head, optimizer, items, config.triplets.margin),
        describe=cached_descriptors(head, config.workers, teacher_cache), steps_per_epoch=batches.steps,
        validation_modes=(UPRIGHT,))
    print("head on the frozen teacher's cached features", flush=True)
    return train_triplets(trainer, config, groups, out, WEIGHTS)
