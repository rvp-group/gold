"""Training of the global-descriptor head on the frozen student (Sec. III-B, Fig. 3).

Only the head (MLP + NetVLAD, ``gold.models.NetVLADHead``) is trained, with the triplet recipe of
``gold.training.triplets`` on OverlapNet's pairs of KITTI 03-10: Adam at 1e-4, four triplets (4 x 13 scans) per step,
ten epochs, mined negatives from the second epoch on (``gold.training.triplet_training``). Every scan of every triplet
gets its own random rotation: the identity with probability 0.2, a uniform rotation about the vertical axis with
probability 0.2, a rotation drawn uniformly over SO(3) otherwise (``gold.geometry.random_rotation``). A scan is
voxelized after its rotation and carries its cached input features, which are computed for every training and
validation scan before the first epoch (``gold.features.ensure_input_features``).

The frozen student runs with its serialization shuffle on for the training batches and off for mining and validation.
After every epoch the head is validated on KITTI 02, upright and tilted by 90 degrees; the epoch with the best upright
AUC is kept. The same trainer gives the heads of the other students of Table V(a).
"""
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from gold.datasets.frames import INPUT_KEYS, to_device
from gold.datasets.registry import UPRIGHT
from gold.datasets.sequence import Sequence
from gold.features.cache import ensure_input_features, load_input_features
from gold.features.invariant import model_input
from gold.geometry.rotations import random_rotation
from gold.geometry.voxel_grid import voxelize
from gold.models.checkpoints import HEAD, load_frozen_student
from gold.models.head import NetVLADHead, global_descriptors
from gold.models.student import FEATURE_DIM, FrozenStudent, set_serialization_shuffle
from gold.training.common import EpochBatches, head_config, seed_everything
from gold.training.triplet_training import TripletConfig, TripletTrainer, finished, train_triplets
from gold.training.triplets import TripletScans, anchor_groups, batch_triplet_loss, collate_triplets
from gold.training.validation import sequence_descriptors

WEIGHTS = "head.pt"


@dataclass(frozen=True)
class HeadConfig(TripletConfig):
    learning_rate: float = 1e-4               # Adam
    p_identity: float = 0.2                   # rotations: identity, rotation about the vertical axis,
    p_yaw: float = 0.2                        # otherwise uniform over SO(3)


class RotatedScan:
    """Student input of a KITTI scan under a random rotation drawn from ``rng``: cached input features, voxelized
    after the rotation, the voxel representatives drawn from NumPy's global generator."""

    def __init__(self, p_identity: float, p_yaw: float):
        self.p_identity, self.p_yaw = p_identity, p_yaw
        self.sequences = {}

    def __call__(self, sequence: str, index: int, rng: np.random.Generator) -> dict[str, torch.Tensor]:
        if sequence not in self.sequences:
            self.sequences[sequence] = Sequence("kitti", sequence)
        scans = self.sequences[sequence]
        rotation = random_rotation(rng, self.p_identity, self.p_yaw)
        xyz = scans.scan(index)
        voxels = voxelize(xyz @ rotation.T, model_input(load_input_features(scans, index)), np.arange(len(xyz)))
        return {key: voxels[key] for key in INPUT_KEYS}


def student_descriptors(extractor: FrozenStudent, head: NetVLADHead, workers: int):
    """``describe(sequence, mode, indices)`` for mining and validation: global descriptors of KITTI scans from the
    frozen student (serialization shuffle off, then back on for training) and the head being trained."""

    def describe(sequence: str, mode: str = UPRIGHT, indices: list[int] | None = None) -> torch.Tensor:
        set_serialization_shuffle(extractor.backbone, False)
        descriptors = sequence_descriptors(lambda batch: global_descriptors(head, extractor(batch)),
                                           Sequence("kitti", sequence), mode, workers, indices)
        set_serialization_shuffle(extractor.backbone, True)
        return descriptors

    return describe


def training_step(extractor: FrozenStudent, head: NetVLADHead, optimizer: torch.optim.Optimizer, batch: dict,
                  margin: float) -> float:
    """One Adam step of the head on a batch of triplets (on the GPU); returns the loss."""
    loss = batch_triplet_loss(global_descriptors(head, extractor(batch)), batch["counts"], margin)
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    optimizer.step()
    return loss.item()


def train_head(student: Path, config: HeadConfig, out: Path) -> Path:
    """Trains a NetVLAD head on a frozen student (a weight file of kind "student"); returns the path of the head's
    weights, ``<out>/head.pt``."""
    if finished(out, WEIGHTS):
        print(f"{Path(out) / WEIGHTS} exists, nothing to do", flush=True)
        return Path(out) / WEIGHTS
    for name in (config.validation_sequence, *config.train_sequences):
        ensure_input_features(Sequence("kitti", name))
    seed_everything(config.seed)
    groups = anchor_groups(config.train_sequences)
    extractor = load_frozen_student(student)
    head = NetVLADHead(FEATURE_DIM).cuda()
    optimizer = torch.optim.Adam(head.parameters(), lr=config.learning_rate)
    batches = EpochBatches(len(groups), config.batch_size, config.seed, config.epoch_steps)
    scan_input = RotatedScan(config.p_identity, config.p_yaw)

    def epoch_batches(epoch: int, mined: dict):
        set_serialization_shuffle(extractor.backbone, True)
        batches.set_epoch(epoch)
        loader = DataLoader(TripletScans(groups, mined, config.triplets, config.seed, scan_input),
                            batch_sampler=batches, num_workers=config.workers, collate_fn=collate_triplets,
                            prefetch_factor=2 if config.workers > 0 else None)
        return (to_device(batch) for batch in loader)

    trainer = TripletTrainer(
        trained=head, weights_kind=HEAD, weights_config=head_config(head), optimizer=optimizer,
        epoch_batches=epoch_batches,
        step=lambda batch, _: training_step(extractor, head, optimizer, batch, config.triplets.margin),
        describe=student_descriptors(extractor, head, config.workers), steps_per_epoch=batches.steps)
    print(f"head on the frozen student {student}", flush=True)
    return train_triplets(trainer, config, groups, out, WEIGHTS)
