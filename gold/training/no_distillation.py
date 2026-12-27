"""Training of the "no distillation" ablation of Table V(a): the student's backbone and the global-descriptor head
trained together from scratch with the triplet recipe of the head, without any teacher.

The network (``gold.models.EndToEndNetwork``) sees its training scans as the distillation does: a random sensor mask in
the upright frame (``gold.training.augmentation.SensorMask``), a random rotation about the sensor origin, input
features computed on the kept points in the data-loading workers (on the CPU, as in ``gold.training.distillation``),
voxelization after the rotation. Optimization: AdamW (weight decay 5e-3) with a one-cycle schedule peaking at 1e-3 for
the backbone and 1e-4 for the head, gradient norm clipped at 1, ten epochs of four triplets per step.

Rotations are phased in over the first three epochs: all scans upright in the first epoch, then the probabilities move
linearly to those of the other trainers (identity 0.2, rotation about the vertical axis 0.2, uniform over SO(3) 0.6),
reached in the fourth epoch, and only epochs from the fourth on can be kept.

A step back-propagates through the backbone for the 52 scans of a batch, which do not fit in memory together, with
an exact two-pass gradient cache: a first pass computes all descriptors without gradients, the loss gives its
gradient with respect to every descriptor, and a second pass recomputes the scans six at a time with gradients and
back-propagates those cached gradients. Both passes of a chunk run from the same random state, so the serialization
orders and the drop-path draws of the two passes agree.

Validation and mining use the cached input features of the scans (``gold.features.ensure_input_features``) with the
network in inference mode.
"""
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from gold.datasets.frames import INPUT_KEYS, to_device
from gold.datasets.registry import UPRIGHT
from gold.datasets.sequence import Sequence
from gold.features.cache import ensure_input_features
from gold.features.invariant import invariant_features, model_input
from gold.geometry.rotations import random_rotation
from gold.geometry.voxel_grid import voxelize
from gold.models.checkpoints import END_TO_END
from gold.models.end_to_end import EndToEndNetwork
from gold.training.augmentation import SensorMask
from gold.training.common import EpochBatches, seed_everything
from gold.training.distillation import one_cycle
from gold.training.triplet_training import TripletConfig, TripletTrainer, finished, train_triplets
from gold.training.triplets import TripletScans, anchor_groups, batch_triplet_loss, collate_triplets
from gold.training.validation import sequence_descriptors

WEIGHTS = "network.pt"


@dataclass(frozen=True)
class NoDistillationConfig(TripletConfig):
    backbone_learning_rate: float = 1e-3      # peak of the one-cycle schedule (AdamW)
    head_learning_rate: float = 1e-4
    weight_decay: float = 5e-3
    warmup_fraction: float = 0.04             # share of the steps over which the learning rates rise to their peak
    gradient_clip: float = 1.0                # maximum norm of the gradient
    chunk: int = 6                            # scans per forward and backward pass of the gradient cache
    sensor_masks: bool = True
    p_identity: float = 0.2                   # rotations once phased in: identity, rotation about the vertical
    p_yaw: float = 0.2                        # axis, otherwise uniform over SO(3)
    rotation_warmup_epochs: int = 3           # epochs over which the rotations are phased in


def rotation_probabilities(config: NoDistillationConfig, epoch: int) -> tuple[float, float]:
    """(p_identity, p_yaw) of the rotations of ``epoch`` (from 1): all upright in epoch 1, the configured mix from
    epoch ``rotation_warmup_epochs + 1`` on, linear in between."""
    if config.rotation_warmup_epochs == 0:
        return config.p_identity, config.p_yaw
    ramp = min(1.0, (epoch - 1) / config.rotation_warmup_epochs)
    return 1.0 - ramp * (1.0 - config.p_identity), ramp * config.p_yaw


class MaskedRotatedScan:
    """Network input of a KITTI training scan: sensor mask, random rotation, input features of the kept points
    (CPU), voxelization after the rotation; the mask and the rotation are drawn from ``rng``, the voxel
    representatives from NumPy's global generator."""

    def __init__(self, sensor_masks: bool, p_identity: float, p_yaw: float):
        self.mask = SensorMask() if sensor_masks else None
        self.p_identity, self.p_yaw = p_identity, p_yaw
        self.sequences = {}

    def __call__(self, sequence: str, index: int, rng: np.random.Generator) -> dict[str, torch.Tensor]:
        if sequence not in self.sequences:
            self.sequences[sequence] = Sequence("kitti", sequence)
        xyz = self.sequences[sequence].scan(index)
        if self.mask is not None:
            xyz = xyz[self.mask(xyz, rng)]
        xyz = xyz @ random_rotation(rng, self.p_identity, self.p_yaw).T              # about the sensor origin
        features = model_input(invariant_features(xyz, workers=1, device="cpu").numpy())
        voxels = voxelize(xyz, features, np.arange(len(xyz)))
        return {key: voxels[key] for key in INPUT_KEYS}


def network_descriptors(network: EndToEndNetwork, workers: int):
    """``describe(sequence, mode, indices)`` for mining and validation: the network in inference mode on the cached
    input features, then back to training."""

    def describe(sequence: str, mode: str = UPRIGHT, indices: list[int] | None = None) -> torch.Tensor:
        network.set_inference(True)
        descriptors = sequence_descriptors(lambda batch: network(batch, 0, len(batch["sizes"])),
                                           Sequence("kitti", sequence), mode, workers, indices)
        network.set_inference(False)
        return descriptors

    return describe


def training_step(network: EndToEndNetwork, optimizer: torch.optim.Optimizer, batch: dict, step: int,
                  config: NoDistillationConfig) -> float:
    """One AdamW step with the two-pass gradient cache (see the module docstring); returns the loss.

    The random state of chunk ``c`` of step ``step`` is seeded with ``hash((step, c))``, inside a fork of PyTorch's
    generators so that the global random streams are left untouched."""
    count = len(batch["sizes"])
    chunks = [(first, min(first + config.chunk, count)) for first in range(0, count, config.chunk)]
    seeds = [hash((step, chunk)) & 0x7FFFFFFF for chunk in range(len(chunks))]
    with torch.no_grad():
        descriptors = []
        for (first, last), seed in zip(chunks, seeds):
            with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
                torch.manual_seed(seed)
                descriptors.append(network(batch, first, last))
    descriptors = torch.cat(descriptors).requires_grad_(True)
    loss = batch_triplet_loss(descriptors, batch["counts"], config.triplets.margin)
    loss.backward()
    optimizer.zero_grad(set_to_none=True)
    for (first, last), seed in zip(chunks, seeds):
        with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
            torch.manual_seed(seed)
            network(batch, first, last).backward(descriptors.grad[first:last])
    torch.nn.utils.clip_grad_norm_(network.parameters(), config.gradient_clip)
    optimizer.step()
    return loss.item()


def train_without_distillation(config: NoDistillationConfig, out: Path) -> Path:
    """Trains backbone and head together from scratch; returns the path of the network's weights,
    ``<out>/network.pt``."""
    if finished(out, WEIGHTS):
        print(f"{Path(out) / WEIGHTS} exists, nothing to do", flush=True)
        return Path(out) / WEIGHTS
    for name in (config.validation_sequence, *config.train_sequences):
        ensure_input_features(Sequence("kitti", name))
    seed_everything(config.seed)
    groups = anchor_groups(config.train_sequences)
    network = EndToEndNetwork().cuda()
    network.set_inference(False)
    optimizer = torch.optim.AdamW([{"params": network.backbone.parameters(), "lr": config.backbone_learning_rate},
                                   {"params": network.head.parameters(), "lr": config.head_learning_rate}],
                                  weight_decay=config.weight_decay)
    batches = EpochBatches(len(groups), config.batch_size, config.seed, config.epoch_steps)
    schedule = one_cycle(optimizer, [config.backbone_learning_rate, config.head_learning_rate],
                         config.epochs * batches.steps, config.warmup_fraction)

    def epoch_batches(epoch: int, mined: dict):
        p_identity, p_yaw = rotation_probabilities(config, epoch)
        print(f"epoch {epoch}: rotations with p_identity {p_identity:.2f}, p_yaw {p_yaw:.2f}", flush=True)
        batches.set_epoch(epoch)
        loader = DataLoader(TripletScans(groups, mined, config.triplets, config.seed,
                                         MaskedRotatedScan(config.sensor_masks, p_identity, p_yaw)),
                            batch_sampler=batches, num_workers=config.workers, collate_fn=collate_triplets,
                            prefetch_factor=2 if config.workers > 0 else None)
        return (to_device(batch) for batch in loader)

    head = network.head
    trainer = TripletTrainer(
        trained=network, weights_kind=END_TO_END,
        weights_config={"mlp_dim": head.mlp[2].out_features, "clusters": head.clusters,
                        "descriptor_dim": head.projection.out_features},
        optimizer=optimizer, epoch_batches=epoch_batches,
        step=lambda batch, step: training_step(network, optimizer, batch, step, config),
        describe=network_descriptors(network, config.workers), steps_per_epoch=batches.steps, schedule=schedule,
        first_selected_epoch=config.rotation_warmup_epochs + 1)
    print("backbone and head trained together, without distillation", flush=True)
    return train_triplets(trainer, config, groups, out, WEIGHTS)
