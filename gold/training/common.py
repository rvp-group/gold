"""Pieces shared by the trainers: seeded epoch order, CSV logs, resumable run directories, weight files.

Random streams of a run (all derived from its ``seed``):

- network initialization and the networks' own randomness (serialization orders, drop-path): PyTorch's global
  generators, seeded once at the start (``seed_everything``) and saved with every resume state;
- order of the training items in epoch ``e``: ``np.random.default_rng((seed, e))``;
- every random choice made for training item ``i`` in epoch ``e`` (sensor mask, rotation, triplet members, voxel
  representatives): a generator of its own, ``np.random.default_rng((seed, e, i))``, plus NumPy's global generator
  seeded with the same key for the voxel representatives (``gold.geometry.voxel_grid.voxelize`` draws from it).

An item therefore gets the same draws whichever data-loading worker builds it. The GPU kernels of the networks are not
deterministic, so two runs with the same seed still differ slightly.
"""
import csv
import os
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Sampler

from gold.models.head import NetVLADHead


def seed_everything(seed: int) -> None:
    """Seeds PyTorch's CPU and CUDA generators (network initialization and the networks' own randomness)."""
    torch.manual_seed(seed)


def item_generator(seed: int, epoch: int, index: int) -> np.random.Generator:
    """The random stream of training item ``index`` in ``epoch``; also seeds NumPy's global generator with the same
    key, from which the voxelization draws its representative points."""
    key = (seed, epoch, index)
    np.random.seed(key)
    return np.random.default_rng(key)


class EpochBatches(Sampler):
    """Batches of ``(epoch, index)`` keys: a seeded random order of the items in every epoch, cut into batches of
    ``batch_size``, the last incomplete batch dropped. ``steps`` limits the batches of an epoch (quick checks);
    ``start`` skips the first batches of the epoch (a run resumed within an epoch)."""

    def __init__(self, size: int, batch_size: int, seed: int, steps: int | None = None):
        self.size, self.batch_size, self.seed = size, batch_size, seed
        self.steps = min(size // batch_size, steps) if steps else size // batch_size
        self.epoch, self.start = 0, 0

    def set_epoch(self, epoch: int, start: int = 0) -> None:
        self.epoch, self.start = epoch, start

    def __iter__(self):
        order = np.random.default_rng((self.seed, self.epoch)).permutation(self.size)
        for step in range(self.start, self.steps):
            yield [(self.epoch, int(index)) for index in order[step * self.batch_size:(step + 1) * self.batch_size]]

    def __len__(self) -> int:
        return self.steps - self.start


class EpochItems(Sampler):
    """The keys of ``EpochBatches`` one at a time, in the same order: for items too large to be batched inside a
    data-loading worker, which the main process then groups into batches."""

    def __init__(self, batches: EpochBatches):
        self.batches = batches

    def __iter__(self):
        return (key for batch in self.batches for key in batch)

    def __len__(self) -> int:
        return len(self.batches) * self.batches.batch_size


class CsvLog:
    """Appends rows to ``log.csv`` of a run; the header is written once."""

    def __init__(self, path: Path, fields: list[str]):
        self.path, self.fields = Path(path), fields
        if not self.path.exists():
            with open(self.path, "w", newline="") as handle:
                csv.writer(handle).writerow(fields)

    def write(self, row: dict) -> None:
        with open(self.path, "a", newline="") as handle:
            csv.DictWriter(handle, fieldnames=self.fields).writerow(row)


def save_state(path: Path, state: dict) -> None:
    """Writes a resume state atomically (temporary name, then rename)."""
    temporary = Path(path).with_name(Path(path).name + ".tmp")
    torch.save(state, temporary)
    os.replace(temporary, path)


def random_states() -> dict:
    return {"torch": torch.get_rng_state(), "cuda": torch.cuda.get_rng_state_all()}


def restore_random_states(states: dict) -> None:
    torch.set_rng_state(states["torch"])
    torch.cuda.set_rng_state_all(states["cuda"])


def load_state(path: Path) -> dict | None:
    """The resume state of a run, or None if the run has none yet."""
    return torch.load(path, map_location="cpu", weights_only=False) if Path(path).exists() else None


def head_config(head: NetVLADHead) -> dict:
    """The configuration of a NetVLAD head in its weight file (``gold.models.checkpoints.load_head``)."""
    return {"input_dim": head.mlp[0].in_features, "mlp_dim": head.mlp[2].out_features, "clusters": head.clusters,
            "descriptor_dim": head.projection.out_features}


def cpu_copy(module: torch.nn.Module) -> dict[str, torch.Tensor]:
    """A copy of the state dict of a module on the CPU (the weights of the best epoch so far)."""
    return {name: tensor.detach().cpu().clone() for name, tensor in module.state_dict().items()}


class Progress:
    """Prints the mean loss and the time per step every ``every`` steps."""

    def __init__(self, every: int, total: int):
        self.every, self.total = every, total
        self.losses, self.started = [], time.perf_counter()

    def step(self, step: int, epoch: int, loss: float, extra: str = "") -> None:
        self.losses.append(loss)
        if step % self.every == 0:
            seconds = (time.perf_counter() - self.started) / self.every
            print(f"epoch {epoch} step {step}/{self.total} | loss {np.mean(self.losses[-self.every:]):.4f}{extra} | "
                  f"{seconds:.2f} s/step", flush=True)
            self.started = time.perf_counter()

    def mean_since(self, count: int) -> float:
        """Mean of the last ``count`` losses (all of them if fewer)."""
        return float(np.mean(self.losses[-count:])) if self.losses else float("nan")
