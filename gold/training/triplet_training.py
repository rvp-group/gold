"""The training loop shared by the three trainers of the triplet recipe: the head on the frozen student (Sec. III-B)
and, for Table V(a), the head on the frozen teacher and the network trained without distillation.

Every epoch: mined negatives from the second epoch on (``gold.training.triplets.mine_negatives``, from the current
weights), optimizer steps over a seeded random order of the anchor groups, four triplets per step, then a validation
pass on KITTI 02 (``gold.training.validation``). The weights of the epoch with the best upright AUC are kept.

The run directory holds ``log.csv`` and ``resume.pt``, written after every epoch with the weights of the best epoch so
far; running the same command again resumes after the last finished epoch. The weight file is written when the run
ends, so a run directory with a weight file and no ``resume.pt`` is finished and is skipped.
"""
import time
from collections.abc import Callable, Iterable
from dataclasses import asdict, dataclass, field
from pathlib import Path

import torch
from torch import nn

from gold.datasets.registry import KITTI_TRAIN, KITTI_VALIDATION, TILT90, UPRIGHT
from gold.models.checkpoints import save_checkpoint
from gold.training.common import (CsvLog, Progress, cpu_copy, load_state, random_states, restore_random_states,
                                  save_state)
from gold.training.triplets import AnchorGroup, TripletRecipe, mine_negatives
from gold.training.validation import format_metrics, metric_fields, validate, validation_overlaps

RESUME = "resume.pt"


@dataclass(frozen=True)
class TripletConfig:
    seed: int = 0
    epochs: int = 10
    batch_size: int = 4                         # triplets per step
    triplets: TripletRecipe = field(default_factory=TripletRecipe)
    train_sequences: tuple = KITTI_TRAIN
    validation_sequence: str = KITTI_VALIDATION
    validation_scans: int | None = None         # quick checks only: validate on the first scans of KITTI 02
    workers: int = 12                           # data-loading processes
    epoch_steps: int | None = None              # quick checks only: steps per epoch


@dataclass
class TripletTrainer:
    """What differs between the trainers."""
    trained: nn.Module                                          # its weights are the result of the run
    weights_kind: str                                           # kind and configuration of the weight file
    weights_config: dict
    optimizer: torch.optim.Optimizer
    epoch_batches: Callable[[int, dict], Iterable]              # (epoch, mined negatives) -> batches of the epoch
    step: Callable[[object, int], float]                        # (batch, index of the step) -> loss of the step
    describe: Callable[..., torch.Tensor]                       # (sequence, mode, indices) -> unit descriptors
    steps_per_epoch: int
    schedule: torch.optim.lr_scheduler.LRScheduler | None = None    # stepped after every optimizer step
    validation_modes: tuple = (UPRIGHT, TILT90)
    first_selected_epoch: int = 1                               # earlier epochs are validated but never kept


def finished(out: Path, weights_name: str) -> bool:
    """Whether a run directory holds its weight file and no resume state."""
    return (Path(out) / weights_name).exists() and not (Path(out) / RESUME).exists()


def train_triplets(trainer: TripletTrainer, config: TripletConfig, groups: list[AnchorGroup], out: Path,
                   weights_name: str) -> Path:
    """Runs (or resumes) the epochs of a trainer; returns the path of the weights of the best epoch."""
    if config.epochs < trainer.first_selected_epoch:
        raise ValueError(f"{config.epochs} epochs: the weights are kept from epoch {trainer.first_selected_epoch} on")
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    epoch, step, best, best_epoch, best_state = 0, 0, float("-inf"), 0, None
    state = load_state(out / RESUME)
    if state is not None:
        trainer.trained.load_state_dict(state["trained"])
        trainer.optimizer.load_state_dict(state["optimizer"])
        if trainer.schedule is not None:
            trainer.schedule.load_state_dict(state["schedule"])
        epoch, step, best, best_epoch, best_state = (state[key] for key in
                                                     ("epoch", "step", "best", "best_epoch", "best_state"))
        restore_random_states(state["random"])
        print(f"resuming after epoch {epoch}", flush=True)
    print(f"{len(groups)} anchor groups, {trainer.steps_per_epoch} steps per epoch | "
          f"{sum(p.numel() for p in trainer.trained.parameters() if p.requires_grad) / 1e6:.2f} M trained parameters | "
          f"{asdict(config)}", flush=True)
    log = CsvLog(out / "log.csv", ["epoch", "step", "loss", "mined_anchors"] + metric_fields(trainer.validation_modes))
    overlapping = validation_overlaps(config.validation_scans)
    progress = Progress(100, config.epochs * trainer.steps_per_epoch)
    while epoch < config.epochs:
        epoch += 1
        mined = {}
        if epoch > 1:
            started = time.perf_counter()
            mined = mine_negatives(groups, trainer.describe, config.triplets)
            print(f"mined negatives for {len(mined)} anchors in {time.perf_counter() - started:.0f} s", flush=True)
        for batch in trainer.epoch_batches(epoch, mined):
            loss = trainer.step(batch, step)
            if trainer.schedule is not None:
                trainer.schedule.step()
            step += 1
            progress.step(step, epoch, loss)
        results = validate(trainer.describe, config.validation_sequence, trainer.validation_modes, overlapping,
                           config.validation_scans)
        row = {"epoch": epoch, "step": step, "loss": f"{progress.mean_since(trainer.steps_per_epoch):.4f}",
               "mined_anchors": len(mined)}
        for mode, metrics in results.items():
            row.update(format_metrics(mode, metrics))
        log.write(row)
        print(f"  [validation on KITTI {config.validation_sequence} after epoch {epoch}] " + " | ".join(
            f"{mode}: AUC {row[f'{mode}_auc']} R@1 {row[f'{mode}_r1']}" for mode in trainer.validation_modes),
            flush=True)
        auc = float(row[f"{UPRIGHT}_auc"])
        if epoch >= trainer.first_selected_epoch and auc > best:
            best, best_epoch, best_state = auc, epoch, cpu_copy(trainer.trained)
        save_state(out / RESUME, {
            "trained": trainer.trained.state_dict(), "optimizer": trainer.optimizer.state_dict(),
            "schedule": trainer.schedule.state_dict() if trainer.schedule is not None else None, "epoch": epoch,
            "step": step, "best": best, "best_epoch": best_epoch, "best_state": best_state, "random": random_states(),
            "config": asdict(config)})
    weights = out / weights_name
    save_checkpoint(weights, trainer.weights_kind, best_state, trainer.weights_config)
    (out / RESUME).unlink()
    print(f"kept epoch {best_epoch} (KITTI {config.validation_sequence} upright AUC {best:.2f}): {weights}", flush=True)
    return weights
