"""Distillation of the student from the teacher (Sec. III-A, Fig. 2, Eq. 1).

Every training scan of KITTI 03-10 is masked as another sensor would see it (``SensorMask``), rotated about the sensor
origin by a random rotation, and voxelized at 5 cm after the rotation. The student computes its features from the
input features of the masked, rotated scan; the projector maps the features of 16,384 random voxels to the
teacher's 1386 values, and the loss is the cosine distance to the teacher's feature of the same point in the full
upright scan, averaged over the five teacher levels and the voxels (Eq. 1). Optimization: AdamW with a one-cycle
schedule peaking at 2e-3, 30 epochs, batches of 4 scans; the final weights are kept.

Training rotations: the identity with probability 0.2, a uniform rotation about the vertical axis with probability
0.2, a rotation drawn uniformly over SO(3) otherwise (``gold.geometry.random_rotation``).

The input features of a training scan depend on the mask, so they are computed for every sample, in the data-loading
workers. These workers have no GPU: they run the input-feature function of the method on the CPU
(``invariant_features(..., device="cpu")``). Its values match those computed on the GPU up to float32 rounding,
except the log-anisotropy of about 0.1 % of the points, whose smallest covariance eigenvalue is at the level of the
float32 rounding of the covariance (nearly collinear or coplanar neighbors); there the two can differ by up to 0.7.

Validation: the cosine similarity to the teacher (one minus the loss) on the first 20 scans of KITTI 02, upright and
tilted by 90 degrees about a horizontal axis (the evaluation's ``tilt90``), without sensor masks, logged every 2000
steps. It selects nothing.

Variants of Table V(a): ``sensor_masks=False`` is "no sensor masks"; the two other runs of the run spread
were trained with ``voxel_shift=True``, a random offset of the voxel grid by up to one voxel along each axis.
"""
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from gold.datasets.frames import batch_frames, to_device
from gold.datasets.registry import KITTI_TRAIN, KITTI_VALIDATION, TILT90, UPRIGHT
from gold.datasets.sequence import Sequence
from gold.features.invariant import IN_CHANNELS, invariant_features, model_input
from gold.geometry.rotations import mode_rotation, random_rotation
from gold.geometry.voxel_grid import VOXEL_SIZE, voxelize
from gold.models.checkpoints import STUDENT, save_checkpoint
from gold.models.student import TEACHER_LEVEL_DIMS, Student, set_serialization_shuffle
from gold.training.augmentation import SensorMask
from gold.training.common import (CsvLog, EpochBatches, Progress, item_generator, load_state, random_states,
                                  restore_random_states, save_state, seed_everything)
from gold.training.teacher_cache import load_entry, point_targets, require_cache

VALIDATION_MODES = (UPRIGHT, TILT90)


@dataclass(frozen=True)
class DistillationConfig:
    sensor_masks: bool = True                 # False: the "no sensor masks" student of Table V(a)
    voxel_shift: bool = False                 # True: the two other runs of the run spread
    seed: int = 0
    epochs: int = 30
    batch_size: int = 4                       # scans per step
    peak_learning_rate: float = 2e-3          # AdamW, one-cycle schedule
    weight_decay: float = 5e-3
    warmup_fraction: float = 0.04             # share of the steps over which the learning rate rises to its peak
    initial_divisor: float = 10.0             # initial learning rate = peak / 10
    final_divisor: float = 100.0              # final learning rate = initial / 100
    gradient_clip: float = 1.0                # maximum norm of the gradient
    loss_voxels: int = 16384                  # voxels per scan in the loss
    p_identity: float = 0.2                   # training rotations: identity, rotation about the vertical axis,
    p_yaw: float = 0.2                        # otherwise uniform over SO(3)
    train_sequences: tuple = KITTI_TRAIN
    validation_sequence: str = KITTI_VALIDATION
    validation_scans: int = 20
    validation_every: int = 2000              # steps
    workers: int = 12                         # data-loading processes
    epoch_steps: int | None = None            # quick checks only: steps per epoch


class DistillationScans(Dataset):
    """Samples of the distillation: student input of a masked, rotated scan and the teacher targets of its loss voxels.

    Training items are ``(epoch, index)`` keys (``gold.training.common.EpochBatches``), each with its own random stream.
    Validation items (``training=False``) are scan indices: no mask, the rotation of ``mode`` for scan ``i``, voxel
    representatives and loss voxels seeded by ``i``.
    """

    def __init__(self, sequences: tuple, config: DistillationConfig, training: bool, mode: str = UPRIGHT,
                 teacher_cache: Path | None = None, limit: int | None = None):
        self.config, self.training, self.mode, self.teacher_cache = config, training, mode, teacher_cache
        self.mask = SensorMask()
        self.scans = [(sequence, index) for sequence in (Sequence("kitti", name) for name in sequences)
                      for index in range(len(sequence))]
        if limit is not None:
            self.scans = self.scans[:limit]

    def __len__(self) -> int:
        return len(self.scans)

    def __getitem__(self, key) -> dict[str, torch.Tensor]:
        if self.training:
            epoch, index = key
            return self.sample(index, item_generator(self.config.seed, epoch, index))
        return self.sample(key, np.random.default_rng(key), rotation=mode_rotation(self.mode, key), voxel_seed=key)

    def sample(self, index: int, rng: np.random.Generator, rotation: np.ndarray | None = None,
               voxel_seed: int | None = None) -> dict[str, torch.Tensor]:
        """The sample of scan ``index``. In training, the mask, the rotation, the grid offset and the loss voxels are
        drawn from ``rng`` in this order, and the voxel representatives from NumPy's global generator."""
        sequence, scan = self.scans[index]
        xyz = sequence.scan(scan)
        point_ids = np.arange(len(xyz))
        if self.training and self.config.sensor_masks:
            point_ids = np.where(self.mask(xyz, rng))[0]
        xyz = xyz[point_ids]
        if rotation is None:
            rotation = random_rotation(rng, self.config.p_identity, self.config.p_yaw)
        xyz = xyz @ rotation.T                                                 # about the sensor origin
        features = model_input(invariant_features(xyz, workers=1, device="cpu").numpy())
        if self.training and self.config.voxel_shift:
            xyz = xyz + rng.uniform(0, VOXEL_SIZE, size=3).astype(np.float32)
        voxels = voxelize(xyz, features, point_ids, seed=voxel_seed)
        count = voxels["coord"].shape[0]
        loss_index = np.sort(rng.choice(count, size=min(count, self.config.loss_voxels), replace=False))
        entry = load_entry(sequence.name, scan, self.teacher_cache)
        return {"coord": voxels["coord"], "grid_coord": voxels["grid_coord"], "feat": voxels["feat"],
                "loss_index": torch.from_numpy(loss_index),
                "target": point_targets(entry, voxels["point_id"].numpy()[loss_index])}


def collate(samples: list[dict]) -> dict[str, torch.Tensor]:
    """A batch of samples: the student input (``gold.datasets.frames.batch_frames``), the loss voxels as indices into
    the batch and their teacher targets."""
    batch = batch_frames(samples)
    starts = batch["offset"] - batch["sizes"]
    batch["loss_index"] = torch.cat([sample["loss_index"] + start for sample, start in zip(samples, starts)])
    batch["target"] = torch.cat([sample["target"] for sample in samples])
    return batch


def distillation_loss(projection: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Eq. (1): the cosine distance between the student's projection and the teacher's features, computed per teacher
    level (each level normalized on its own, so that the deep levels with large norms do not dominate), averaged over
    the voxels and the five levels."""
    loss = 0.0
    for student, teacher in zip(projection.split(TEACHER_LEVEL_DIMS, -1), target.float().split(TEACHER_LEVEL_DIMS, -1)):
        loss = loss + (1 - F.cosine_similarity(student, teacher, dim=-1)).mean()
    return loss / len(TEACHER_LEVEL_DIMS)


@torch.no_grad()
def teacher_cosine(student: Student, scans: DistillationScans) -> float:
    """Mean cosine similarity between the student's projection and the teacher's features on validation scans.

    Runs in float32 (spconv's bf16 kernels cannot be selected in eval mode), eval mode, serialization shuffle off;
    the student goes back to training afterwards."""
    student.eval()
    set_serialization_shuffle(student, False)
    values = []
    for index in range(len(scans)):
        batch = to_device(collate([scans[index]]))
        _, projection = student(batch, batch["loss_index"])
        values.append(1 - distillation_loss(projection.float(), batch["target"]).item())
    student.train()
    set_serialization_shuffle(student, True)
    return float(np.mean(values))


def training_step(student: Student, optimizer: torch.optim.Optimizer, batch: dict,
                  gradient_clip: float) -> tuple[float, float]:
    """One optimizer step in bf16 autocast; returns (loss, gradient norm before clipping)."""
    with torch.autocast("cuda", dtype=torch.bfloat16):
        _, projection = student(batch, batch["loss_index"])
    loss = distillation_loss(projection.float(), batch["target"])
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    norm = torch.nn.utils.clip_grad_norm_(student.parameters(), gradient_clip)
    optimizer.step()
    return loss.item(), norm.item()


def one_cycle(optimizer: torch.optim.Optimizer, peak, total_steps: int, warmup_fraction: float = 0.04,
              initial_divisor: float = 10.0, final_divisor: float = 100.0) -> torch.optim.lr_scheduler.OneCycleLR:
    """PyTorch's one-cycle schedule: cosine warm-up from peak / 10 over the first 4 % of the steps, cosine decay to
    peak / 1000; AdamW's first-moment coefficient cycles between 0.95 and 0.85 (PyTorch's defaults). ``peak`` is one
    value per parameter group or one for all."""
    return torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=peak, total_steps=total_steps, pct_start=warmup_fraction, anneal_strategy="cos",
        div_factor=initial_divisor, final_div_factor=final_divisor)


LOG_FIELDS = ["step", "epoch", "loss"] + [f"teacher_cosine_{mode}" for mode in VALIDATION_MODES]


def distill(config: DistillationConfig, out: Path, teacher_cache: Path | None = None) -> Path:
    """Trains a student; returns the path of its weights, ``<out>/student.pt``.

    The run directory holds ``log.csv`` and, while training, ``resume.pt`` (written at every validation and at the end
    of every epoch): running the same command again resumes from it. A finished run is skipped.
    """
    out = Path(out)
    weights = out / "student.pt"
    if weights.exists():
        print(f"{weights} exists, nothing to do", flush=True)
        return weights
    out.mkdir(parents=True, exist_ok=True)
    for name in config.train_sequences:
        require_cache(name, range(len(Sequence("kitti", name))), teacher_cache)
    require_cache(config.validation_sequence, range(config.validation_scans), teacher_cache)

    seed_everything(config.seed)
    train_scans = DistillationScans(config.train_sequences, config, training=True, teacher_cache=teacher_cache)
    validation = {mode: DistillationScans((config.validation_sequence,), config, training=False, mode=mode,
                                          teacher_cache=teacher_cache, limit=config.validation_scans)
                  for mode in VALIDATION_MODES}
    batches = EpochBatches(len(train_scans), config.batch_size, config.seed, config.epoch_steps)
    loader = DataLoader(train_scans, batch_sampler=batches, num_workers=config.workers, collate_fn=collate,
                        persistent_workers=config.workers > 0, prefetch_factor=2 if config.workers > 0 else None)
    student = Student(IN_CHANNELS).cuda()
    optimizer = torch.optim.AdamW(student.parameters(), lr=config.peak_learning_rate, weight_decay=config.weight_decay)
    total = config.epochs * batches.steps
    schedule = one_cycle(optimizer, config.peak_learning_rate, total, config.warmup_fraction, config.initial_divisor,
                         config.final_divisor)
    step, epoch = 0, 0
    state = load_state(out / "resume.pt")
    if state is not None:
        student.load_state_dict(state["student"])
        optimizer.load_state_dict(state["optimizer"])
        schedule.load_state_dict(state["schedule"])
        step, epoch = state["step"], state["epoch"]
        restore_random_states(state["random"])
        print(f"resuming at epoch {epoch}, step {step}", flush=True)
    print(f"distillation: {len(train_scans)} training scans, {batches.steps} steps per epoch, {total} steps | "
          f"{sum(p.numel() for p in student.parameters()) / 1e6:.2f} M parameters | {asdict(config)}", flush=True)

    log = CsvLog(out / "log.csv", LOG_FIELDS)
    progress = Progress(50, total)
    logged_step = step

    def save_resume() -> None:
        save_state(out / "resume.pt", {"student": student.state_dict(), "optimizer": optimizer.state_dict(),
                                       "schedule": schedule.state_dict(), "step": step, "epoch": epoch,
                                       "random": random_states(), "config": asdict(config)})

    def validate() -> None:
        nonlocal logged_step
        row = {"step": step, "epoch": epoch, "loss": f"{progress.mean_since(step - logged_step):.4f}"}
        row.update({f"teacher_cosine_{mode}": f"{teacher_cosine(student, scans):.4f}"
                    for mode, scans in validation.items()})
        log.write(row)
        logged_step = step
        print(f"  [validation @{step}] teacher cosine on KITTI {config.validation_sequence}: " +
              " | ".join(f"{mode} {row[f'teacher_cosine_{mode}']}" for mode in VALIDATION_MODES), flush=True)

    student.train()
    while epoch < config.epochs:
        batches.set_epoch(epoch, start=step - epoch * batches.steps)
        for batch in loader:
            loss, _ = training_step(student, optimizer, to_device(batch), config.gradient_clip)
            schedule.step()
            step += 1
            progress.step(step, epoch, loss, f" | lr {schedule.get_last_lr()[0]:.2e}")
            if step % config.validation_every == 0:
                validate()
                save_resume()
        epoch += 1
        save_resume()
    if logged_step < step:
        validate()
    save_checkpoint(weights, STUDENT, student.state_dict(), {"in_channels": IN_CHANNELS})
    (out / "resume.pt").unlink(missing_ok=True)
    print(f"student written to {weights}", flush=True)
    return weights
