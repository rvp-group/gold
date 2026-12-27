"""Distill the student from the teacher (Sec. III-A, Fig. 2, Eq. 1) on KITTI 03-10.

Defaults are the paper's: sensor masks, random rotations (identity 0.2, about the vertical axis 0.2, uniform over
SO(3) 0.6), AdamW with a one-cycle schedule peaking at 2e-3, 30 epochs of 3224 steps of 4 scans, the final weights
kept (gold/training/distillation.py). About 7 hours on an RTX 5090 with 12 data-loading processes, about 11 GB of
GPU memory. Needs the teacher cache of KITTI 02-10 (tools/cache_teacher_features.py).

Writes <out>/student.pt (release format, gold.models.load_student) and <out>/log.csv (loss, and every 2000 steps the
cosine similarity to the teacher on 20 scans of KITTI 02, upright and tilted by 90 degrees). Resumable: the same
command continues from <out>/resume.pt; a finished run is skipped.

Variants of Table V(a): --no-sensor-masks gives the "no sensor masks" student; the two other runs of the
run spread used --voxel-shift (see docs/TRAINING.md).
"""
import argparse
from pathlib import Path

from gold.paths import work_root


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, default=None,
                        help="run directory (default: <work>/training/gold_student, work root $GOLD_WORK)")
    parser.add_argument("--teacher-cache", type=Path, default=None,
                        help="root of the teacher cache (default: <work>/cache/teacher)")
    parser.add_argument("--no-sensor-masks", action="store_true", help="no sensor masks (ablation)")
    parser.add_argument("--voxel-shift", action="store_true",
                        help="random offset of the voxel grid, up to one voxel per axis (run-spread runs)")
    parser.add_argument("--seed", type=int, default=0, help="random seed (default: 0)")
    parser.add_argument("--workers", type=int, default=12, help="data-loading processes (default: 12)")
    quick = parser.add_argument_group("quick checks only")
    quick.add_argument("--epochs", type=int, default=30, help="epochs (default: 30)")
    quick.add_argument("--epoch-steps", type=int, default=None, help="steps per epoch (default: all scans)")
    quick.add_argument("--validation-scans", type=int, default=20, help="scans of KITTI 02 validated (default: 20)")
    quick.add_argument("--validation-every", type=int, default=2000, help="steps between validations (default: 2000)")
    quick.add_argument("--train-sequences", nargs="+", default=None, help="KITTI training sequences (default: 03-10)")
    args = parser.parse_args()
    # Imported here, after the options are read, so that --help answers without loading PyTorch.
    from gold.training.distillation import DistillationConfig, distill
    options = dict(sensor_masks=not args.no_sensor_masks, voxel_shift=args.voxel_shift, seed=args.seed,
                   epochs=args.epochs, epoch_steps=args.epoch_steps, validation_scans=args.validation_scans,
                   validation_every=args.validation_every, workers=args.workers)
    if args.train_sequences:
        options["train_sequences"] = tuple(args.train_sequences)
    distill(DistillationConfig(**options), args.out or work_root() / "training" / "gold_student", args.teacher_cache)


if __name__ == "__main__":
    main()
