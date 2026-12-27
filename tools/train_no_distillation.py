"""Train the "no distillation" ablation of Table V(a): the student's backbone and the head trained together from
scratch with the triplet recipe of the head, without any teacher.

Defaults are the paper's: sensor masks and random rotations as in the distillation, rotations phased in over the
first three epochs, AdamW with one-cycle schedules peaking at 1e-3 (backbone) and 1e-4 (head), 10 epochs of 3102
steps of 4 triplets, exact gradient cache over chunks of 6 scans; the epoch with the best upright AUC on KITTI 02 from
the fourth on is kept (gold/training/no_distillation.py). About 16 hours on an RTX 5090 with 12 data-loading
processes. The input features of KITTI 02-10, used by mining and validation, are computed and cached first if missing.

Writes <out>/network.pt (release format, gold.models.load_end_to_end) and <out>/log.csv. Resumable after every
epoch; a finished run is skipped.
"""
import argparse
from pathlib import Path

from gold.paths import work_root


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, default=None,
                        help="run directory (default: <work>/training/no_distillation, work root $GOLD_WORK)")
    parser.add_argument("--seed", type=int, default=0, help="random seed (default: 0)")
    parser.add_argument("--workers", type=int, default=12, help="data-loading processes (default: 12)")
    quick = parser.add_argument_group("quick checks only")
    quick.add_argument("--epochs", type=int, default=10, help="epochs (default: 10)")
    quick.add_argument("--rotation-warmup-epochs", type=int, default=3,
                       help="epochs over which the rotations are phased in (default: 3)")
    quick.add_argument("--epoch-steps", type=int, default=None, help="steps per epoch (default: all anchor groups)")
    quick.add_argument("--validation-scans", type=int, default=None, help="first scans of KITTI 02 validated "
                                                                         "(default: all)")
    quick.add_argument("--train-sequences", nargs="+", default=None, help="KITTI training sequences (default: 03-10)")
    args = parser.parse_args()
    # Imported here, after the options are read, so that --help answers without loading PyTorch.
    from gold.training.no_distillation import NoDistillationConfig, train_without_distillation
    options = dict(seed=args.seed, epochs=args.epochs, rotation_warmup_epochs=args.rotation_warmup_epochs,
                   epoch_steps=args.epoch_steps, validation_scans=args.validation_scans, workers=args.workers)
    if args.train_sequences:
        options["train_sequences"] = tuple(args.train_sequences)
    train_without_distillation(NoDistillationConfig(**options),
                               args.out or work_root() / "training" / "no_distillation")


if __name__ == "__main__":
    main()
