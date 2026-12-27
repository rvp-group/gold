"""Train the global-descriptor head (MLP + NetVLAD) on a frozen student (Sec. III-B, Fig. 3) on KITTI 03-10.

Defaults are the paper's: OverlapTransformer's triplets of OverlapNet's pairs, 6 positives and 6 negatives per
anchor, mined negatives from the second epoch on, an independent random rotation for every scan, Adam at 1e-4,
10 epochs of 3102 steps of 4 triplets; the epoch with the best upright AUC on KITTI 02 is kept
(gold/training/head.py). About 12 hours on an RTX 5090 with 12 data-loading processes. The input features of
KITTI 02-10 are computed and cached first if missing (about 29 GB, half an hour).

Writes <out>/head.pt (release format, gold.models.load_head) and <out>/log.csv (per epoch: loss, KITTI 02 AUC, F1,
R@1 and R@1% upright and tilted by 90 degrees). Resumable after every epoch: the same command continues from
<out>/resume.pt; a finished run is skipped.
"""
import argparse
from pathlib import Path

from gold.paths import work_root


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--student", type=Path, required=True, help="weights of the frozen student")
    parser.add_argument("--out", type=Path, default=None,
                        help="run directory (default: <work>/training/gold_head, work root $GOLD_WORK)")
    parser.add_argument("--seed", type=int, default=0, help="random seed (default: 0)")
    parser.add_argument("--workers", type=int, default=12, help="data-loading processes (default: 12)")
    quick = parser.add_argument_group("quick checks only")
    quick.add_argument("--epochs", type=int, default=10, help="epochs (default: 10)")
    quick.add_argument("--epoch-steps", type=int, default=None, help="steps per epoch (default: all anchor groups)")
    quick.add_argument("--validation-scans", type=int, default=None, help="first scans of KITTI 02 validated "
                                                                         "(default: all)")
    quick.add_argument("--train-sequences", nargs="+", default=None, help="KITTI training sequences (default: 03-10)")
    args = parser.parse_args()
    # Imported here, after the options are read, so that --help answers without loading PyTorch.
    from gold.training.head import HeadConfig, train_head
    options = dict(seed=args.seed, epochs=args.epochs, epoch_steps=args.epoch_steps,
                   validation_scans=args.validation_scans, workers=args.workers)
    if args.train_sequences:
        options["train_sequences"] = tuple(args.train_sequences)
    train_head(args.student, HeadConfig(**options), args.out or work_root() / "training" / "gold_head")


if __name__ == "__main__":
    main()
