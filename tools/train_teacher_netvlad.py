"""Train the "teacher + NetVLAD" ablation of Table V(a): the head of the method on the frozen teacher's features.

Same head and triplet recipe as tools/train_head.py, on the cached features of the upright scans (no rotations: the
teacher cache holds upright scans only), validated upright on KITTI 02 (gold/training/teacher_head.py). Needs the
teacher cache of KITTI 02-10 (tools/cache_teacher_features.py). About 8 hours on an RTX 5090 with 12 data-loading
processes; every epoch reads the teacher cache of KITTI 02-10 once (mining and validation). The loading processes
hand over triplets of about 0.7 GB through shared memory: 12 of them need about 24 GB, 2 fit in 8 GB
(docs/TRAINING.md).

Writes <out>/head.pt (release format, gold.models.load_head) and <out>/log.csv. Resumable after every epoch; a
finished run is skipped.
"""
import argparse
from pathlib import Path

from gold.paths import work_root


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, default=None,
                        help="run directory (default: <work>/training/teacher_netvlad_head, work root $GOLD_WORK)")
    parser.add_argument("--teacher-cache", type=Path, default=None,
                        help="root of the teacher cache (default: <work>/cache/teacher)")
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
    from gold.training.teacher_head import TeacherHeadConfig, train_teacher_head
    options = dict(seed=args.seed, epochs=args.epochs, epoch_steps=args.epoch_steps,
                   validation_scans=args.validation_scans, workers=args.workers)
    if args.train_sequences:
        options["train_sequences"] = tuple(args.train_sequences)
    train_teacher_head(TeacherHeadConfig(**options), args.out or work_root() / "training" / "teacher_netvlad_head",
                       args.teacher_cache)


if __name__ == "__main__":
    main()
