"""Cache the teacher's features of the KITTI training and validation scans (Sec. III-A), once, before the distillation
and the "teacher + NetVLAD" ablation.

The frozen teacher (Utonia) runs on every upright scan of KITTI 02-10 and its five encoder levels are stored per scan
(gold/training/teacher_cache.py): about 52 MB per scan, about 910 GB for the 17,559 scans, about 0.3 s per scan on
an RTX 5090 (1.5 hours in all). Needs the teacher's weights, utonia.pth (docs/TRAINING.md). Resumable: scans already
cached are skipped.
"""
import argparse
from pathlib import Path

from gold.datasets.registry import KITTI_TRAIN, KITTI_VALIDATION


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--sequence", nargs="+", default=[KITTI_VALIDATION, *KITTI_TRAIN],
                        help="KITTI sequences (default: 02 to 10)")
    parser.add_argument("--teacher", type=Path, default=None,
                        help="Utonia's weights, utonia.pth (default: $GOLD_UTONIA_CKPT)")
    parser.add_argument("--teacher-cache", type=Path, default=None,
                        help="root of the teacher cache (default: <work>/cache/teacher, work root $GOLD_WORK)")
    parser.add_argument("--workers", type=int, default=4, help="processes preparing the teacher's input")
    parser.add_argument("--limit", type=int, default=None, help="quick checks only: the first scans of each sequence")
    args = parser.parse_args()
    # Imported here, after the options are read, so that --help answers without loading PyTorch.
    from gold.models.teacher import Teacher
    from gold.training.teacher_cache import build_teacher_cache, cache_root
    teacher = Teacher(args.teacher)
    print(f"teacher cache under {cache_root(args.teacher_cache)}", flush=True)
    for sequence in args.sequence:
        computed = build_teacher_cache(sequence, teacher, args.teacher_cache, args.workers, args.limit)
        print(f"KITTI {sequence}: {computed} scans computed", flush=True)


if __name__ == "__main__":
    main()
