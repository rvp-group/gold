"""Add the KITTI files of OverlapTransformer, OverlapNet and SemanticKITTI to the data root and check all of KITTI.

    python tools/prepare_kitti.py [--data-root <dir>] [--loop-gt FILE] [--pairs FILE] [--labels FILE]

First extract the KITTI odometry benchmark (velodyne, calibration and poses) to <data root>/kitti, as described in
docs/DATASETS.md. Then:
  --loop-gt  loop_gt_seq00_0.3overlap_inactive.npz (OverlapTransformer), needed to evaluate on 00
  --pairs    train_set_from_overlapnet.zip (OverlapNet training pairs), needed to train
  --labels   data_odometry_labels.zip (SemanticKITTI; only the poses are extracted), needed to train
Every file is checked against the one the paper used; running again is safe. Without options, only checks.
"""
import argparse
import sys
from pathlib import Path

from gold.datasets.prepare import kitti
from gold.paths import data_root


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-root", type=Path, default=None, help="data root (default: $GOLD_DATA)")
    parser.add_argument("--loop-gt", type=Path, help=kitti.LOOP_GROUND_TRUTH)
    parser.add_argument("--pairs", type=Path, help="train_set_from_overlapnet.zip")
    parser.add_argument("--labels", type=Path, help="data_odometry_labels.zip")
    args = parser.parse_args()
    directory = (args.data_root or data_root()) / "kitti"
    if args.loop_gt:
        kitti.install_loop_ground_truth(directory, args.loop_gt)
        print(f"loop ground truth installed in {directory / 'loop_gt'}", flush=True)
    if args.pairs:
        kitti.install_training_pairs(directory, args.pairs)
        print(f"OverlapNet training pairs installed in {directory / 'overlapnet'}", flush=True)
    if args.labels:
        kitti.install_semantic_kitti_poses(directory, args.labels)
        print(f"SemanticKITTI poses installed in {directory / 'sequences'}/<XX>/poses.txt", flush=True)
    evaluation, training = kitti.check(directory)
    sys.exit(0 if evaluation or training else 1)


if __name__ == "__main__":
    main()
