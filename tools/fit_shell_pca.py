"""Fit the per-shell PCA basis of the shell-context descriptors of a student (Sec. III-B) on KITTI 03-10.

For 25 evenly spaced upright scans of each training sequence and 500 random keypoints per scan, the shell means of
the six shells are collected; the basis of each shell is the mean and the 32 principal axes of its non-empty shell
means (see gold/retrieval/fitting.py). The released weights/shell_pca.pt was fitted this way for the released
student. Writes a weight file in the release format (gold.models.load_shell_pca); a few minutes on the GPU. The
input features of the scans are computed and cached on first use.
"""
import argparse
from pathlib import Path

from gold.paths import weights_root, work_root


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--student", type=Path, default=None, help="student weights (default: gold_student.pt)")
    parser.add_argument("--head", type=Path, default=None, help="head weights (default: gold_head.pt)")
    parser.add_argument("--out", type=Path, default=None,
                        help="output weight file (default: <work>/fits/shell_pca.pt)")
    parser.add_argument("--workers", type=int, default=4, help="processes loading the scans")
    parser.add_argument("--force", action="store_true", help="fit again if the output exists")
    args = parser.parse_args()
    out = args.out or work_root() / "fits" / "shell_pca.pt"
    if out.exists() and not args.force:
        print(f"{out} exists (--force fits again)")
        return
    # Imported here, after the options are read, so that --help answers without loading PyTorch.
    from gold.datasets import Sequence
    from gold.datasets.registry import KITTI_TRAIN
    from gold.models import load_frozen_student, load_head, save_checkpoint
    from gold.models.checkpoints import SHELL_PCA
    from gold.retrieval.fitting import principal_axes, shell_mean_samples
    from gold.retrieval.shell_context import ShellConfig
    extractor = load_frozen_student(args.student or weights_root() / "gold_student.pt")
    head = load_head(args.head or weights_root() / "gold_head.pt")
    shells = ShellConfig()
    samples = shell_mean_samples(extractor, head, [Sequence("kitti", name) for name in KITTI_TRAIN], shells,
                                 args.workers)
    basis = principal_axes(samples, shells.dimensions)
    for shell, (count, variances) in enumerate(zip((len(part) for part in samples), basis["variances"])):
        kept = float(variances[:shells.dimensions].sum() / variances.sum())
        print(f"shell {shell + 1} (outer radius {shells.radii[shell]:g} m): {count} samples, "
              f"{shells.dimensions} axes keep {kept:.3f} of the variance", flush=True)
    save_checkpoint(out, SHELL_PCA, {"mean": basis["mean"], "axes": basis["axes"]},
                    {"radii": list(shells.radii), "cell_size": shells.cell_size, "dimensions": shells.dimensions})
    print(f"wrote {out}", flush=True)


if __name__ == "__main__":
    main()
