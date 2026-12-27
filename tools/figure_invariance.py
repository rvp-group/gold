"""Fig. 5 of the paper, features under rotation (Sec. IV-B).

For 35 scans of Newer College, the Oxford forests, HeLiPR and NTU VIRAL, the per-point cosine between the features
of the scan and of a copy tilted about a horizontal axis by 15 to 180 degrees, or shifted by half a voxel, for the
teacher and for the student (in the teacher's space), and the cosine of the student's global descriptors of the scan
and of the copy (see gold.figures.invariance). Writes

    <work>/results/figures/fig_invariance.csv     one row per scan and perturbation
    <work>/results/figures/fig_invariance.pdf     the figure

Needs the GPU, the prepared datasets and Utonia's weights (--teacher or $GOLD_UTONIA_CKPT); the student's input
features are computed on the fly, no cache is needed. Resumable: the scans already in the CSV are not measured
again, and once all are there only the figure is drawn.
"""
import argparse
import time
from pathlib import Path

from gold.paths import weights_root, work_root


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--work-root", type=Path, default=None, help="work root (default: $GOLD_WORK)")
    parser.add_argument("--teacher", type=Path, default=None, help="Utonia's utonia.pth (default: $GOLD_UTONIA_CKPT)")
    parser.add_argument("--student", type=Path, default=None, help="student weights (default: gold_student.pt)")
    parser.add_argument("--head", type=Path, default=None, help="NetVLAD head weights (default: gold_head.pt)")
    parser.add_argument("--force", action="store_true", help="measure every scan again")
    parser.add_argument("--png", type=Path, default=None, help="also write a PNG preview of the figure here")
    args = parser.parse_args()
    # Imported here, after the options are read, so that --help answers without loading PyTorch.
    from gold.figures import invariance
    output = (args.work_root or work_root()) / "results" / "figures"
    csv_path, pdf_path = output / "fig_invariance.csv", output / "fig_invariance.pdf"
    if args.force and csv_path.exists():
        csv_path.unlink()

    def models():
        from gold.figures.point_features import PointFeatures
        print("loading the teacher, the student and the head", flush=True)
        return PointFeatures(args.student or weights_root() / "gold_student.pt", args.teacher,
                             args.head or weights_root() / "gold_head.pt")

    start = time.time()
    rows = invariance.compute(csv_path, models)
    print(f"{len(rows)} rows in {csv_path} ({time.time() - start:.0f} s)", flush=True)
    print(invariance.summary(rows), flush=True)
    invariance.draw(rows, pdf_path, args.png)
    print(f"written {pdf_path}", flush=True)


if __name__ == "__main__":
    main()
