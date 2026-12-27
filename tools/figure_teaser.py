"""Fig. 1 of the paper, the features of one scan upright and on its side (Sec. I).

One HeLiPR scan (Town01, Ouster OS2-128, frame 2500) and its copy tilted by 90 degrees about a horizontal axis,
described by the teacher and by the student, shown as range images of the upright scan colored by a principal
component analysis of each model's features (see gold.figures.teaser). Writes

    <work>/results/figures/fig_teaser.npz     the upright points (float16) and the color of every point in each strip
    <work>/results/figures/fig_teaser.pdf     the figure

Needs the GPU, the prepared HeLiPR data and Utonia's weights (--teacher or $GOLD_UTONIA_CKPT). Resumable: if the
.npz exists, only the figure is drawn.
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
    parser.add_argument("--force", action="store_true", help="compute the colors again")
    parser.add_argument("--png", type=Path, default=None, help="also write a PNG preview of the figure here")
    args = parser.parse_args()
    # Imported here, after the options are read, so that --help answers without loading PyTorch.
    from gold.figures import teaser
    output = (args.work_root or work_root()) / "results" / "figures"
    data_path, pdf_path = output / "fig_teaser.npz", output / "fig_teaser.pdf"

    if args.force or not data_path.exists():
        from gold.figures.point_features import PointFeatures
        start = time.time()
        print("loading the teacher and the student", flush=True)
        models = PointFeatures(args.student or weights_root() / "gold_student.pt", args.teacher)
        print(f"describing {teaser.DATASET}/{teaser.SEQUENCE} frame {teaser.FRAME}, upright and tilted by "
              f"{teaser.TILT_DEGREES:g} degrees", flush=True)
        teaser.save(teaser.compute(models), data_path)
        print(f"written {data_path} ({time.time() - start:.0f} s)", flush=True)
    teaser.draw(teaser.load(data_path), pdf_path, args.png)
    print(f"written {pdf_path}", flush=True)


if __name__ == "__main__":
    main()
