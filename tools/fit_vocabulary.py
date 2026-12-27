"""Fit a vocabulary of the match kernel of the second list (Sec. III-C) on KITTI 03-10, by spherical k-means.

--features shell_context (the method): 500 random shell-context descriptors from each 16th upright scan, 1024 words;
needs the shell PCA basis of the same student (tools/fit_shell_pca.py). --features plain_cells (two ablation rows of
Table V): 500 random 0.5 m cells, unit mean plain local feature, from each 16th upright scan, 256 words. See
gold/retrieval/fitting.py. Writes a weight file in the release format (gold.models.load_vocabulary); a few minutes on
the GPU. The input features of the scans are computed and cached on first use.
"""
import argparse
from pathlib import Path

from gold.datasets import Sequence
from gold.datasets.registry import KITTI_TRAIN
from gold.models import load_frozen_student, load_head, load_shell_pca, save_checkpoint
from gold.models.checkpoints import VOCABULARY
from gold.paths import weights_root, work_root
from gold.pipeline.representation import PLAIN_CELLS, SHELL_CONTEXT, DescriptionConfig
from gold.retrieval.fitting import PLAIN_CELL_WORDS, SHELL_CONTEXT_WORDS, plain_cell_samples, \
    shell_context_samples, spherical_kmeans


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--features", default=SHELL_CONTEXT, choices=(SHELL_CONTEXT, PLAIN_CELLS),
                        help="descriptors the words quantize (default: shell_context)")
    parser.add_argument("--student", type=Path, default=None, help="student weights (default: gold_student.pt)")
    parser.add_argument("--head", type=Path, default=None, help="head weights (default: gold_head.pt)")
    parser.add_argument("--shell-pca", type=Path, default=None,
                        help="shell PCA basis of the student, for shell_context (default: shell_pca.pt)")
    parser.add_argument("--out", type=Path, default=None,
                        help="output weight file (default: <work>/fits/<features>_vocabulary.pt)")
    parser.add_argument("--workers", type=int, default=4, help="processes loading the scans")
    parser.add_argument("--force", action="store_true", help="fit again if the output exists")
    args = parser.parse_args()
    out = args.out or work_root() / "fits" / f"{args.features}_vocabulary.pt"
    if out.exists() and not args.force:
        print(f"{out} exists (--force fits again)")
        return
    extractor = load_frozen_student(args.student or weights_root() / "gold_student.pt")
    head = load_head(args.head or weights_root() / "gold_head.pt")
    sequences = [Sequence("kitti", name) for name in KITTI_TRAIN]
    config = DescriptionConfig()
    if args.features == SHELL_CONTEXT:
        shell_pca, _ = load_shell_pca(args.shell_pca or weights_root() / "shell_pca.pt")
        samples = shell_context_samples(extractor, head, shell_pca, sequences, config.shells, args.workers).cuda()
        words, extra = SHELL_CONTEXT_WORDS, {}
    else:
        samples = plain_cell_samples(extractor, head, sequences, config.plain_cell_size, args.workers)
        words, extra = PLAIN_CELL_WORDS, {"cell_size": config.plain_cell_size}
    vocabulary = spherical_kmeans(samples, words)
    used = int(((samples[:200000] @ vocabulary.T).argmax(1).bincount(minlength=words) > 0).sum())
    print(f"{words} words from {len(samples)} descriptors, {used} used by the first 200000", flush=True)
    save_checkpoint(out, VOCABULARY, {"words": vocabulary.cpu()},
                    {"features": args.features, "num_words": words, "dim": int(samples.shape[1]), **extra})
    print(f"wrote {out}", flush=True)


if __name__ == "__main__":
    main()
