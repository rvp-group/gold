"""Ranked predictions of the other ranking keys of Table V(b), from the verifier's scores of a run.

    runs/<source>/<dataset>/<sequence>/<mode>/verification.npz
        ->  runs/ranking_<key>/<dataset>/<sequence>/<mode>/predictions.npz

Keys (gold.evaluation.ranking): mutual_matches (mutual-match count), spectral (spectral consistency lambda),
spectral_visibility (lambda * vis^2); full (lambda * overlap * vis^2) is the method's own ranking. Nothing is
verified again. Existing predictions are skipped unless --force is given.
"""
import argparse
from pathlib import Path

from gold.evaluation.ranking import KEYS, rank
from gold.evaluation.runs import PREDICTIONS, VERIFICATION, load_verification, save_predictions
from gold.paths import work_root

TABLE_KEYS = ("mutual_matches", "spectral", "spectral_visibility")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--work-root", type=Path, default=None, help="work root (default: $GOLD_WORK)")
    parser.add_argument("--source", default="gold", help="variant whose verification files are ranked again")
    parser.add_argument("--key", nargs="+", default=list(TABLE_KEYS), choices=sorted(KEYS))
    parser.add_argument("--shortlist-size", type=int, default=25, help="verified candidates ranked by the key")
    parser.add_argument("--force", action="store_true", help="write the predictions again")
    args = parser.parse_args()
    runs = (args.work_root or work_root()) / "runs"
    sources = sorted((runs / args.source).glob(f"*/*/*/{VERIFICATION}"))
    print(f"{len(sources)} verification files of '{args.source}', keys {', '.join(args.key)}", flush=True)
    for count, path in enumerate(sources, 1):
        relative = path.parent.relative_to(runs / args.source)
        targets = {key: runs / f"ranking_{key}" / relative / PREDICTIONS for key in args.key}
        todo = [key for key, target in targets.items() if args.force or not target.exists()]
        if todo:
            verification = load_verification(path)
            for key in todo:
                ranked = rank(verification, key, shortlist_size=args.shortlist_size)
                save_predictions(targets[key], ranked.query, ranked.candidate, ranked.distance)
        print(f"  {count}/{len(sources)} {relative}: {len(todo)} written", flush=True)


if __name__ == "__main__":
    main()
