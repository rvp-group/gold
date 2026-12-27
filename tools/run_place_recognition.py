"""Within-session place recognition of the paper: a variant over its runs (dataset, sequence, mode), written as

    <work>/runs/<variant>/<dataset>/<sequence>/<mode>/verification.npz   verifier scores of every candidate list
    <work>/runs/<variant>/<dataset>/<sequence>/<mode>/predictions.npz    ranked candidates, read by tools/evaluate.py

(global-descriptor variants write predictions.npz only). By default a variant runs on every run of the paper it
appears in: the method on all datasets and modes, the ablation variants on the columns of Table V. --dataset,
--sequence and --mode restrict that list; --list prints it. NTU VIRAL sequences are flights and its modes hh, vv, hv
name the sensors of the database and of the queries. --variant all runs every variant, the method first: with
tools/run_inter_session.py this is every run of the paper.

Needs the GPU and the prepared data; the input features of a sequence are computed and cached on first use.
The verifier registers the first 25 candidates of each list, the whole list (50) in the runs Table VII is scored
from (tools/evaluate_pose.py); the first 25 are ranked in every run.
Resumable: completed runs are skipped (--force runs them again); a run that registered fewer candidates than it asks
for is not complete. Progress is printed once a minute.

Variants: gold (the method), netvlad_only, no_sensor_augmentation, no_distillation, teacher_netvlad (global
descriptors), verifier_plain, shell_matching_plain_list, no_second_list, bevplace_shortlist, seed_a, seed_b
(see gold/pipeline/variants.py).
"""
import argparse
import time
from pathlib import Path

from gold.pipeline.runs import is_complete, run_global_only, run_within_session
from gold.pipeline.variants import VARIANTS, get_variant, load_networks
from gold.retrieval.shortlist import ShortlistConfig


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--variant", nargs="+", default=["gold"], choices=["all"] + list(VARIANTS), metavar="VARIANT",
                        help="variants to run (names below), or all (default: gold)")
    parser.add_argument("--dataset", nargs="*", default=None, help="only these datasets")
    parser.add_argument("--sequence", nargs="*", default=None, help="only these sequences (NTU VIRAL: flights)")
    parser.add_argument("--mode", nargs="*", default=None,
                        help="only these modes (upright, tilt30, tilt90; NTU VIRAL: hh, vv, hv)")
    parser.add_argument("--work-root", type=Path, default=None, help="work root (default: $GOLD_WORK)")
    parser.add_argument("--weights", type=Path, default=None, help="weights directory (default: $GOLD_WEIGHTS)")
    parser.add_argument("--workers", type=int, default=4, help="processes loading the scans")
    parser.add_argument("--force", action="store_true", help="run again the runs whose predictions exist")
    parser.add_argument("--list", action="store_true", help="print the selected runs and their state, then exit")
    args = parser.parse_args()
    names = list(VARIANTS) if "all" in args.variant else list(dict.fromkeys(args.variant))
    selected = {}
    for name in names:
        variant = get_variant(name)
        runs = [run for run in variant.paper_runs
                if (args.dataset is None or run[0] in args.dataset)
                and (args.sequence is None or run[1] in args.sequence) and (args.mode is None or run[2] in args.mode)]
        if runs:
            selected[name] = (variant, runs)
    if not selected:
        parser.error("no run of the selected variants matches the selection")
    if args.list:
        for variant, runs in selected.values():
            for dataset, sequence, mode in runs:
                registered = None if variant.global_only else variant.registered_candidates(dataset, sequence, mode)
                state = "done" if is_complete(variant.name, dataset, sequence, mode, args.work_root, registered) \
                    else "to run"
                whole_list = registered is not None and registered > ShortlistConfig().shortlist
                print(f"{variant.name} {dataset}/{sequence}/{mode}: {state}"
                      + (f" ({registered} candidates registered)" if whole_list else ""))
        return
    for variant, runs in selected.values():
        groups = {}
        for dataset, sequence, mode in runs:
            groups.setdefault((dataset, sequence), []).append(mode)
        print(f"{variant.name}: {len(runs)} runs in {len(groups)} sequences", flush=True)
        networks = load_networks(variant, args.weights)
        runner = run_global_only if variant.global_only else run_within_session
        start = time.time()
        for (dataset, sequence), modes in groups.items():
            runner(networks, dataset, sequence, modes, args.work_root, args.workers, args.force)
            print(f"{variant.name} {dataset}/{sequence}: finished after {time.time() - start:.0f} s", flush=True)
        del networks


if __name__ == "__main__":
    main()
