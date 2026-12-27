"""Inter-session place recognition of the paper (Table II): every HeLiPR Town03 VLP-16 scan, upright or tilted,
queries the map of all Town01 VLP-16 scans with the method. Writes

    <work>/runs/gold/helipr/inter_session/<mode>/verification.npz
    <work>/runs/gold/helipr/inter_session/<mode>/predictions.npz

tools/evaluate.py scores the queries that have a Town01 scan within 5 m. Needs the GPU and the prepared HeLiPR
data. Resumable: modes whose run is complete are skipped (--force runs them again); --list prints the modes and
whether each is done.
"""
import argparse
from pathlib import Path

from gold.datasets.registry import TILT_MODES


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--mode", nargs="*", default=list(TILT_MODES), choices=TILT_MODES,
                        help="query modes (default: upright tilt30 tilt90)")
    parser.add_argument("--work-root", type=Path, default=None, help="work root (default: $GOLD_WORK)")
    parser.add_argument("--weights", type=Path, default=None, help="weights directory (default: $GOLD_WEIGHTS)")
    parser.add_argument("--workers", type=int, default=4, help="processes loading the scans")
    parser.add_argument("--force", action="store_true", help="run again the modes whose predictions exist")
    parser.add_argument("--list", action="store_true", help="print the modes and their state, then exit")
    args = parser.parse_args()
    # Imported here, after the options are read, so that --help answers without loading PyTorch.
    from gold.pipeline.runs import pending_inter_session_modes, run_inter_session
    from gold.pipeline.variants import get_variant, load_networks
    variant = get_variant("gold")
    pending = pending_inter_session_modes(variant, args.mode, args.work_root, args.force)
    if args.list:
        for mode in args.mode:
            print(f"{variant.name} helipr/inter_session/{mode}: {'to run' if mode in pending else 'done'}")
        return
    # The networks are loaded only when a mode is to run, so that a finished work root needs no GPU.
    if not pending:
        print(f"{variant.name} inter-session: done", flush=True)
        return
    networks = load_networks(variant, args.weights)
    run_inter_session(networks, args.mode, args.work_root, args.workers, args.force)


if __name__ == "__main__":
    main()
