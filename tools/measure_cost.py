"""Table VI: the cost of GOLD per query against a full map, its GPU memory and its storage per database scan, and the
same for its global descriptor alone ("GOLD, NetVLAD only"). Writes

    <work>/results/cost/kitti_00.json         KITTI 00 (4541 scans): time per stage, GPU memory, storage, machine state
    <work>/results/cost/helipr_town03.json    HeLiPR Town03 VLP-16 (8428 scans): the same
    <work>/results/cost.json                  the cells of Table VI, read by tools/make_tables.py

and prints them next to the paper's values.

Protocol (gold/pipeline/cost.py): the map of every upright scan of the sequence, built offline and kept on the GPU;
then 220 scans evenly spaced over the sequence as queries, one at a time from the raw scan (input features, networks,
shell-context descriptors), each searching the map except the scans within the frame gap of it (100 on KITTI 00, 33
on HeLiPR), its 25-candidate shortlist verified and ranked; the first 20 queries are not recorded. Every stage ends
with a CUDA synchronization. Reported: the median time per query and its split into description / retrieval /
verification, the GPU memory peak with the map resident, the mean storage per map scan (kB = 1024 bytes); for the
global-only row the description by the networks and the global nearest neighbors of the same queries, and the GPU
peak once the map is reduced to its global descriptors. Each measurement runs in a process of its own, as in the
paper.

Threads: the paper measured with 8 CPU threads everywhere, OMP_NUM_THREADS = MKL_NUM_THREADS = OPENBLAS_NUM_THREADS =
torch.set_num_threads = 8 and 8 threads for the neighbor search of the input features. The tool sets all of them
itself before NumPy and PyTorch are loaded, whatever the environment says (docker/run.sh passes OMP_NUM_THREADS=1 by
default); --threads changes them all, and the output then records that the protocol is not the paper's. The paper's
machine: an RTX 5090 and an i9-14900KF, the container limited to 28 logical CPUs and 36 GB of memory
(GOLD_DOCKER_ARGS="--memory=36g --cpuset-cpus=<CPUs>"), nothing else running. The tool records the CPUs it may use,
the load average and the GPU's utilization and memory in use before and after the queries, and warns when other
processes held GPU memory as it started; work that starts later is not told apart from its own (the utilization
counter includes its own kernels). Times measured while other work used the GPU or the CPUs are not comparable with
the paper's.

After the timing, the same queries run once more against their database of the evaluation (the scans before the
frame gap) and are compared with the method's run of the sequence, <work>/runs/gold/<dataset>/<sequence>/upright/
predictions.npz (tools/run_place_recognition.py), when it exists: same candidate lists as the evaluation's retrieval,
same top candidates up to the features' rounding.

Needs the GPU (about 9 GB with the KITTI 00 map, 15 GB with HeLiPR's) and the prepared data; the input features of
the map are cached on first use, as by the runs. Resumable: a measurement whose file exists is skipped (--force
measures it again). About 5 minutes per measurement.
"""
import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

PAPER_THREADS = 8
KB = 1024  # the storage column of Table VI is in kB of 1024 bytes
# GPU memory in use before the tool's first CUDA call above which other processes are reported (a display takes a few
# hundred MiB).
OTHER_PROCESSES_MIB = 1000
THREAD_VARIABLES = ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS")
MEASUREMENTS = {"kitti_00": ("kitti", "00"), "helipr_town03": ("helipr", "town03_vlp16")}


def set_thread_environment(threads: int) -> dict:
    """Sets the thread counts of OpenMP, MKL and OpenBLAS, which these libraries read once when they are loaded:
    this must run before NumPy and PyTorch are imported. Returns the values found in the environment."""
    loaded = [module for module in ("numpy", "torch") if module in sys.modules]
    if loaded:
        raise RuntimeError(f"{', '.join(loaded)} already loaded: the thread settings would not apply")
    inherited = {variable: os.environ.get(variable) for variable in THREAD_VARIABLES}
    for variable in THREAD_VARIABLES:
        os.environ[variable] = str(threads)
    return inherited


def measure(name: str, args: argparse.Namespace, inherited: dict, path: Path) -> None:
    """One measurement, written to ``path``."""
    import torch

    from gold.datasets import Sequence, get_dataset
    from gold.datasets.registry import UPRIGHT
    from gold.evaluation.runs import PREDICTIONS, load_predictions, run_directory
    from gold.pipeline import cost
    from gold.pipeline.runs import build_map
    from gold.pipeline.variants import Networks, get_variant, load_networks

    torch.set_num_threads(args.threads)
    torch.backends.cudnn.benchmark = False
    dataset, sequence_name = MEASUREMENTS[name]
    sequence = Sequence(dataset, sequence_name)
    frame_gap = get_dataset(dataset).frame_gap
    protocol = cost.CostProtocol(warmup=args.warmup, queries=args.queries, threads=args.threads)
    state = {"start": cost.machine_state()}
    record = {"measurement": name, "dataset": dataset, "sequence": sequence_name, "map_scans": len(sequence),
              "frame_gap": frame_gap,
              "protocol": {"warmup": protocol.warmup, "queries": protocol.queries, "threads": protocol.threads,
                           "paper_protocol": (protocol.warmup, protocol.queries, protocol.threads)
                           == (20, 200, PAPER_THREADS)},
              "environment": {"thread_variables": {variable: os.environ.get(variable) for variable in THREAD_VARIABLES},
                              "inherited_thread_variables": inherited, "torch_threads": torch.get_num_threads(),
                              "cpus_allowed": len(os.sched_getaffinity(0)), "gpu": torch.cuda.get_device_name(0),
                              "torch": torch.__version__, "cuda": torch.version.cuda},
              "machine_state": state}

    networks = load_networks(get_variant("gold"), args.weights)
    start = time.time()
    database = build_map(networks, sequence, args.workers, args.work_root)
    record["map_build_s"] = time.time() - start
    record["storage_bytes_per_scan"] = cost.storage_per_scan(database)

    print(f"{name}: {len(cost.profiled_queries(len(sequence), protocol))} queries against the map of "
          f"{len(sequence)} scans ({protocol.warmup} not recorded)", flush=True)
    state["before_queries"] = cost.machine_state()
    resident = cost.start_online_phase()
    raw = cost.time_queries(networks, database, sequence, frame_gap, protocol)
    torch.cuda.synchronize()
    record["gpu_mib"] = {"resident": resident, "peak": torch.cuda.max_memory_allocated() / cost.MIB,
                         "peak_reserved": torch.cuda.max_memory_reserved() / cost.MIB}
    state["after_queries"] = cost.machine_state()
    record.update(cost.timing_summary(raw))
    record["raw_ms"] = raw
    totals = record["totals"]
    print(f"{name}: {totals['query']['median']:.1f} ms per query (description {totals['description']['median']:.1f}, "
          f"retrieval {totals['retrieval']['median']:.1f}, verification {totals['verification']['median']:.1f}), "
          f"global only {totals['global_only']['median']:.1f} ms; GPU peak {record['gpu_mib']['peak']:.0f} MiB",
          flush=True)

    run = run_directory("gold", dataset, sequence_name, UPRIGHT, args.work_root) / PREDICTIONS
    if run.exists():
        check = cost.check_against_run(networks, database, sequence, frame_gap, protocol, load_predictions(run))
        print(f"{name}: check on {check['queries']} queries: candidate list of the evaluation's retrieval "
              f"{check['same_candidate_list_as_retrieve']}, top candidate of the run {check['same_top_candidate']} "
              f"(map rows: {check['same_top_candidate_map_row']})", flush=True)
    else:
        check = {"skipped": f"no run of the method at {run}"}
        print(f"{name}: check skipped, {check['skipped']}", flush=True)
    record["check"] = check

    # Global only: the map reduced to its global descriptors, the networks to the student and the head.
    descriptors = database.descriptors
    global_networks = Networks(get_variant("netvlad_only"), head=networks.head, extractor=networks.extractor)
    del database, networks
    state["before_global_only"] = cost.machine_state()
    resident = cost.start_online_phase()
    raw_global = cost.time_global_only(global_networks, descriptors, sequence, frame_gap, protocol)
    torch.cuda.synchronize()
    record["global_only"] = {
        "gpu_mib": {"resident": resident, "peak": torch.cuda.max_memory_allocated() / cost.MIB,
                    "peak_reserved": torch.cuda.max_memory_reserved() / cost.MIB},
        "storage_bytes_per_scan": descriptors[0].numel() * descriptors.element_size(),
        "stages": {stage: cost.summary(values) for stage, values in raw_global.items()},
        "total": cost.summary([sum(values) for values in zip(*raw_global.values())]),
        "raw_ms": raw_global}
    state["after_global_only"] = cost.machine_state()
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.stem + ".tmp.json")
    temporary.write_text(json.dumps(record, indent=1))
    temporary.replace(path)
    print(f"{name}: written {path}", flush=True)


def table_cells(directory: Path) -> dict:
    """The cells of Table VI from the measurements in ``directory`` (see gold.evaluation.tables)."""
    records = {name: json.loads((directory / f"{name}.json").read_text()) for name in MEASUREMENTS
               if (directory / f"{name}.json").exists()}
    gold, global_only = {}, {}
    kitti, helipr = records.get("kitti_00"), records.get("helipr_town03")
    if kitti is not None:
        totals = kitti["totals"]
        gold.update(kitti_00_ms=totals["query"]["median"], description_ms=totals["description"]["median"],
                    retrieval_ms=totals["retrieval"]["median"], verification_ms=totals["verification"]["median"],
                    gpu_mib=kitti["gpu_mib"]["peak"], kb_per_scan=kitti["storage_bytes_per_scan"]["total"] / KB)
        global_only.update(kitti_00_ms=totals["global_only"]["median"], gpu_mib=kitti["global_only"]["gpu_mib"]["peak"],
                           kb_per_scan=kitti["global_only"]["storage_bytes_per_scan"] / KB)
    if helipr is not None:
        gold["helipr_ms"] = helipr["totals"]["query"]["median"]
        global_only["helipr_ms"] = helipr["totals"]["global_only"]["median"]
    return {"gold": gold, "gold_global_only": global_only}


def report(results: Path) -> None:
    """Prints the cells of Table VI next to the paper's, and what may make the times differ."""
    from gold.evaluation.tables import Results, compare, cost_table, read_reference
    from gold.paths import REPOSITORY

    records = compare(cost_table(Results(results)), read_reference(REPOSITORY / "reference" / "paper" / "cells.csv"))
    print("\nTable VI (GOLD rows): measured / paper")
    print(f"{'row':18s} {'column':16s} {'measured':>9s} {'paper':>7s}")
    for record in records:
        print(f"{record['row']:18s} {record['column']:16s} {record['computed']:>9s} {record['paper']:>7s}")
    for name in MEASUREMENTS:
        path = results / "cost" / f"{name}.json"
        if not path.exists():
            continue
        record = json.loads(path.read_text())
        notes = [] if record["protocol"]["paper_protocol"] else ["not the paper's protocol (threads / queries)"]
        in_use = record["machine_state"]["start"]["gpu_memory_used_mib"]
        if in_use is not None and in_use > OTHER_PROCESSES_MIB:
            notes.append(f"{in_use:.0f} MiB of GPU memory held by other processes at the start")
        if record["environment"]["cpus_allowed"] < record["protocol"]["threads"]:
            notes.append(f"only {record['environment']['cpus_allowed']} CPUs")
        load = record["machine_state"]["before_queries"]["load_average"][0]
        print(f"{name}: load average {load:.1f} before the queries, {record['environment']['cpus_allowed']} CPUs"
              + ("; " + "; ".join(notes) if notes else ""))
    print("Times depend on the machine: the paper's were measured on an RTX 5090 with an i9-14900KF.")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--measurement", nargs="+", default=list(MEASUREMENTS), choices=list(MEASUREMENTS),
                        help="measurements to run (default: both)")
    parser.add_argument("--threads", type=int, default=PAPER_THREADS,
                        help=f"CPU threads of OpenMP, MKL, OpenBLAS, PyTorch and the neighbor search (paper: "
                             f"{PAPER_THREADS})")
    parser.add_argument("--warmup", type=int, default=20, help="queries run first and not recorded (paper: 20)")
    parser.add_argument("--queries", type=int, default=200, help="recorded queries (paper: 200)")
    parser.add_argument("--workers", type=int, default=8, help="processes loading the scans of the map (not timed)")
    parser.add_argument("--work-root", type=Path, default=None, help="work root (default: $GOLD_WORK)")
    parser.add_argument("--weights", type=Path, default=None, help="weights directory (default: $GOLD_WEIGHTS)")
    parser.add_argument("--force", action="store_true", help="measure again the measurements whose file exists")
    args = parser.parse_args()
    inherited = set_thread_environment(args.threads)
    found = ", ".join(f"{variable}={value}" for variable, value in inherited.items())
    print(f"threads: {args.threads} for OpenMP, MKL, OpenBLAS, PyTorch and the neighbor search "
          f"(paper: {PAPER_THREADS}; environment: {found})", flush=True)

    from gold.paths import work_root

    results = (args.work_root or work_root()) / "results"
    pending = [name for name in dict.fromkeys(args.measurement)
               if args.force or not (results / "cost" / f"{name}.json").exists()]
    for name in dict.fromkeys(args.measurement):
        if name not in pending:
            print(f"{name}: done ({results / 'cost' / f'{name}.json'})", flush=True)
    if len(pending) == 1:
        measure(pending[0], args, inherited, results / "cost" / f"{pending[0]}.json")
    else:
        # A fresh process per measurement, as in the paper: GPU kernels of the sparse convolutions are chosen per
        # process at their first use, and the memory peak is the process's own.
        options = ["--threads", str(args.threads), "--warmup", str(args.warmup), "--queries", str(args.queries),
                   "--workers", str(args.workers), "--force"]
        options += ["--work-root", str(args.work_root)] if args.work_root is not None else []
        options += ["--weights", str(args.weights)] if args.weights is not None else []
        environment = {key: value for key, value in os.environ.items() if key not in THREAD_VARIABLES}
        environment.update({key: value for key, value in inherited.items() if value is not None})
        for name in pending:
            subprocess.run([sys.executable, str(Path(__file__).resolve()), "--measurement", name] + options,
                           check=True, env=environment)
    cells = table_cells(results / "cost")
    results.mkdir(parents=True, exist_ok=True)
    (results / "cost.json").write_text(json.dumps(cells, indent=1))
    report(results)
    print(f"written {results / 'cost.json'}", flush=True)


if __name__ == "__main__":
    main()
