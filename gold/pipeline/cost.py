"""Cost of one query against a map (Table VI): time per stage, GPU memory and storage per database scan.

The protocol of the paper's measurement:

- **Map.** Every upright scan of the sequence, described offline in batches of 8 as in the evaluation runs
  (``gold.pipeline.runs.build_map``) and kept on the GPU. Building it is not timed.
- **Queries.** 220 scans evenly spaced over the sequence, upright, one at a time; the first 20 warm up and are not
  recorded. A query starts from the raw scan: its input features are computed online (``threads`` threads for the
  neighbor search, as cached: float16), the networks describe it alone (a batch of one), and it searches the whole
  map except the scans within the dataset's frame gap of it, before and after (|i - j| <= gap: 100 scans on KITTI
  00, 33 on HeLiPR), i.e. the largest database a query of the evaluation ever searches.
- **Stages,** each closed by ``torch.cuda.synchronize()``. Description: reading the scan (``load``), input features,
  voxelization, student and head (``network``), keypoints, shell-context descriptors, match-kernel representation,
  cloud and range image (``local``). Retrieval: the global nearest neighbors (``global_nn``), the second list
  (``second_list``) and the candidate list (``interleave``). Verification: the verifier on the 25-candidate shortlist
  (``verify``) and its ranking (``rank``).
- **Time.** The time of a query is the sum of its stages, reported as the median over the recorded queries, like
  each stage group. The global-only configuration costs ``load``, ``network`` and ``global_nn`` of the same queries.
- **GPU memory.** The peak of ``torch.cuda.max_memory_allocated`` over the queries, the map resident (the peak is
  reset once the map is built). For the global-only configuration, the same after the map has been reduced to its
  global descriptors and the networks to the student and the head.
- **Storage.** The mean of what the map stores per database scan (``ScanRepresentation.stored_bytes``), in kB of
  1024 bytes; the global descriptor alone for the global-only configuration.

The paper measured with 8 CPU threads everywhere (neighbor search, PyTorch, OpenMP, MKL, OpenBLAS), see
``tools/measure_cost.py``.
"""
import gc
import os
import subprocess
import time
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import torch

from gold.datasets import Sequence
from gold.datasets.registry import UPRIGHT
from gold.evaluation.ranking import KEYS
from gold.evaluation.runs import Predictions
from gold.pipeline.localize import QueryResult, describe_global, localize, network_output, retrieve
from gold.pipeline.representation import Map, ScanRepresentation
from gold.pipeline.variants import Networks
from gold.retrieval.match_kernel import similarities
from gold.retrieval.shortlist import ShortlistConfig, interleave

MIB = 2 ** 20
# Stages of a query, in order, and the three groups of Table VI.
STAGES = ("load", "network", "local", "global_nn", "second_list", "interleave", "verify", "rank")
GROUPS = {"description": ("load", "network", "local"), "retrieval": ("global_nn", "second_list", "interleave"),
          "verification": ("verify", "rank")}
GLOBAL_ONLY_STAGES = ("load", "network", "global_nn")


@dataclass(frozen=True)
class CostProtocol:
    warmup: int = 20          # queries processed first and not recorded
    queries: int = 200        # recorded queries
    threads: int = 8          # CPU threads of the neighbor search of the input features (and of PyTorch)


def profiled_queries(size: int, protocol: CostProtocol = CostProtocol()) -> list[int]:
    """Scan indices of the queries: ``warmup + queries`` evenly spaced over a sequence of ``size`` scans, in order
    (the first ``warmup`` are the warm-up)."""
    return np.unique(np.linspace(0, size - 1, protocol.warmup + protocol.queries).round().astype(int)).tolist()


def excluded_scans(index: int, size: int, frame_gap: int, causal: bool = False) -> range:
    """Map scans that query ``index`` does not search.

    By default the scans within the frame gap of the query, before and after it: the query searches the rest of the
    map, past and future (the timing). ``causal``: every scan from ``index - frame_gap`` on, i.e. the query searches
    the scans ``j < index - frame_gap``, its database in the evaluation runs.
    """
    start = max(index - frame_gap, 0)
    return range(start, size if causal else min(index + frame_gap + 1, size))


def _no_mark(stage: str) -> None:
    pass


@torch.no_grad()
def global_neighbors(descriptor: torch.Tensor, descriptors: torch.Tensor, excluded: range,
                     count: int) -> tuple[torch.Tensor, torch.Tensor]:
    """The first list: (L2 distances float32 (N,) of the query's global descriptor to every map scan, infinite for
    the excluded scans; indices int64 of the ``count`` nearest of the others, nearest first)."""
    distance = torch.cdist(descriptor[None], descriptors).squeeze(0)
    distance[excluded.start:excluded.stop] = float("inf")
    _, nearest = torch.topk(distance, min(count, len(descriptors) - len(excluded)), largest=False)
    return distance, nearest


@torch.no_grad()
def second_list(query: ScanRepresentation, database: Map, excluded: range, count: int) -> torch.Tensor:
    """The second list: indices int64 of the ``count`` map scans (excluded ones left out) with the largest
    match-kernel similarity to the query, most similar first."""
    kernel = similarities(query.words[:, None], database.words, database.word_counts)[0]
    kernel[excluded.start:excluded.stop] = float("-inf")
    return torch.topk(kernel, min(count, len(database) - len(excluded))).indices


def retrieve_excluding(query: ScanRepresentation, database: Map, excluded: range,
                       config: ShortlistConfig = ShortlistConfig(),
                       mark: Callable[[str], None] = _no_mark) -> tuple[list[int], list[float]]:
    """``gold.pipeline.localize.retrieve`` over the whole map with the scans ``excluded`` left out (instead of a
    prefix of the map): candidate list in verification order and the global distances. ``mark`` is called after
    each of the stages ``global_nn``, ``second_list`` and ``interleave``."""
    distance, nearest = global_neighbors(query.descriptor, database.descriptors, excluded, config.candidates)
    mark("global_nn")
    second = None if database.words is None else second_list(query, database, excluded, config.per_list)
    mark("second_list")
    nearest = nearest.tolist()
    merged = nearest if second is None else \
        interleave([nearest[:config.per_list], second.tolist()], nearest[config.per_list:], config.candidates)
    distances = distance[merged].tolist()
    mark("interleave")
    return merged, distances


def ranked_shortlist(result: QueryResult) -> np.ndarray:
    """The verified shortlist of a query in rank order, as in its predictions (``gold.evaluation.ranking.rank``:
    key lambda * overlap * vis^2, larger first, ties by the smaller global distance)."""
    count = result.verified
    scores = {name: result.scores[name].astype(np.float64) for name in ("spectral", "overlap", "visibility")}
    order = np.lexsort((result.global_distance[:count].astype(np.float64), -KEYS["full"](scores)))
    return result.candidates[:count][order]


@dataclass
class OnlineQuery:
    """One query through the online path."""

    representation: ScanRepresentation
    candidates: list[int]        # candidate list, verification order
    distances: list[float]       # their global distances
    result: QueryResult          # verifier scores of the shortlist
    ranked: np.ndarray           # the shortlist in rank order


@torch.no_grad()
def run_query(networks: Networks, database: Map, sequence: Sequence, index: int, excluded: range, threads: int,
              mark: Callable[[str], None] = _no_mark) -> OnlineQuery:
    """Scan ``index`` of ``sequence`` as a new query of the map: description from the raw scan, retrieval among the
    map scans not ``excluded``, verification of the shortlist and its ranking. ``mark`` is called after each stage
    of ``STAGES``."""
    xyz = sequence.scan(index)
    mark("load")
    output = network_output(networks, xyz, index, UPRIGHT, threads)
    mark("network")
    representation = networks.describer(output)
    mark("local")
    candidates, distances = retrieve_excluding(representation, database, excluded, mark=mark)
    result = localize(representation, database, candidates=(candidates, distances))
    mark("verify")
    ranked = ranked_shortlist(result)
    mark("rank")
    return OnlineQuery(representation, candidates, distances, result, ranked)


class StageClock:
    """Durations (ms) of consecutive stages; every mark waits for the GPU first."""

    def __init__(self):
        torch.cuda.synchronize()
        self.last = time.perf_counter()
        self.durations = {}

    def mark(self, stage: str) -> None:
        torch.cuda.synchronize()
        now = time.perf_counter()
        self.durations[stage] = (now - self.last) * 1e3
        self.last = now


def summary(values: list[float]) -> dict:
    values = np.asarray(values, dtype=np.float64)
    return {"median": float(np.median(values)), "p90": float(np.percentile(values, 90)),
            "mean": float(np.mean(values)), "max": float(np.max(values)), "n": int(len(values))}


def timing_summary(raw: dict[str, list[float]]) -> dict:
    """Per-stage statistics, and per query the stage groups, the total and the global-only configuration."""
    stages = {stage: summary(values) for stage, values in raw.items()}
    per_query = {group: np.sum([raw[stage] for stage in members], axis=0) for group, members in GROUPS.items()}
    per_query["query"] = np.sum(list(per_query.values()), axis=0)
    per_query["global_only"] = np.sum([raw[stage] for stage in GLOBAL_ONLY_STAGES], axis=0)
    return {"stages": stages, "totals": {name: summary(values) for name, values in per_query.items()}}


def machine_state() -> dict:
    """Load average, GPU utilization and GPU memory in use (all processes) right now, for the record. The GPU is read
    after a pause of one second; its utilization counter averages over a window and can still include this process's
    last kernels."""
    if torch.cuda.is_initialized():
        torch.cuda.synchronize()
    time.sleep(1.0)
    state = {"time": time.strftime("%Y-%m-%d %H:%M:%S %Z"), "load_average": list(os.getloadavg())}
    try:
        reading = subprocess.run(["nvidia-smi", "--query-gpu=utilization.gpu,memory.used",
                                  "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=20)
        utilization, used = reading.stdout.strip().splitlines()[0].split(",")
        state.update(gpu_utilization_percent=float(utilization), gpu_memory_used_mib=float(used))
    except (OSError, ValueError, IndexError, subprocess.SubprocessError):
        state.update(gpu_utilization_percent=None, gpu_memory_used_mib=None)
    return state


def start_online_phase() -> float:
    """Frees the allocator's cache and resets the GPU memory peak; returns the memory in use (MiB), i.e. what stays
    resident during the queries."""
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    return torch.cuda.memory_allocated() / MIB


def storage_per_scan(database: Map) -> dict:
    """Mean bytes per map scan, in total (``ScanRepresentation.stored_bytes``) and per stored item."""
    keypoints = database.keypoint_counts.double().mean().item()
    points = database.cloud_counts.double().mean().item()
    items = {"global_descriptor": database.descriptors[0].numel() * database.descriptors.element_size(),
             "keypoints": keypoints * 3 * database.keypoints.element_size(),
             "local_descriptors": keypoints * database.local_descriptors.shape[2]
             * database.local_descriptors.element_size(),
             "match_kernel": 0 if database.words is None else
             database.words.shape[0] * database.words.shape[2] * database.words.element_size(),
             "range_image": database.range_images[0].numel() * database.range_images.element_size(),
             "cloud": points * 3 * database.clouds.element_size()}
    return {"total": float(np.mean(database.stored)), "items": items, "mean_keypoints": keypoints,
            "mean_cloud_points": points}


def time_queries(networks: Networks, database: Map, sequence: Sequence, frame_gap: int,
                 protocol: CostProtocol) -> dict[str, list[float]]:
    """The timed queries: per-stage durations (ms) of the recorded queries."""
    raw = {stage: [] for stage in STAGES}
    for position, index in enumerate(profiled_queries(len(sequence), protocol)):
        clock = StageClock()
        run_query(networks, database, sequence, index, excluded_scans(index, len(database), frame_gap),
                  protocol.threads, clock.mark)
        if position >= protocol.warmup:
            for stage in STAGES:
                raw[stage].append(clock.durations[stage])
    return raw


@torch.no_grad()
def time_global_only(networks: Networks, descriptors: torch.Tensor, sequence: Sequence, frame_gap: int,
                     protocol: CostProtocol) -> dict[str, list[float]]:
    """The queries of the global-only configuration: description by the student and the head, then the global
    nearest neighbors (the candidate list of the global-descriptor variants)."""
    raw = {stage: [] for stage in GLOBAL_ONLY_STAGES}
    count = ShortlistConfig().candidates
    for position, index in enumerate(profiled_queries(len(sequence), protocol)):
        clock = StageClock()
        xyz = sequence.scan(index)
        clock.mark("load")
        descriptor = describe_global(networks, xyz, index, UPRIGHT, protocol.threads)
        clock.mark("network")
        global_neighbors(descriptor, descriptors, excluded_scans(index, len(descriptors), frame_gap), count)
        clock.mark("global_nn")
        if position >= protocol.warmup:
            for stage in GLOBAL_ONLY_STAGES:
                raw[stage].append(clock.durations[stage])
    return raw


def check_against_run(networks: Networks, database: Map, sequence: Sequence, frame_gap: int,
                      protocol: CostProtocol, predictions: Predictions) -> dict:
    """Is the timed path the evaluated one? Every profiled query that the run ``predictions`` (the method's run of
    the same sequence, upright) holds goes through the timed path again, this time against its database in the
    evaluation (``excluded_scans(..., causal=True)``):

    - its candidate list must be the one ``gold.pipeline.localize.retrieve`` gives for that database (the lists that
      differ are recorded; the global distances of equal lists are compared up to rounding);
    - its top candidate is compared with the run's, and so is the top candidate of the map's own row of the scan
      queried as in the run (``localize`` on ``database.scan(index)``). The run described its queries in batches of
      8 and this process may have chosen other GPU kernels for the student (both change the features at the bf16
      rounding level, see the largest difference of the global descriptors), so a few top candidates may differ
      between near-tied candidates.
    """
    first = predictions.first_rows()
    run_top = dict(zip(predictions.query[first].tolist(), predictions.candidate[first].tolist()))
    compared, same_list, same_top, same_top_map_row = 0, 0, 0, 0
    distance_difference, descriptor_difference = 0.0, 0.0
    differing, different_lists, top_candidates = [], [], {}
    for index in profiled_queries(len(sequence), protocol):
        if index not in run_top:
            continue
        end = index - frame_gap
        online = run_query(networks, database, sequence, index, excluded_scans(index, len(database), frame_gap,
                                                                                causal=True), protocol.threads)
        indices, distances = retrieve(online.representation, database, end)
        row = localize(database.scan(index), database, end)
        row_top = int(ranked_shortlist(row)[0])
        compared += 1
        if indices == online.candidates:
            same_list += 1
            distance_difference = max(distance_difference, max(abs(a - b) for a, b in zip(distances,
                                                                                         online.distances)))
        else:
            different_lists.append({"query": index, "retrieve": indices, "timed": online.candidates})
        descriptor_difference = max(descriptor_difference, float(
            (online.representation.descriptor - database.descriptors[index]).abs().max()))
        top_candidates[index] = [int(online.ranked[0]), row_top]
        same_top += int(online.ranked[0]) == run_top[index]
        same_top_map_row += row_top == run_top[index]
        if int(online.ranked[0]) != run_top[index] or row_top != run_top[index]:
            differing.append({"query": index, "run": run_top[index], "online": int(online.ranked[0]),
                              "map_row": row_top})
    return {"queries": compared, "same_candidate_list_as_retrieve": same_list,
            "max_global_distance_difference": distance_difference,
            "max_global_descriptor_difference_online_vs_map_row": descriptor_difference,
            "same_top_candidate": same_top, "same_top_candidate_map_row": same_top_map_row, "differing": differing,
            "different_lists": different_lists, "top_candidates_online_and_map_row": top_candidates}
