"""The runs of the paper: a variant over a sequence under each of its modes, written as run files
(``gold.evaluation.runs``).

Within a session (Sec. IV-A), the database of query ``i`` holds the scans ``j < i - frame_gap`` of its sequence; the
queries are the scans from ``frame_gap + 1`` on. The map of a sequence is built once from the upright scans (the
scans as recorded). An upright query is a scan of the map; a tilted query is the same scan described again under the
tilt of its mode (``gold.geometry.mode_rotation``). On NTU VIRAL, a mode names the sensors of the database and of the
queries (``gold.evaluation.protocol.NTU_SETTINGS``), both as recorded.

Inter-session, every HeLiPR Town03 VLP-16 scan queries the map of all Town01 VLP-16 scans.

The verifier registers the first 25 candidates of each list, the whole list in the runs Table VII is scored from
(``Variant.registered_candidates``); the predictions rank the first 25 either way. The verification file records the
registered candidates (its ``verified`` column).

A run directory is complete when its predictions are written (atomically, after the verifier's scores) and its
verification file registers at least the candidates the run asks for: completed runs are skipped, so an interrupted
command resumes at the next sequence and mode, and a run that registered fewer candidates is run again.
"""
import time
from collections.abc import Iterator
from pathlib import Path

import numpy as np
import torch

from gold.datasets import Sequence, get_dataset
from gold.datasets.registry import INTER_SESSION, UPRIGHT
from gold.evaluation.protocol import NTU_SETTINGS, ntu_sequence
from gold.evaluation.ranking import rank
from gold.evaluation.runs import INTER_SESSION_SEQUENCE, PREDICTIONS, VERIFICATION, Verification, load_predictions, \
    run_directory, save_predictions, save_verification
from gold.features import ensure_input_features
from gold.models import describe_sequence, describe_teacher_sequence
from gold.paths import REPOSITORY
from gold.pipeline.localize import QueryResult, localize
from gold.pipeline.representation import Map, ScanRepresentation, empty_map
from gold.pipeline.variants import BEVPLACE, Networks, Variant
from gold.retrieval.shortlist import ShortlistConfig, nearest_descriptors

BEVPLACE_SHORTLISTS = REPOSITORY / "reference" / "bevplace" / "shortlists"
REPORT_SECONDS = 60.0


class Progress:
    """Prints ``label: done/total`` with the elapsed and the estimated remaining time, once a minute and at the end."""

    def __init__(self, label: str, total: int):
        self.label, self.total, self.done = label, total, 0
        self.start = self.last = time.time()

    def step(self) -> None:
        self.done += 1
        now = time.time()
        if now - self.last >= REPORT_SECONDS or self.done == self.total:
            elapsed = now - self.start
            remaining = elapsed / self.done * (self.total - self.done)
            print(f"{self.label}: {self.done}/{self.total} ({elapsed:.0f} s, about {remaining:.0f} s left)", flush=True)
            self.last = now


def run_sequences(dataset: str, sequence: str, mode: str) -> tuple[Sequence, Sequence, str]:
    """(database sequence, query sequence, mode of the queries) of a run."""
    if dataset == "ntu_viral":
        database_sensor, query_sensor = NTU_SETTINGS[mode]
        return Sequence(dataset, ntu_sequence(sequence, database_sensor)), \
            Sequence(dataset, ntu_sequence(sequence, query_sensor)), UPRIGHT
    scans = Sequence(dataset, sequence)
    return scans, scans, mode


def registered_counts(path: Path) -> tuple[np.ndarray, np.ndarray]:
    """(length of the candidate list, candidates registered) of every query of a verification file."""
    with np.load(path) as data:
        query, verified = data["query"], data["verified"].astype(np.int64)
    if len(query) == 0:
        return np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.int64)
    starts = np.flatnonzero(np.r_[True, query[1:] != query[:-1]])
    return np.diff(np.r_[starts, len(query)]), np.add.reduceat(verified, starts)


def is_complete(variant: str, dataset: str, sequence: str, mode: str, work: Path | None = None,
                registered: int | None = None) -> bool:
    """Whether the predictions of a run are written and, for ``registered``, whether its verification file registered
    the first ``registered`` candidates of every list (all of a shorter one)."""
    directory = run_directory(variant, dataset, sequence, mode, work)
    if not (directory / PREDICTIONS).exists():
        return False
    if registered is None:
        return True
    if not (directory / VERIFICATION).exists():
        return False
    lengths, counts = registered_counts(directory / VERIFICATION)
    return bool(np.all(counts >= np.minimum(lengths, registered)))


def build_map(networks: Networks, sequence: Sequence, workers: int = 4, work: Path | None = None) -> Map:
    """The map of all upright scans of a sequence (input features cached under the work root ``work``)."""
    ensure_input_features(sequence, work)
    database = empty_map(len(sequence), networks.describer, networks.descriptor_dim)
    progress = Progress(f"map of {sequence.dataset}/{sequence.name}", len(sequence))
    for output in describe_sequence(networks.extractor, networks.head, sequence, UPRIGHT, workers, cache_root=work):
        database.add(networks.describer(output))
        progress.step()
    database.finish()
    return database


def describe_queries(networks: Networks, sequence: Sequence, mode: str, first: int, maps: dict[str, Map],
                     workers: int = 4, work: Path | None = None) -> Iterator[ScanRepresentation]:
    """The scans ``first``, ``first + 1``, ... of a sequence as queries under ``mode``: rows of the sequence's map
    when it is upright and mapped, otherwise described in batches of all its scans (the batches of the map)."""
    if mode == UPRIGHT and sequence.name in maps:
        for index in range(first, len(sequence)):
            yield maps[sequence.name].scan(index)
        return
    ensure_input_features(sequence, work)
    for output in describe_sequence(networks.extractor, networks.head, sequence, mode, workers, cache_root=work):
        if output.index >= first:
            yield networks.describer(output)


def external_candidates(dataset: str, sequence: str, mode: str) -> dict[int, tuple[list[int], list[float]]]:
    """BEVPlace++'s candidate list of every query of a run (indices, distances), in its order (Table V(a))."""
    predictions = load_predictions(BEVPLACE_SHORTLISTS / dataset / sequence / mode / PREDICTIONS)
    lists = {}
    for query, candidate, distance in zip(predictions.query.tolist(), predictions.candidate.tolist(),
                                          predictions.distance.tolist()):
        indices, distances = lists.setdefault(query, ([], []))
        indices.append(candidate)
        distances.append(distance)
    return lists


def write_verified_run(directory: Path, results: list[QueryResult], confidence: str) -> None:
    """verification.npz (every candidate list, its verified shortlist scored) and predictions.npz (the shortlist
    ranked by lambda * overlap * vis^2)."""
    lengths = [len(result.candidates) for result in results]

    def column(name: str) -> np.ndarray:
        return np.concatenate([np.concatenate([result.scores[name], np.full((length - result.verified,)
                                                                            + result.scores[name].shape[1:], np.nan,
                                                                            dtype=np.float32)])
                               for result, length in zip(results, lengths)]).astype(np.float64)

    verification = Verification(
        query=np.repeat([result.query for result in results], lengths).astype(np.int64),
        candidate=np.concatenate([result.candidates for result in results]),
        verified=np.concatenate([np.arange(length) < result.verified for result, length in zip(results, lengths)]),
        global_distance=np.concatenate([result.global_distance for result in results]).astype(np.float64),
        spectral=column("spectral"), overlap=column("overlap"), visibility=column("visibility"),
        num_matches=column("num_matches"), translation=column("translation"), pose=column("pose"))
    save_verification(directory / VERIFICATION, verification)
    predictions = rank(verification, "full", confidence=confidence, shortlist_size=ShortlistConfig().shortlist)
    save_predictions(directory / PREDICTIONS, predictions.query, predictions.candidate, predictions.distance)


def run_within_session(networks: Networks, dataset: str, sequence: str, modes: list[str], work: Path | None = None,
                       workers: int = 4, force: bool = False) -> None:
    """Runs a variant that verifies on one sequence (an NTU VIRAL flight) under ``modes``."""
    variant = networks.variant
    gap = get_dataset(dataset).frame_gap
    maps = {}
    for mode in modes:
        registered = variant.registered_candidates(dataset, sequence, mode)
        if not force and is_complete(variant.name, dataset, sequence, mode, work, registered):
            print(f"{variant.name} {dataset}/{sequence}/{mode}: done", flush=True)
            continue
        database_sequence, query_sequence, query_mode = run_sequences(dataset, sequence, mode)
        if database_sequence.name not in maps:
            maps[database_sequence.name] = build_map(networks, database_sequence, workers, work)
        database = maps[database_sequence.name]
        external = external_candidates(dataset, sequence, mode) if variant.external_shortlist == BEVPLACE else None
        verifier = variant.verifier_config()
        results = []
        progress = Progress(f"{variant.name} {dataset}/{sequence}/{mode}", len(database) - gap - 1)
        for query in describe_queries(networks, query_sequence, query_mode, gap + 1, maps, workers, work):
            if query.index >= len(database):
                break
            if external is None:
                results.append(localize(query, database, query.index - gap, verifier=verifier, registered=registered))
            elif query.index in external:
                results.append(localize(query, database, verifier=verifier, candidates=external[query.index],
                                        registered=registered))
            progress.step()
        write_verified_run(run_directory(variant.name, dataset, sequence, mode, work), results, variant.confidence)
    maps.clear()
    torch.cuda.empty_cache()


def pending_inter_session_modes(variant: Variant, modes: list[str], work: Path | None = None,
                                force: bool = False) -> list[str]:
    """The modes of ``modes`` whose inter-session run is not complete (all of them with ``force``)."""
    dataset = INTER_SESSION["dataset"]
    return [mode for mode in modes if force or not is_complete(
        variant.name, dataset, INTER_SESSION_SEQUENCE, mode, work,
        variant.registered_candidates(dataset, INTER_SESSION_SEQUENCE, mode))]


def run_inter_session(networks: Networks, modes: list[str], work: Path | None = None, workers: int = 4,
                      force: bool = False) -> None:
    """Every Town03 VLP-16 scan under ``modes`` against the map of all Town01 VLP-16 scans (HeLiPR, Table II)."""
    variant, dataset = networks.variant, INTER_SESSION["dataset"]
    pending = pending_inter_session_modes(variant, modes, work, force)
    if not pending:
        print(f"{variant.name} inter-session: done", flush=True)
        return
    database = build_map(networks, Sequence(dataset, INTER_SESSION["database"]), workers, work)
    query_sequence = Sequence(dataset, INTER_SESSION["queries"])
    verifier = variant.verifier_config()
    for mode in pending:
        progress = Progress(f"{variant.name} inter-session {mode}", len(query_sequence))
        results = []
        registered = variant.registered_candidates(dataset, INTER_SESSION_SEQUENCE, mode)
        for query in describe_queries(networks, query_sequence, mode, 0, {}, workers, work):
            results.append(localize(query, database, verifier=verifier, registered=registered))
            progress.step()
        write_verified_run(run_directory(variant.name, dataset, INTER_SESSION_SEQUENCE, mode, work), results,
                           variant.confidence)
    torch.cuda.empty_cache()


def global_descriptors_of(networks: Networks, sequence: Sequence, mode: str, workers: int = 4,
                          work: Path | None = None) -> torch.Tensor:
    """Unit global descriptors float32 (n, 256) of every scan of a sequence under ``mode``."""
    if networks.teacher is not None:
        return describe_teacher_sequence(networks.teacher, networks.head, sequence, mode, workers)
    ensure_input_features(sequence, work)
    return torch.stack([output.descriptor for output in
                        describe_sequence(networks.extractor, networks.head, sequence, mode, workers, cache_root=work)])


def run_global_only(networks: Networks, dataset: str, sequence: str, modes: list[str], work: Path | None = None,
                    workers: int = 4, force: bool = False) -> None:
    """Runs a global-descriptor variant: the 50 nearest database scans of every query, by L2 distance."""
    variant = networks.variant
    gap = get_dataset(dataset).frame_gap
    descriptors = {}
    for mode in modes:
        if not force and is_complete(variant.name, dataset, sequence, mode, work):
            print(f"{variant.name} {dataset}/{sequence}/{mode}: done", flush=True)
            continue
        database_sequence, query_sequence, query_mode = run_sequences(dataset, sequence, mode)
        for scans, scans_mode in ((database_sequence, UPRIGHT), (query_sequence, query_mode)):
            if (scans.name, scans_mode) not in descriptors:
                print(f"{variant.name}: describing {dataset}/{scans.name}/{scans_mode}", flush=True)
                descriptors[scans.name, scans_mode] = global_descriptors_of(networks, scans, scans_mode, workers, work)
        database = descriptors[database_sequence.name, UPRIGHT]
        queries = descriptors[query_sequence.name, query_mode]
        query, candidate, distance = [], [], []
        for index in range(gap + 1, len(database)):
            distances, nearest = nearest_descriptors(queries[index], database[:index - gap],
                                                     ShortlistConfig().candidates)
            query.append(np.full(len(nearest), index))
            candidate.append(nearest.cpu().numpy())
            distance.append(distances[nearest].cpu().numpy())
        save_predictions(run_directory(variant.name, dataset, sequence, mode, work) / PREDICTIONS,
                         np.concatenate(query), np.concatenate(candidate), np.concatenate(distance))
        print(f"{variant.name} {dataset}/{sequence}/{mode}: {len(query)} queries", flush=True)
