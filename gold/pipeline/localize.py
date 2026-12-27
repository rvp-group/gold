"""The three stages of a query against a map (Sec. III and Table VI): describe the scan (``describe_scan``),
retrieve its candidate list (``retrieve``), verify the shortlist (``verify_shortlist``); ``localize`` chains the last
two.

``describe_scan`` takes a scan as it comes from the sensor: it computes the input features, voxelizes the scan and
runs the networks on it alone. The runners describe whole sequences in batches of 8 instead
(``gold.pipeline.runs``), which gives the same representation up to the bf16 rounding of the networks, whose output
depends slightly on the batch.
"""
from dataclasses import dataclass

import numpy as np
import torch

from gold.datasets.frames import batch_frames, to_device
from gold.datasets.registry import UPRIGHT
from gold.features import compute_cached_features, model_input
from gold.geometry import mode_rotation
from gold.geometry.voxel_grid import voxelize
from gold.models import ScanOutput, global_descriptors
from gold.pipeline.representation import Map, ScanRepresentation
from gold.pipeline.variants import Networks
from gold.retrieval.match_kernel import similarities
from gold.retrieval.shortlist import ShortlistConfig, candidate_list
from gold.verification.verifier import VerifierConfig, VerifierScores, verify


@torch.no_grad()
def network_output(networks: Networks, xyz: np.ndarray, index: int, mode: str = UPRIGHT,
                   workers: int = 8) -> ScanOutput:
    """The student and head on one raw scan, float32 (N, 3) in its sensor frame, rotated as in ``mode``: input
    features computed with ``workers`` threads (float16, as cached), voxel representatives seeded with ``index``."""
    inputs = model_input(compute_cached_features(xyz, workers))
    sample = voxelize(xyz @ mode_rotation(mode, index).T, inputs, np.arange(len(xyz)), seed=index)
    batch = to_device(batch_frames([sample]))
    features = networks.extractor(batch)[0]
    return ScanOutput(index, batch["coord"], features, global_descriptors(networks.head, [features])[0])


def describe_global(networks: Networks, xyz: np.ndarray, index: int, mode: str = UPRIGHT,
                    workers: int = 8) -> torch.Tensor:
    """Unit global descriptor float32 (256,) of one raw scan (the global-descriptor variants)."""
    return network_output(networks, xyz, index, mode, workers).descriptor


def describe_scan(networks: Networks, xyz: np.ndarray, index: int, mode: str = UPRIGHT,
                  workers: int = 8) -> ScanRepresentation:
    """Representation of one raw scan (random subsets seeded with ``index``), as a map stores it."""
    return networks.describer(network_output(networks, xyz, index, mode, workers))


@torch.no_grad()
def retrieve(query: ScanRepresentation, database: Map, end: int | None = None,
             config: ShortlistConfig = ShortlistConfig()) -> tuple[list[int], list[float]]:
    """Candidate list of a query among the first ``end`` scans of a map (all by default): scan indices in
    verification order and their global-descriptor distances. The second list is used when the map has one."""
    end = len(database) if end is None else end
    kernel = None
    if database.words is not None:
        kernel = similarities(query.words[:, None], database.words, database.word_counts)[0, :end]
    return candidate_list(query.descriptor, database.descriptors[:end], kernel, config)


def verify_shortlist(query: ScanRepresentation, database: Map, candidates: list[int],
                     config: VerifierConfig = VerifierConfig()) -> VerifierScores:
    """Verifier scores and poses of the candidates (map indices) of a query."""
    return verify(query, database, torch.tensor(candidates, dtype=torch.long, device=database.descriptors.device),
                  config)


@dataclass
class QueryResult:
    """The candidate list of one query with the scores of its verified shortlist (NumPy, for the run files)."""

    query: int
    candidates: np.ndarray        # int64 (L,), verification order
    global_distance: np.ndarray   # float32 (L,)
    verified: int                 # the first ``verified`` candidates were verified
    scores: dict                  # name -> float32 (verified,): spectral, overlap, visibility, num_matches,
                                  # translation; pose float32 (verified, 4, 4), candidate <- query, NaN if unregistered


def localize(query: ScanRepresentation, database: Map, end: int | None = None,
             shortlist: ShortlistConfig = ShortlistConfig(), verifier: VerifierConfig = VerifierConfig(),
             candidates: tuple[list[int], list[float]] | None = None, registered: int | None = None) -> QueryResult:
    """Retrieval and verification of one query. ``candidates``: a candidate list from elsewhere (indices, distances)
    in place of the retrieval. ``registered``: candidates verified, from the first (default: the shortlist, 25; the
    runs Table VII is scored from verify the whole list, ``gold.pipeline.variants.Variant.registered_candidates``)."""
    indices, distances = retrieve(query, database, end, shortlist) if candidates is None else candidates
    count = min(shortlist.shortlist if registered is None else registered, len(indices))
    scores = verify_shortlist(query, database, indices[:count], verifier)
    pose = torch.zeros(count, 4, 4, device=scores.rotation.device)
    pose[:, :3, :3] = scores.rotation
    pose[:, :3, 3] = scores.offset
    pose[:, 3, 3] = 1.0
    pose[torch.isnan(scores.rotation).any(2).any(1)] = float("nan")
    values = torch.stack([scores.spectral, scores.overlap, scores.visibility, scores.num_matches.float(),
                          scores.translation]).cpu().numpy()
    return QueryResult(query=query.index, candidates=np.asarray(indices, dtype=np.int64),
                       global_distance=np.asarray(distances, dtype=np.float32), verified=count,
                       scores=dict(spectral=values[0], overlap=values[1], visibility=values[2],
                                   num_matches=values[3], translation=values[4], pose=pose.cpu().numpy()))
