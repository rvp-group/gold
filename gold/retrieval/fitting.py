"""The shell PCA basis and the vocabularies of the match kernel: unsupervised statistics of the KITTI training
sequences 03-10, computed once per student (Sec. III-B and III-C).

- Shell PCA: 25 evenly spaced upright scans per sequence, 500 random keypoints per scan (one per occupied 1 m
  cell, drawn from the GPU generator seeded once with 0); for each shell, the mean and the principal axes of the shell
  means of the keypoints whose shell is not empty, in float64.
- Vocabulary of the method's match kernel: every 16th upright scan, the shell-context descriptors of its keypoints
  (selected as in evaluation), 500 of them at random per scan; spherical k-means with 1024 words.
- Vocabulary of the plain-feature match kernel (ablation): every 16th upright scan, the unit mean plain feature of its
  occupied 0.5 m cells, 500 at random per scan; spherical k-means with 256 words.

Spherical k-means starts from random descriptors, assigns every descriptor to the word with the largest dot product,
and replaces every word by the normalized sum of its descriptors (a word left empty by a random descriptor), for 30
iterations. All random draws are seeded. The sums run as atomic GPU additions, so a refit agrees with a fit up to the
rounding of these sums (and of the networks, see ``gold.models``).
"""
import torch
import torch.nn.functional as F

from gold.datasets import Sequence
from gold.datasets.registry import UPRIGHT
from gold.features import ensure_input_features
from gold.models import FrozenStudent, NetVLADHead, describe_sequence, plain_local_features
from gold.retrieval.cells import cell_means, grid_cells, random_subset
from gold.retrieval.shell_context import KeypointConfig, ShellConfig, cell_carriers, select_keypoints, \
    shell_context_descriptors, shell_means

PCA_SCANS_PER_SEQUENCE = 25
PCA_KEYPOINTS_PER_SCAN = 500
PCA_SEED = 0
VOCABULARY_SCAN_STEP = 16
VOCABULARY_SAMPLES_PER_SCAN = 500
DESCRIPTOR_SEED_OFFSET = 777       # the descriptors of scan i are drawn with the seed i + 777
SHELL_CONTEXT_WORDS = 1024
PLAIN_CELL_WORDS = 256
KMEANS_ITERATIONS = 30
KMEANS_SEED = 0
KMEANS_CHUNK = 65536


def pca_scans(length: int, count: int = PCA_SCANS_PER_SEQUENCE) -> list[int]:
    """``count`` evenly spaced scans of a sequence of ``length`` scans."""
    step = max(1, length // count)
    return list(range(step // 2, length, step))[:count]


def vocabulary_scans(length: int, step: int = VOCABULARY_SCAN_STEP) -> list[int]:
    return list(range(0, length, step))


@torch.no_grad()
def shell_mean_samples(extractor: FrozenStudent, head: NetVLADHead, sequences: list[Sequence],
                       shells: ShellConfig = ShellConfig(), workers: int = 4) -> list[torch.Tensor]:
    """Non-empty shell means of random keypoints, per shell: float32 (N_s, 256) on the CPU."""
    torch.manual_seed(PCA_SEED)
    samples = [[] for _ in shells.radii]
    for sequence in sequences:
        ensure_input_features(sequence)
        scans = pca_scans(len(sequence))
        for output in describe_sequence(extractor, head, sequence, UPRIGHT, workers, indices=scans):
            first, _ = grid_cells(output.coord, KeypointConfig().cell_size)
            first = first[torch.randperm(len(first), device=first.device)[:PCA_KEYPOINTS_PER_SCAN]]
            centroids, features = cell_carriers(output.coord, plain_local_features(head, output.features),
                                                shells.cell_size)
            means, counts = shell_means(output.coord[first], centroids, features, shells.radii)
            for shell, collected in enumerate(samples):
                collected.append(means[counts[:, shell] > 0, shell].cpu())
        print(f"shell means of {sequence.dataset}/{sequence.name}: {sum(len(part) for part in samples[0])} "
              f"samples in the first shell", flush=True)
    return [torch.cat(collected) for collected in samples]


def principal_axes(samples: list[torch.Tensor], dimensions: int) -> dict[str, torch.Tensor]:
    """Mean float32 (S, D), the first ``dimensions`` principal axes as columns float32 (S, D, dimensions) and the
    variances along all axes float32 (S, D), in decreasing order, from the samples of each shell."""
    means, axes, variances = [], [], []
    for shell in samples:
        values = shell.double()
        mean = values.mean(0)
        eigenvalues, eigenvectors = torch.linalg.eigh(torch.cov((values - mean).T))
        order = torch.argsort(eigenvalues, descending=True)
        means.append(mean.float())
        axes.append(eigenvectors[:, order[:dimensions]].float())
        variances.append(eigenvalues[order].clamp(min=0).float())
    return {"mean": torch.stack(means), "axes": torch.stack(axes), "variances": torch.stack(variances)}


@torch.no_grad()
def shell_context_samples(extractor: FrozenStudent, head: NetVLADHead, shell_pca: dict[str, torch.Tensor],
                          sequences: list[Sequence], shells: ShellConfig = ShellConfig(),
                          workers: int = 4) -> torch.Tensor:
    """Random shell-context descriptors of every 16th scan, float32 (N, 192) on the CPU."""
    pool = []
    for sequence in sequences:
        ensure_input_features(sequence)
        for output in describe_sequence(extractor, head, sequence, UPRIGHT, workers,
                                        indices=vocabulary_scans(len(sequence))):
            keypoints = select_keypoints(output.coord, output.index)
            descriptors = shell_context_descriptors(output.coord, plain_local_features(head, output.features),
                                                    keypoints, shell_pca, shells)
            keep = random_subset(len(descriptors), VOCABULARY_SAMPLES_PER_SCAN,
                                 output.index + DESCRIPTOR_SEED_OFFSET, descriptors.device)
            pool.append(descriptors[keep].cpu())
        print(f"shell-context descriptors of {sequence.dataset}/{sequence.name}: "
              f"{sum(len(part) for part in pool)} in all", flush=True)
    return torch.cat(pool)


@torch.no_grad()
def plain_cell_samples(extractor: FrozenStudent, head: NetVLADHead, sequences: list[Sequence],
                       cell_size: float = 0.5, workers: int = 4) -> torch.Tensor:
    """Random unit mean plain features of the 0.5 m cells of every 16th scan, float32 (N, 256) on the GPU.

    The cells of the k-th sampled scan of a sequence are drawn with the seed k.
    """
    pool = []
    for sequence in sequences:
        ensure_input_features(sequence)
        for position, output in enumerate(describe_sequence(extractor, head, sequence, UPRIGHT, workers,
                                                            indices=vocabulary_scans(len(sequence)))):
            first, inverse = grid_cells(output.coord, cell_size)
            means = cell_means(plain_local_features(head, output.features), inverse, len(first))
            if len(means) > VOCABULARY_SAMPLES_PER_SCAN:
                means = means[random_subset(len(means), VOCABULARY_SAMPLES_PER_SCAN, position, means.device)]
            pool.append(means)
        print(f"plain-feature cells of {sequence.dataset}/{sequence.name}: {sum(len(part) for part in pool)} in all",
              flush=True)
    return torch.cat(pool)


@torch.no_grad()
def spherical_kmeans(samples: torch.Tensor, words: int, iterations: int = KMEANS_ITERATIONS,
                     seed: int = KMEANS_SEED) -> torch.Tensor:
    """Unit words float32 (words, D) of unit samples float32 (N, D) (on the GPU)."""
    generator = torch.Generator(device="cpu").manual_seed(seed)
    centers = samples[torch.randperm(len(samples), generator=generator)[:words].to(samples.device)].clone()
    for _ in range(iterations):
        assignment = torch.cat([(samples[start:start + KMEANS_CHUNK] @ centers.T).argmax(1)
                                for start in range(0, len(samples), KMEANS_CHUNK)])
        sums = torch.zeros_like(centers).index_add_(0, assignment, samples)
        empty = torch.bincount(assignment, minlength=words) == 0
        if empty.any():
            sums[empty] = samples[torch.randint(len(samples), (int(empty.sum()),), generator=generator)
                                  .to(samples.device)]
        centers = F.normalize(sums, dim=-1)
    return centers
