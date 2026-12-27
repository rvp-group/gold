"""What the map keeps of every scan, and how the networks' output for a scan becomes it (Sec. III-B to III-D).

For every scan, the map stores:

- the unit global descriptor, the key of the first list;
- the keypoints, one voxel per occupied 1 m cell (at most 2000), with their local descriptors in float16: the
  shell-context descriptors (192 values), or for one ablation row the plain local features (256 values);
- the per-word representation of the match kernel, the key of the second list (``gold.retrieval.match_kernel``);
- the cloud the verifier registers: the first voxel of every occupied 0.3 m cell, at most 6000, in a random order
  seeded with the scan index, so that any prefix is a uniform subsample (ICP uses the first 1500 points);
- the range image of the scan in its own frame, in float16 (free-space consistency).

A ``Map`` holds these for a whole sequence as padded GPU tensors, so that the verifier gathers the candidates of a
query with one indexing operation per array; padded keypoints are masked by their counts, padded cloud points lie
far away (``gold.verification.registration.FAR``).
"""
from dataclasses import dataclass, field

import torch

from gold.models import ScanOutput, plain_local_features
from gold.models.head import NetVLADHead
from gold.retrieval.cells import grid_cells, random_subset
from gold.retrieval.match_kernel import plain_cell_descriptors, used_word_counts, word_representation
from gold.retrieval.shell_context import KeypointConfig, ShellConfig, select_keypoints, shell_context_descriptors
from gold.verification.free_space import AZIMUTH_BINS, ELEVATION_BINS, range_image
from gold.verification.registration import FAR

SHELL_CONTEXT = "shell_context"   # local descriptors of the method, and the descriptors of its match kernel
PLAIN = "plain"                   # plain local features at the keypoints (ablation: verifier on plain features)
PLAIN_CELLS = "plain_cells"       # match kernel on plain local features averaged in 0.5 m cells (ablation)
CLOUD_SEED_OFFSET = 10_000_000    # the random order of a scan's cloud is seeded with this plus the scan index


@dataclass(frozen=True)
class DescriptionConfig:
    keypoints: KeypointConfig = field(default_factory=KeypointConfig)
    shells: ShellConfig = field(default_factory=ShellConfig)
    cloud_cell_size: float = 0.3     # one cloud point per occupied cell of this size (meters)
    cloud_points: int = 6000         # cloud points kept at most
    plain_cell_size: float = 0.5     # cells of the plain-feature match kernel (meters)


@dataclass
class ScanRepresentation:
    """What the map stores of one scan (GPU tensors)."""

    index: int                        # scan index in its sequence
    descriptor: torch.Tensor          # float32 (256,), unit global descriptor
    keypoints: torch.Tensor           # float32 (K, 3), in the frame the scan was described in
    local_descriptors: torch.Tensor   # float16 (K, D)
    cloud: torch.Tensor               # float32 (P, 3), random order
    range_image: torch.Tensor         # float16 (AZIMUTH_BINS * ELEVATION_BINS,), infinity for an empty bin
    words: torch.Tensor | None        # float16 (C, D'), per-word representation of the match kernel

    def stored_bytes(self) -> int:
        """Bytes this scan occupies in a map without padding: global descriptor, keypoints, local descriptors,
        match-kernel representation (dense), range image and cloud."""
        tensors = [self.descriptor, self.keypoints, self.local_descriptors, self.cloud, self.range_image]
        if self.words is not None:
            tensors.append(self.words)
        return sum(tensor.numel() * tensor.element_size() for tensor in tensors)


class ScanDescriber:
    """Turns the networks' output for a scan (``gold.models.describe_sequence``) into its ``ScanRepresentation``.

    local_features: ``SHELL_CONTEXT`` or ``PLAIN``; shell_pca: the basis of ``gold.models.load_shell_pca`` (shell
    context only); kernel: ``SHELL_CONTEXT``, ``PLAIN_CELLS`` or None (no second list), with its vocabulary ``words``.
    """

    def __init__(self, head: NetVLADHead, local_features: str, shell_pca: dict[str, torch.Tensor] | None,
                 kernel: str | None, words: torch.Tensor | None, config: DescriptionConfig = DescriptionConfig()):
        if local_features not in (SHELL_CONTEXT, PLAIN):
            raise ValueError(f"unknown local features '{local_features}'")
        if kernel not in (SHELL_CONTEXT, PLAIN_CELLS, None):
            raise ValueError(f"unknown match kernel '{kernel}'")
        if (local_features == SHELL_CONTEXT or kernel == SHELL_CONTEXT) and shell_pca is None:
            raise ValueError("shell-context descriptors need a shell PCA basis")
        if kernel == SHELL_CONTEXT and local_features != SHELL_CONTEXT:
            raise ValueError("the shell-context match kernel quantizes the shell-context keypoint descriptors")
        if (kernel is None) != (words is None):
            raise ValueError("a match kernel needs its vocabulary, and only then")
        self.head, self.local_features, self.shell_pca = head, local_features, shell_pca
        self.kernel, self.words, self.config = kernel, words, config
        shells = config.shells
        self.local_dim = len(shells.radii) * shells.dimensions if local_features == SHELL_CONTEXT \
            else head.mlp[-1].out_features
        self.word_shape = None if words is None else tuple(words.shape)

    @torch.no_grad()
    def __call__(self, output: ScanOutput) -> ScanRepresentation:
        coord, index = output.coord, output.index
        keypoints = select_keypoints(coord, index, self.config.keypoints)
        plain = None
        if self.local_features == SHELL_CONTEXT or self.kernel == PLAIN_CELLS:
            plain = plain_local_features(self.head, output.features)
        if self.local_features == SHELL_CONTEXT:
            local = shell_context_descriptors(coord, plain, keypoints, self.shell_pca, self.config.shells)
        else:
            # The plain features of the keypoints alone: the same values as a row of ``plain`` up to the rounding
            # of a matrix product of another size, and the form the paper's runs used.
            local = plain_local_features(self.head, output.features[keypoints])
        words = None
        if self.kernel == SHELL_CONTEXT:
            words = word_representation(local, self.words)
        elif self.kernel == PLAIN_CELLS:
            cells = plain_cell_descriptors(coord, plain, index, self.config.plain_cell_size)
            words = word_representation(cells, self.words)
        cloud, _ = grid_cells(coord, self.config.cloud_cell_size)
        cloud = cloud[random_subset(len(cloud), self.config.cloud_points, CLOUD_SEED_OFFSET + index, cloud.device)]
        return ScanRepresentation(index=index, descriptor=output.descriptor, keypoints=coord[keypoints],
                                  local_descriptors=local.half(), cloud=coord[cloud],
                                  range_image=range_image(coord).half(), words=words)


class Map:
    """The database of a sequence: every array of ``ScanRepresentation`` for all its scans, padded, on the GPU.

    Fill it with ``add`` (any order), then call ``finish`` before retrieval.
    """

    def __init__(self, size: int, descriptor_dim: int, local_dim: int, word_shape: tuple[int, int] | None,
                 config: DescriptionConfig = DescriptionConfig(), device: str = "cuda"):
        width, points = config.keypoints.max_keypoints, config.cloud_points
        self.descriptors = torch.zeros(size, descriptor_dim, device=device)
        self.keypoints = torch.zeros(size, width, 3, device=device)
        self.local_descriptors = torch.zeros(size, width, local_dim, dtype=torch.float16, device=device)
        self.keypoint_counts = torch.zeros(size, dtype=torch.long, device=device)
        self.clouds = torch.full((size, points, 3), FAR, device=device)
        self.cloud_counts = torch.zeros(size, dtype=torch.long, device=device)
        self.range_images = torch.zeros(size, AZIMUTH_BINS * ELEVATION_BINS, dtype=torch.float16, device=device)
        self.words = None if word_shape is None else \
            torch.zeros(word_shape[0], size, word_shape[1], dtype=torch.float16, device=device)
        self.word_counts = None
        self.stored = [0] * size

    def __len__(self) -> int:
        return len(self.descriptors)

    def add(self, scan: ScanRepresentation) -> None:
        index, keypoints, points = scan.index, len(scan.keypoints), len(scan.cloud)
        self.descriptors[index] = scan.descriptor
        self.keypoints[index, :keypoints] = scan.keypoints
        self.local_descriptors[index, :keypoints] = scan.local_descriptors
        self.keypoint_counts[index] = keypoints
        self.clouds[index, :points] = scan.cloud
        self.cloud_counts[index] = points
        self.range_images[index] = scan.range_image
        if self.words is not None:
            self.words[:, index] = scan.words
        self.stored[index] = scan.stored_bytes()

    def finish(self) -> None:
        """Counts the words every scan uses, once (the match kernel's normalization)."""
        if self.words is not None:
            self.word_counts = used_word_counts(self.words)

    def scan(self, index: int) -> ScanRepresentation:
        """The stored representation of scan ``index`` (views of the map's tensors)."""
        keypoints, points = int(self.keypoint_counts[index]), int(self.cloud_counts[index])
        return ScanRepresentation(index=index, descriptor=self.descriptors[index],
                                  keypoints=self.keypoints[index, :keypoints],
                                  local_descriptors=self.local_descriptors[index, :keypoints],
                                  cloud=self.clouds[index, :points], range_image=self.range_images[index],
                                  words=None if self.words is None else self.words[:, index])


def empty_map(size: int, describer: ScanDescriber, descriptor_dim: int, device: str = "cuda") -> Map:
    """A map for ``size`` scans described by ``describer``."""
    return Map(size, descriptor_dim, describer.local_dim, describer.word_shape, describer.config, device)
