"""The network of the "no distillation" ablation (Table V): the student's backbone and the global-descriptor head,
trained together from scratch with the triplet loss of the head, without any teacher.

At inference it is used like the method: the backbone as a ``FrozenStudent`` and the head as a ``NetVLADHead``
(``gold.models.checkpoints.load_end_to_end``).
"""
import spconv.pytorch as spconv
import torch
import torch.nn.functional as F
from litept.model import LitePT
from torch import nn

from gold.features.invariant import IN_CHANNELS
from gold.models.head import NetVLADHead
from gold.models.student import FEATURE_DIM


class EndToEndNetwork(nn.Module):
    def __init__(self, mlp_dim: int = 256, clusters: int = 64, descriptor_dim: int = 256):
        super().__init__()
        self.backbone = LitePT(in_channels=IN_CHANNELS)
        self.head = NetVLADHead(FEATURE_DIM, mlp_dim, clusters, descriptor_dim)

    def set_inference(self, enabled: bool) -> None:
        """Inference: eval mode except the sparse convolutions (see ``gold.models.student``), no serialization
        shuffle, no drop-path. Training: train mode with the shuffle."""
        self.train(not enabled)
        for module in self.backbone.modules():
            if isinstance(module, spconv.SparseModule):
                module.train(True)
            if hasattr(module, "shuffle_orders"):
                module.shuffle_orders = not enabled

    def forward(self, batch: dict, first: int, last: int) -> torch.Tensor:
        """Unit global descriptors, float32 (last - first, descriptor_dim), of the scans first..last-1 of a batch
        (``gold.datasets.frames.batch_frames``, on the GPU), in bf16 autocast."""
        sizes = batch["sizes"][first:last].tolist()
        start = int(batch["sizes"][:first].sum())
        count = sum(sizes)
        part = {key: batch[key][start:start + count] for key in ("coord", "grid_coord", "feat")}
        part["offset"] = torch.cumsum(torch.tensor(sizes, device=batch["feat"].device), 0)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            features = self.backbone(part).feat
            descriptors = torch.stack([self.head(scan) for scan in features.split(sizes)])
        return F.normalize(descriptors.float(), dim=-1)
