"""Weight files of the release and their loaders.

Every file is a plain dict that loads with ``torch.load(path, weights_only=True)``::

    {"state_dict": {name: tensor, ...}, "config": {"kind": <kind>, ...}}       config: plain Python types only

| kind           | config                                    | state_dict                                          |
|----------------|-------------------------------------------|-----------------------------------------------------|
| "student"      | in_channels                               | ``Student``: ``backbone.*``, ``projection.*``         |
| "netvlad_head" | input_dim, mlp_dim, clusters,             | ``NetVLADHead``: ``mlp.*``, ``assignment.*``,         |
|                | descriptor_dim                            | ``centroids``, ``projection.*``                       |
| "end_to_end"   | mlp_dim, clusters, descriptor_dim         | ``EndToEndNetwork``: ``backbone.*``, ``head.*``       |
| "shell_pca"    | radii, cell_size, dimensions              | ``mean`` float32 (S, D), ``axes`` float32 (S, D, P)   |
| "vocabulary"   | features, num_words, dim (+ cell_size)    | ``words`` float32 (C, dim), unit rows                |

For the shell PCA, S = 6 shells, D = 256 (plain local features) and P = ``dimensions`` = 32 principal axes per
shell, as columns in order of decreasing variance. A vocabulary's ``features`` names the descriptors its words
were fitted on: ``"shell_context"`` (the second list of the method) or ``"plain_cells"`` (plain local features
averaged in ``cell_size`` cells, used by two ablation rows).
"""
import os
from pathlib import Path

import torch

from gold.models.end_to_end import EndToEndNetwork
from gold.models.head import NetVLADHead
from gold.models.student import FrozenStudent, Student

STUDENT, HEAD, END_TO_END, SHELL_PCA, VOCABULARY = "student", "netvlad_head", "end_to_end", "shell_pca", "vocabulary"


def save_checkpoint(path: Path | str, kind: str, state_dict: dict[str, torch.Tensor], config: dict) -> None:
    """Writes a weight file atomically (temporary name, then rename)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    torch.save({"state_dict": dict(state_dict), "config": {"kind": kind, **config}}, temporary)
    os.replace(temporary, path)


def load_checkpoint(path: Path | str, kind: str | None = None) -> tuple[dict[str, torch.Tensor], dict]:
    """(state_dict on the CPU, config) of a weight file; checks its kind when ``kind`` is given."""
    payload = torch.load(path, map_location="cpu", weights_only=True)
    config = payload["config"]
    if kind is not None and config.get("kind") != kind:
        raise ValueError(f"{path} holds a '{config.get('kind')}', expected a '{kind}'")
    return payload["state_dict"], config


def load_student(path: Path | str, device: str = "cuda") -> Student:
    """The distilled student with its projector, as trained (train mode, serialization shuffle on)."""
    state_dict, config = load_checkpoint(path, STUDENT)
    student = Student(config["in_channels"])
    student.load_state_dict(state_dict)
    return student.to(device)


def load_frozen_student(path: Path | str, device: str = "cuda") -> FrozenStudent:
    """The distilled student, frozen and configured for deterministic inference (see ``FrozenStudent``)."""
    student = load_student(path, device="cpu")
    return FrozenStudent(student.backbone, student.projection).to(device)


def load_head(path: Path | str, device: str = "cuda") -> NetVLADHead:
    """A NetVLAD head in eval mode (on the student's or, for the ablation, on the teacher's features)."""
    state_dict, config = load_checkpoint(path, HEAD)
    head = NetVLADHead(config["input_dim"], config["mlp_dim"], config["clusters"], config["descriptor_dim"])
    head.load_state_dict(state_dict)
    return head.to(device).eval()


def load_end_to_end(path: Path | str, device: str = "cuda") -> tuple[FrozenStudent, NetVLADHead]:
    """The network of the "no distillation" ablation, split as the method: (frozen backbone, head in eval mode)."""
    state_dict, config = load_checkpoint(path, END_TO_END)
    network = EndToEndNetwork(config["mlp_dim"], config["clusters"], config["descriptor_dim"])
    network.load_state_dict(state_dict)
    return FrozenStudent(network.backbone).to(device), network.head.to(device).eval()


def load_shell_pca(path: Path | str, device: str = "cuda") -> tuple[dict[str, torch.Tensor], dict]:
    """({"mean": (S, D), "axes": (S, D, P)} float32 on ``device``, config) of a shell PCA basis."""
    state_dict, config = load_checkpoint(path, SHELL_PCA)
    return {name: tensor.to(device) for name, tensor in state_dict.items()}, config


def load_vocabulary(path: Path | str, device: str = "cuda") -> tuple[torch.Tensor, dict]:
    """(words float32 (C, dim) on ``device``, config) of a vocabulary of the match kernel."""
    state_dict, config = load_checkpoint(path, VOCABULARY)
    return state_dict["words"].to(device), config
