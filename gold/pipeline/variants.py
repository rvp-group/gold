"""The method and the ablation rows of the paper (Table V), as named presets, and the runs each one appears in.

``gold`` is the method: student and head, NetVLAD list and shell-context match-kernel list, verifier on
shell-context descriptors with one registration hypothesis, ranked by lambda * overlap * vis^2 with confidence
1 / (1 + lambda). Every other preset changes one ingredient:

    netvlad_only               the method's global descriptor alone (top-50 by L2 distance)
    no_sensor_augmentation     global descriptor of the student distilled without sensor masks
    no_distillation            global descriptor of the backbone and head trained together from scratch
    teacher_netvlad            global descriptor of a NetVLAD head on the frozen teacher
    verifier_plain             verifier on plain local features (the paper's MLP features), second list from the
                               plain-feature match kernel
    shell_matching_plain_list  verifier on shell-context descriptors, second list from the plain-feature match kernel
    no_second_list             NetVLAD list alone, its first 25 verified
    bevplace_shortlist         BEVPlace++'s 50 candidates instead of the method's lists, its first 25 verified
    seed_a, seed_b             the method with a student, head, shell PCA and vocabulary of another run (other seed,
                               random voxel-grid shift in the distillation): the row "run spread"

Every run ranks the first 25 candidates of each list; the runs Table VII is scored from register the whole list
(``Variant.registered_candidates``). Weight files are named relative to the weights root (``gold.paths.weights_root``).
"""
from dataclasses import dataclass
from pathlib import Path

from gold.datasets import DATASETS
from gold.datasets.registry import TILT90, UPRIGHT
from gold.evaluation.pose import TABLE_SETTINGS
from gold.models import FrozenStudent, NetVLADHead, Teacher, load_end_to_end, load_frozen_student, load_head, \
    load_shell_pca, load_vocabulary
from gold.paths import weights_root
from gold.pipeline.representation import PLAIN, PLAIN_CELLS, SHELL_CONTEXT, DescriptionConfig, ScanDescriber
from gold.retrieval.shell_context import ShellConfig
from gold.retrieval.shortlist import ShortlistConfig
from gold.verification.verifier import VerifierConfig

STUDENT, END_TO_END, TEACHER = "student", "end_to_end", "teacher"
BEVPLACE = "bevplace"
LEVELED_SUFFIX = "_leveled"


def method_runs() -> tuple[tuple[str, str, str], ...]:
    """(dataset, sequence, mode) of every within-session run of the method in the paper (Tables I-IV and VII-XVIII):
    all sequences under their dataset's modes, plus the leveled YUTO MMS sequences upright."""
    runs = [(name, sequence, mode) for name, spec in DATASETS.items() for sequence in spec.sequences
            for mode in spec.modes]
    runs += [("yuto_mms", sequence + LEVELED_SUFFIX, UPRIGHT) for sequence in DATASETS["yuto_mms"].sequences]
    return tuple(runs)


def ablation_runs() -> tuple[tuple[str, str, str], ...]:
    """The runs of the columns of Table V: Newer College upright and tilted by 90 degrees, Oxford forests and HeLiPR
    upright, KITTI 00 tilted by 90 degrees."""
    modes = {"newer_college": (UPRIGHT, TILT90), "oxford_forests": (UPRIGHT,), "helipr": (UPRIGHT,), "kitti": (TILT90,)}
    return tuple((name, sequence, mode) for name, dataset_modes in modes.items()
                 for sequence in DATASETS[name].sequences for mode in dataset_modes)


def pose_runs() -> tuple[tuple[str, str, str], ...]:
    """The runs Table VII is scored from (``gold.evaluation.pose.TABLE_SETTINGS``): the Newer College sequences, HeLiPR
    Town03 VLP-16 and KITTI 00 upright, KITTI 00 tilted by 90 degrees."""
    return tuple((setting.dataset, sequence, setting.mode) for setting in TABLE_SETTINGS
                 for sequence in setting.sequences)


@dataclass(frozen=True)
class Variant:
    name: str
    network: str = STUDENT                        # STUDENT, END_TO_END (one file) or TEACHER (Utonia + head)
    student: str | None = "gold_student.pt"       # student or end-to-end network
    head: str | None = "gold_head.pt"
    local_features: str | None = SHELL_CONTEXT    # SHELL_CONTEXT, PLAIN, or None: global descriptor only
    second_list: str | None = SHELL_CONTEXT       # match kernel of the second list: SHELL_CONTEXT, PLAIN_CELLS, None
    shell_pca: str | None = "shell_pca.pt"
    vocabulary: str | None = "shell_vocabulary.pt"
    external_shortlist: str | None = None         # BEVPLACE: candidates from reference/bevplace/shortlists
    hypotheses: int = 1                           # registration hypotheses per candidate
    confidence: str = "spectral"                  # confidence of a verified candidate (gold.evaluation.ranking)
    paper_runs: tuple = ()                        # (dataset, sequence, mode) of the paper
    pose_runs: tuple = ()                         # runs that register the whole candidate list

    @property
    def global_only(self) -> bool:
        return self.local_features is None

    def registered_candidates(self, dataset: str, sequence: str, mode: str) -> int:
        """Candidates of each list the verifier registers in a run. Only the first 25 are ranked by their scores,
        in every run. The runs Table VII is scored from register the whole list (50), as the paper's pose runs did:
        the protocol's removal of too recent candidates can make the first admissible candidate of a query one
        beyond the 25 verified ones (long stops), and Table VII scores the registration of that candidate. Every
        other run, and a query localized online (``gold.pipeline.localize``), registers the 25 it ranks."""
        config = ShortlistConfig()
        return config.candidates if (dataset, sequence, mode) in self.pose_runs else config.shortlist

    def verifier_config(self) -> VerifierConfig:
        return VerifierConfig(hypotheses=self.hypotheses)


PLAIN_VOCABULARY = "ablation/plain_feature_vocabulary.pt"

VARIANTS = {variant.name: variant for variant in (
    Variant("gold", paper_runs=method_runs(), pose_runs=pose_runs()),
    Variant("netvlad_only", local_features=None, second_list=None, shell_pca=None, vocabulary=None,
            paper_runs=ablation_runs()),
    Variant("no_sensor_augmentation", student="ablation/no_sensor_augmentation_student.pt",
            head="ablation/no_sensor_augmentation_head.pt", local_features=None, second_list=None, shell_pca=None,
            vocabulary=None, paper_runs=ablation_runs()),
    Variant("no_distillation", network=END_TO_END, student="ablation/no_distillation.pt", head=None,
            local_features=None, second_list=None, shell_pca=None, vocabulary=None, paper_runs=ablation_runs()),
    Variant("teacher_netvlad", network=TEACHER, student=None, head="ablation/teacher_netvlad_head.pt",
            local_features=None, second_list=None, shell_pca=None, vocabulary=None, paper_runs=ablation_runs()),
    Variant("verifier_plain", local_features=PLAIN, second_list=PLAIN_CELLS, shell_pca=None,
            vocabulary=PLAIN_VOCABULARY, paper_runs=ablation_runs()),
    Variant("shell_matching_plain_list", second_list=PLAIN_CELLS, vocabulary=PLAIN_VOCABULARY,
            paper_runs=ablation_runs()),
    Variant("no_second_list", second_list=None, vocabulary=None, paper_runs=ablation_runs()),
    Variant("bevplace_shortlist", second_list=None, vocabulary=None, external_shortlist=BEVPLACE,
            paper_runs=ablation_runs()),
    Variant("seed_a", student="ablation/seed_a_student.pt", head="ablation/seed_a_head.pt",
            shell_pca="ablation/seed_a_shell_pca.pt", vocabulary="ablation/seed_a_shell_vocabulary.pt",
            paper_runs=ablation_runs()),
    Variant("seed_b", student="ablation/seed_b_student.pt", head="ablation/seed_b_head.pt",
            shell_pca="ablation/seed_b_shell_pca.pt", vocabulary="ablation/seed_b_shell_vocabulary.pt",
            paper_runs=ablation_runs()),
)}


def get_variant(name: str) -> Variant:
    if name not in VARIANTS:
        raise KeyError(f"unknown variant '{name}', expected one of {sorted(VARIANTS)}")
    return VARIANTS[name]


@dataclass
class Networks:
    """The loaded networks of a variant: ``extractor`` and ``head`` (student or end-to-end network), or ``teacher``
    and ``head``; ``describer`` for the variants that verify."""

    variant: Variant
    head: NetVLADHead
    extractor: FrozenStudent | None = None
    teacher: Teacher | None = None
    describer: ScanDescriber | None = None

    @property
    def descriptor_dim(self) -> int:
        return self.head.projection.out_features


def load_networks(variant: Variant, weights: Path | None = None, device: str = "cuda") -> Networks:
    """Loads the weight files of a variant (from ``weights``, default the weights root)."""
    root = Path(weights) if weights is not None else weights_root()
    if variant.network == TEACHER:
        return Networks(variant, head=load_head(root / variant.head, device), teacher=Teacher(device=device))
    if variant.network == END_TO_END:
        extractor, head = load_end_to_end(root / variant.student, device)
    else:
        extractor, head = load_frozen_student(root / variant.student, device), load_head(root / variant.head, device)
    networks = Networks(variant, head=head, extractor=extractor)
    if variant.global_only:
        return networks
    config = DescriptionConfig()
    shell_pca = None
    if variant.shell_pca is not None:
        shell_pca, pca_config = load_shell_pca(root / variant.shell_pca, device)
        shells = ShellConfig(radii=tuple(float(radius) for radius in pca_config["radii"]),
                             cell_size=float(pca_config["cell_size"]), dimensions=int(pca_config["dimensions"]))
        if shells != config.shells:
            raise ValueError(f"{variant.shell_pca} was fitted for {shells}, the method uses {config.shells}")
    words = None
    if variant.vocabulary is not None:
        words, vocabulary_config = load_vocabulary(root / variant.vocabulary, device)
        if vocabulary_config["features"] != variant.second_list:
            raise ValueError(f"{variant.vocabulary} quantizes '{vocabulary_config['features']}', "
                             f"not '{variant.second_list}'")
        if variant.second_list == PLAIN_CELLS and float(vocabulary_config["cell_size"]) != config.plain_cell_size:
            raise ValueError(f"{variant.vocabulary} was fitted on {vocabulary_config['cell_size']} m cells")
    networks.describer = ScanDescriber(head, variant.local_features, shell_pca, variant.second_list, words, config)
    return networks
