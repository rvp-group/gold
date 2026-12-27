"""The datasets of the paper: registry, sequence reader and preparation from the raw downloads."""
from gold.datasets.registry import DATASETS, DatasetSpec, get_dataset
from gold.datasets.sequence import Sequence

__all__ = ["DATASETS", "DatasetSpec", "Sequence", "get_dataset"]
