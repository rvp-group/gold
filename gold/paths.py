"""Where the data, the outputs and the weights live.

Every location can be set with an environment variable or passed explicitly to the tools:

    GOLD_DATA     prepared datasets (see docs/DATASETS.md)            default: <repository>/data
    GOLD_WORK     caches, predictions, metrics, tables and figures    default: <repository>/work
    GOLD_WEIGHTS  released and trained weights                        default: <repository>/weights
"""
import os
from pathlib import Path

REPOSITORY = Path(__file__).resolve().parent.parent


def _root(variable: str, default: str) -> Path:
    return Path(os.environ.get(variable, REPOSITORY / default)).expanduser()


def data_root() -> Path:
    return _root("GOLD_DATA", "data")


def work_root() -> Path:
    return _root("GOLD_WORK", "work")


def weights_root() -> Path:
    return _root("GOLD_WEIGHTS", "weights")
