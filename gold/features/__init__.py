"""Orientation-free input features of the student and their cache.

- ``gold.features.invariant``: the seven per-point features (log-range and covariance eigen-features), on the GPU;
- ``gold.features.cache``: one float16 file per scan under ``<work root>/cache/input_features``.
"""
from gold.features.cache import cache_directory, cache_path, compute_cached_features, ensure_input_features, \
    load_input_features
from gold.features.invariant import IN_CHANNELS, NEIGHBORS, NUM_FEATURES, invariant_features, model_input

__all__ = ["IN_CHANNELS", "NEIGHBORS", "NUM_FEATURES", "cache_directory", "cache_path", "compute_cached_features",
           "ensure_input_features", "invariant_features", "load_input_features", "model_input"]
