"""The verifier (Sec. III-D): mutual matches, spectral consistency, registration, overlap and free space.

- ``gold.verification.verifier``: the batched verifier of a query's shortlist;
- ``gold.verification.registration``: weighted Kabsch, ICP and the overlap of the aligned clouds;
- ``gold.verification.free_space``: range images and the free-space consistency of a registration.
"""
from gold.verification.verifier import VerifierConfig, VerifierScores, verify

__all__ = ["VerifierConfig", "VerifierScores", "verify"]
