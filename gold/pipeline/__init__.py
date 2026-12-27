"""From scans and the trained networks to the run files of the paper.

- ``gold.pipeline.representation``: what the map stores per scan and the ``Map`` of a sequence;
- ``gold.pipeline.variants``: the method and the ablation rows of Table V as named presets, and their weights;
- ``gold.pipeline.localize``: the stages of one query (describe, retrieve, verify), as timed in Table VI;
- ``gold.pipeline.runs``: within-session and inter-session runs written as predictions (``tools/run_*.py``).
"""
