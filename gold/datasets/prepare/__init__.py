"""Preparation of the evaluation data from the public downloads (docs/DATASETS.md).

One module per dataset turns its raw recordings into the prepared layout read by ``gold.datasets.Sequence``: single
raw scans in the sensor frame, one ground-truth pose per scan and the provenance of every frame. The scans and poses
are exactly the ones the paper was evaluated on. KITTI keeps the layout of its odometry benchmark;
``gold.datasets.prepare.kitti`` only arranges and checks the downloaded files.

The command-line entry points are ``tools/prepare_<dataset>.py``.
"""
