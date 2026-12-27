"""Retrieval (Sec. III-B and III-C): keypoints and shell-context descriptors, the match kernel of the second list,
and the shortlist that interleaves it with the global-descriptor list.

- ``gold.retrieval.cells``: grids over the voxels of a scan and seeded random subsets;
- ``gold.retrieval.shell_context``: keypoints and their shell-context descriptors (Eq. 2);
- ``gold.retrieval.match_kernel``: the aggregated selective match kernel (Sec. III-C);
- ``gold.retrieval.shortlist``: the two lists and their interleave;
- ``gold.retrieval.fitting``: the shell PCA basis and the vocabularies, fitted on KITTI 03-10.
"""
