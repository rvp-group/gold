"""Training of GOLD: everything that is learned, on KITTI only (Sec. III, Sec. IV-A "Data and training").

- ``teacher_cache``: the teacher's features of the KITTI training and validation scans, computed once and stored;
- ``augmentation``: the random sensor masks of the distillation;
- ``distillation``: the student, distilled from the teacher under sensor masks and random rotations (Sec. III-A,
  Eq. 1);
- ``triplets``: OverlapTransformer's anchor groups, triplet sampling with mined negatives, triplet loss;
- ``validation``: retrieval on KITTI 02, which selects the epoch of every global-descriptor head;
- ``triplet_training``: the epoch loop shared by the three triplet trainers (mining, validation, best epoch, resume);
- ``head``: the NetVLAD head on the frozen student (Sec. III-B);
- ``teacher_head``: the same head on the frozen teacher's cached features (Table V(a), "teacher + NetVLAD");
- ``no_distillation``: backbone and head trained together from scratch (Table V(a), "no distillation");
- ``common``: seeded epoch order, logs and resumable run directories shared by the trainers.

Every trainer writes its weights in the release format (``gold.models.checkpoints``). The tools in ``tools/`` are the
entry points; docs/TRAINING.md gives the commands of every weight file of the paper.
"""
