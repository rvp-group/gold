# Training

Everything GOLD learns is trained on KITTI: sequences 03 to 10 for training, 02 for validation. The weights in
[`weights/`](../weights) ([MANIFEST.json](../weights/MANIFEST.json)) are the ones every result of the paper was
computed with, so training again is optional: no table or figure needs it. This page lists what training needs, the
commands in order, how long they took for the paper, and the commands of the ablation weights.

The commands below are meant to be run in the container (`docker/run.sh`, see [INSTALL.md](INSTALL.md)), from an
interactive shell, where `GOLD_WORK` is `/work`; any shell with `GOLD_DATA`, `GOLD_WORK` and `GOLD_UTONIA_CKPT` set
works as well. Every tool explains its options with `--help`.

## What you need

- **KITTI with the training files** ([DATASETS.md](DATASETS.md#kitti)): the scans of sequences 02 to 10, the
  SemanticKITTI poses and OverlapNet's training pairs; `tools/prepare_kitti.py` says whether they are ready for
  training.
- **The teacher's weights**, `utonia.pth` ([INSTALL.md](INSTALL.md#the-teachers-weights-utonia)). Only the teacher
  cache needs them.
- **Disk.** The teacher cache takes about 910 GB (about 52 MB per scan, 17,559 scans of KITTI 02 to 10); by default
  it lives in `$GOLD_WORK/cache/teacher`, and `--teacher-cache` moves it to another disk. The input features
  of KITTI 02 to 10, which the head trainers compute and cache on first use, take about 29 GB.
- **GPU.** The paper's runs used an NVIDIA RTX 5090 (32 GB). Peak memory allocated by PyTorch: about 11 GB for the
  distillation, 9 GB for the head and 4 GB for the head on the teacher's features over the first few hundred steps of
  a run, and 21 GB for the network trained without distillation over the paper's whole run.
- **Shared memory.** The data-loading processes hand their batches over through shared memory. The paper's runs had
  16 to 24 GB; `docker/run.sh` gives the container 8 GB, so start it for training with
  `GOLD_DOCKER_ARGS="--shm-size=24g" docker/run.sh`. With 8 GB, give the head and the network without distillation
  `--workers 8`, and the head on the teacher's features, whose triplets take about 0.7 GB each, `--workers 2`.

## Commands

The student and its head, then the fits of the second list:

```bash
# 1. Teacher cache of KITTI 02-10 (once; about 0.3 s per scan, 1.5 hours)
python tools/cache_teacher_features.py

# 2. Distillation of the student (Sec. III-A; about 7 hours)
python tools/distill_student.py --out $GOLD_WORK/training/gold_student

# 3. Global-descriptor head on the frozen student (Sec. III-B; about 12 hours; first computes the input features
#    of KITTI 02-10 if they are not cached yet, about half an hour)
python tools/train_head.py --student $GOLD_WORK/training/gold_student/student.pt \
    --out $GOLD_WORK/training/gold_head

# 4. Shell PCA and vocabulary of the second list (a few minutes each)
python tools/fit_shell_pca.py --student $GOLD_WORK/training/gold_student/student.pt \
    --head $GOLD_WORK/training/gold_head/head.pt --out $GOLD_WORK/fits/shell_pca.pt
python tools/fit_vocabulary.py --features shell_context --student $GOLD_WORK/training/gold_student/student.pt \
    --head $GOLD_WORK/training/gold_head/head.pt --shell-pca $GOLD_WORK/fits/shell_pca.pt \
    --out $GOLD_WORK/fits/shell_vocabulary.pt
```

Each run directory holds the weights (`student.pt`, `head.pt` or `network.pt`, in the release format of
[`gold/models/checkpoints.py`](../gold/models/checkpoints.py)) and `log.csv`:

- distillation: the training loss and, every 2000 steps, the cosine similarity between the student's projection and
  the teacher's features on the first 20 scans of KITTI 02, upright and tilted by 90 degrees. The released student
  ends at 0.708 upright and 0.662 tilted. The final weights are kept.
- heads: per epoch, the loss and the KITTI 02 retrieval metrics of OverlapTransformer's protocol (AUC, F1 max, R@1,
  R@1%), upright and tilted by 90 degrees; the epoch with the best upright AUC is kept. The released head was
  epoch 9, AUC 51.93 upright and 54.29 tilted.

To evaluate your weights, put them in a folder with the names of `weights/` and pass it to the runners
(`--weights`) or set `GOLD_WEIGHTS`; a work folder of their own (`--work-root`), sharing the input-feature cache, keeps
their predictions apart from those of the released weights:

```bash
mkdir -p $GOLD_WORK/my_weights
cp $GOLD_WORK/training/gold_student/student.pt $GOLD_WORK/my_weights/gold_student.pt
cp $GOLD_WORK/training/gold_head/head.pt $GOLD_WORK/my_weights/gold_head.pt
cp $GOLD_WORK/fits/shell_pca.pt $GOLD_WORK/fits/shell_vocabulary.pt $GOLD_WORK/my_weights/
mkdir -p $GOLD_WORK/my_runs && ln -s $GOLD_WORK/cache $GOLD_WORK/my_runs/cache
python tools/run_place_recognition.py --weights $GOLD_WORK/my_weights --work-root $GOLD_WORK/my_runs
python tools/evaluate.py --work-root $GOLD_WORK/my_runs
```

## Running time

Measured durations of the runs that produced the released weights, on the workstation of
[INSTALL.md](INSTALL.md#tested-hardware-and-software) (RTX 5090, 12 data-loading processes); the teacher cache from the
rate of `tools/cache_teacher_features.py`:

| Step                                        | Steps                       | Time                          |
|---------------------------------------------|-----------------------------|-------------------------------|
| teacher cache, KITTI 02-10                  | 17,559 scans                | about 1.5 hours               |
| distillation                                | 30 epochs x 3,224 steps     | 7.1 hours                     |
| head on the student                         | 10 epochs x 3,102 steps     | 11.6 hours                    |
| head on the teacher's features              | 10 epochs x 3,102 steps     | 8.2 hours                     |
| network without distillation                | 10 epochs x 3,102 steps     | 16.1 hours                    |
| shell PCA, vocabulary                       |                             | minutes                       |

An epoch of a head trainer includes mining (about 6 minutes for the student's head) and a validation pass over the
4,661 scans of KITTI 02. Every trainer can be stopped and started again with the same command: the distillation
resumes from its last validation or epoch end, the heads after their last finished epoch; finished runs are skipped.

## Ablation weights (Table V(a))

```bash
# No sensor masks: student distilled with random rotations only, and its head
python tools/distill_student.py --no-sensor-masks --out $GOLD_WORK/training/no_sensor_augmentation_student
python tools/train_head.py --student $GOLD_WORK/training/no_sensor_augmentation_student/student.pt \
    --out $GOLD_WORK/training/no_sensor_augmentation_head

# No distillation: backbone and head trained together from scratch (about 16 hours)
python tools/train_no_distillation.py --out $GOLD_WORK/training/no_distillation

# Teacher + NetVLAD: the head on the frozen teacher's features (needs the teacher cache)
python tools/train_teacher_netvlad.py --out $GOLD_WORK/training/teacher_netvlad_head

# Vocabulary of plain local features, for two rows of Table V(a), on the method's student and head
python tools/fit_vocabulary.py --features plain_cells --student weights/gold_student.pt --head weights/gold_head.pt \
    --out $GOLD_WORK/fits/plain_feature_vocabulary.pt
```

The run spread of Table V(a) compares the method with two more runs of the whole chain (student, head, shell PCA,
vocabulary). These two runs differ from the method's student in two ways, not one: their random seed, and an extra
augmentation, a random offset of the voxel grid by up to one voxel along each axis (`--voxel-shift`), which the
method's student was trained without. Their spread therefore bounds the run-to-run variation of the recipe with and
without this offset, not of a fixed recipe.

```bash
for run in "a 1" "b 2"; do
    set -- $run
    python tools/distill_student.py --voxel-shift --seed $2 --out $GOLD_WORK/training/seed_$1_student
    python tools/train_head.py --student $GOLD_WORK/training/seed_$1_student/student.pt --seed $2 \
        --out $GOLD_WORK/training/seed_$1_head
    python tools/fit_shell_pca.py --student $GOLD_WORK/training/seed_$1_student/student.pt \
        --head $GOLD_WORK/training/seed_$1_head/head.pt --out $GOLD_WORK/fits/seed_$1_shell_pca.pt
    python tools/fit_vocabulary.py --features shell_context --student $GOLD_WORK/training/seed_$1_student/student.pt \
        --head $GOLD_WORK/training/seed_$1_head/head.pt --shell-pca $GOLD_WORK/fits/seed_$1_shell_pca.pt \
        --out $GOLD_WORK/fits/seed_$1_shell_vocabulary.pt
done
```

The `"training"` field of every entry of [MANIFEST.json](../weights/MANIFEST.json) gives the command of that file.

## Recipe details

These follow the code of the paper's runs; the paper states them in fewer words.

- **Teacher cache.** The teacher runs once per upright scan with its serialization shuffle off and the voxel
  representatives of scan `i` drawn with seed `i`, so the cache can be built again. The cache of the paper's runs was
  built with the shuffle on and unseeded representatives; a cache built with this tool agrees with it to a mean
  per-point cosine similarity of 0.984, as closely as two builds of the paper's cache agree with each other.
- **Training rotations.** Every training scan is rotated about its sensor origin by the identity with probability
  0.2, by a uniform rotation about the vertical axis with probability 0.2, and by a rotation drawn uniformly over
  SO(3) otherwise; scans are voxelized after the rotation. The network trained without distillation phases the
  rotations in: all upright in its first epoch, the full mix from the fourth, and only epochs from the fourth on can
  be kept.
- **Sensor masks** (distillation, network without distillation): beam subsampling, a shorter maximum range, a
  narrower vertical field of view, random point dropping and an occluded azimuth sector, each with its own
  probability, applied in the upright frame before the rotation
  ([`gold/training/augmentation.py`](../gold/training/augmentation.py)).
- **Triplet loss.** Per anchor, the distance to the hardest positive (the farthest from the anchor) plus a margin of
  0.5 is compared with the distance to every negative, and the excesses (a hinge at zero) are summed over the
  negatives; the distances are Euclidean, not squared, between unit descriptors, and the loss of a batch is the mean
  over its anchors.
- **Input features.** The distillation and the network without distillation compute the input features of every
  masked, rotated training scan in the data-loading processes, on the CPU; the head trainers, mining and validation
  read the cached features computed on the GPU, as the evaluation does. The two agree to float32 rounding except the
  log-anisotropy of about 0.1 % of the points, whose neighbors are nearly collinear or coplanar.
- **Validation of the heads.** KITTI 02 with OverlapTransformer's protocol: database `j <= i - 100`, revisits with an
  overlap above 0.3 (the overlaps of the paper's runs ship with the code), precision-recall sweep from scan 150; the
  AUC is compared as logged, with two decimals.

## Seeds and reproducibility

`--seed` (default 0) fixes the initialization of the networks and every random draw of the data: the order of the
training items, the sensor masks, rotations, triplet members and voxel representatives of every item, whatever the
number of loading processes. The GPU kernels are not deterministic (atomic additions in the backward pass of the
sparse convolutions), so two runs with the same seed agree on their first optimizer step and then drift apart by
floating-point rounding, as two runs of the same command did for the paper. The released weights come from runs
without a fixed seed and cannot be reproduced bit for bit; a new run reproduces the recipe and, within the spread of
Table V(a), the results.

The options grouped under "quick checks only" (`--epochs`, `--epoch-steps`, `--validation-scans`,
`--train-sequences`, ...) shorten a run to test the setup; they are not meant for results.
