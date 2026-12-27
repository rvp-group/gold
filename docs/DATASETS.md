# Datasets

GOLD is trained on KITTI and evaluated, without any tuning, on five more datasets (Table I of the paper). This page
says where to download each of them, under which terms, and how to turn the downloads into the prepared data that the
code reads. The preparation tools reproduce the data of the paper exactly: run in the Docker image, they give the scans
and poses the paper was evaluated on, bit for bit (we checked every sequence against the paper's files).

| Dataset | Platform, sensor | Sequences | Scans | Download | Prepared |
|---|---|---|---|---|---|
| [Newer College](#newer-college) | handheld, OS0-128 | 4 | 2,517 | 41 GB | 3.2 GB |
| [Oxford forests](#oxford-forests) | backpack, XT32 / QT64 | 2 | 1,627 | 2.0 GB | 1.9 GB |
| [HeLiPR](#helipr) | vehicle, VLP-16 + OS2-128 | 3 | 24,454 | 70 GB | 16 GB |
| [NTU VIRAL](#ntu-viral) | aerial, 2 x OS1-16 | 18 | 19,175 x 2 | 87 GB | 6.4 GB |
| [YUTO MMS](#yuto-mms) | vehicle, HDL-32E at 45 degrees | 2 | 7,888 | 15 GB | 5.7 GB |
| [KITTI](#kitti) | vehicle, HDL-64E | 00 (evaluation), 02-10 (training) | 4,541 (00) | 80 GB | 44 GB |

"Download" is the size of the archives to download, "Prepared" the size of the prepared data, written by
`tools/prepare_<dataset>.py`. Archives are extracted before preparation; the space they need is given in each section,
and they can be deleted afterwards. Every dataset is distributed by its authors under its own terms, summarized below
as the authors state them: read them before downloading, and cite the papers of the datasets you use.

## Layout of the data root

The prepared data live in the data root: `$GOLD_DATA`, by default `<repository>/data`, mounted at `/data` inside the
container. Every sequence is a folder of single raw scans with one ground-truth pose per scan:

```
<data root>/<dataset>/<sequence>/
    scans/frame_000000.npy, ...    float32 (N, 3): x, y, z of one scan in the sensor frame, meters
    poses.npy                      float64 (n, 4, 4): pose of every scan, world <- sensor
    frames.csv                     provenance of every frame (source message or file, stamps, points)
```

| Dataset folder | Sequences |
|---|---|
| `newer_college` | `stairs`, `cloister`, `maths_easy`, `underground_easy` |
| `oxford_forests` | `evo`, `wytham` |
| `helipr` | `town01_vlp16`, `town03_vlp16`, `town01_os2` |
| `ntu_viral` | `<flight>_horizontal`, `<flight>_vertical` for the 18 flights, `eee_01` to `tnp_03` |
| `yuto_mms` | `B`, `B_leveled`, `C`, `C_leveled` |

KITTI keeps the layout of its benchmark, plus a few files that `tools/prepare_kitti.py` adds:

```
<data root>/kitti/
    sequences/<XX>/velodyne/000000.bin, ...          KITTI odometry, as downloaded (00 and 02 to 10)
    sequences/<XX>/calib.txt
    poses/<XX>.txt                                   KITTI odometry ground truth
    loop_gt/loop_gt_seq00_0.3overlap_inactive.npz    loops of 00 (OverlapTransformer)
    sequences/<XX>/poses.txt                         SemanticKITTI poses (training only)
    overlapnet/train_set<XX>.npz                     OverlapNet training pairs (training only)
```

Scan `k` of a sequence is frame `k` of the protocol: frames are in recording order and the database of a query holds
the earlier frames of its sequence. Where the ground truth has no orientation (NTU VIRAL) or its orientation is not
used (YUTO MMS), the rotation of the pose is the identity; only positions enter the ground truth of the protocol,
which the evaluation recomputes from `poses.npy`. Nothing else is stored.

## Running the preparation tools

The tools run on the CPU; most of their time goes into reading the downloads (227 GB of bags for NTU VIRAL). They
are resumable: a sequence whose `poses.npy` and `frames.csv` exist is skipped, and the scans of an interrupted run are
kept. Each prints its progress and ends with a summary: scans per sequence next to the number of the paper, path
length and median number of points per scan.

In the Docker image ([INSTALL.md](INSTALL.md)), mount the folder of your downloads into the container. For example,
with the downloads under `/path/to/downloads` (a path without spaces):

```bash
export GOLD_DATA=/path/to/data          # the data root; default <repository>/data
GOLD_GPUS= GOLD_DOCKER_ARGS="-v /path/to/downloads:/downloads:ro" docker/run.sh \
    python tools/prepare_newer_college.py --raw "/downloads/newer_college/2021-ouster-os0-128-alphasense"
```

Inside the container the tools write to `/data`, the data root. The commands of the sections below are written
without the Docker prefix: with it, `/path/to/downloads` becomes `/downloads`. Without Docker, the tools need Python
3.10 or newer with `numpy`, `scipy` and `rosbags` at the versions of `docker/requirements.txt`; with other versions
the result may differ from the paper's data in the last bit. Symbolic links in the data root must point to places
that are also visible inside the container.

## Newer College

Handheld device with an Ouster OS0-128: the 2021 multi-camera collections of the Newer College dataset (Ramezani et
al., IROS 2020; Zhang et al., 2021). Sequences: Stairs, Cloister, Maths-Easy and Underground-Easy.

**Download.** From the authors' [Hugging Face dataset](https://huggingface.co/datasets/ori-drs/newer_college_dataset),
linked from the [dataset website](https://ori-drs.github.io/newer-college-dataset/), folder
`2021-ouster-os0-128-alphasense`: the ROS bags and the ground truth of the four sequences, 41 GB.

| Sequence | Files (in `2021-ouster-os0-128-alphasense/`) | Size |
|---|---|---|
| Stairs | `collection 1 - newer college/2021-07-01-10-40-50_0-stairs.bag` | 6.0 GB |
| | `collection 1 - newer college/ground_truth/gt-nc-stairs.csv` | 99 kB |
| Cloister | `collection 2 - newer college/2021-12-02-10-15-59_0-cloister.bag` | 10.7 GB |
| | `collection 2 - newer college/2021-12-02-10-19-05_1-cloister.bag` | 5.1 GB |
| | `collection 2 - newer college/ground_truth/gt-nc-cloister.csv` | 318 kB |
| Maths-Easy | `collection 3 - maths institute/2021-04-07-13-49-03_0-math-easy.bag` | 9.3 GB |
| | `collection 3 - maths institute/2021-04-07-13-52-31_1-math-easy.bag` | 1.8 GB |
| | `collection 3 - maths institute/ground_truth/gt_state_easy.csv` | 196 kB |
| Underground-Easy | `collection 4 - underground mine/2021-04-12-11-06-47-easy.bag` | 8.0 GB |
| | `collection 4 - underground mine/ground truth/tum_format/easy_gt_state_tum.csv` | 162 kB |

For example with the Hugging Face command-line client (`hf`, in the image):

```bash
F=2021-ouster-os0-128-alphasense
hf download ori-drs/newer_college_dataset --repo-type dataset --local-dir /path/to/downloads/newer_college \
    "$F/collection 1 - newer college/2021-07-01-10-40-50_0-stairs.bag" \
    "$F/collection 1 - newer college/ground_truth/gt-nc-stairs.csv"
# ... and likewise the other files of the table
```

**Terms.** "This work is licensed under a Creative Commons Attribution-NonCommercial-ShareAlike 4.0 International
License and is intended for non-commercial academic use" (dataset website). The authors ask to cite the Newer College
paper and, for the multi-camera collections, Zhang et al., "Multi-Camera LiDAR Inertial Extension to the Newer College
Dataset" (2021).

**Prepare.** `--raw` is the folder `2021-ouster-os0-128-alphasense` (the bags may be compressed or not):

```bash
python tools/prepare_newer_college.py --raw /path/to/downloads/newer_college/2021-ouster-os0-128-alphasense
```

Frame `f` is the `3f`-th point cloud of `/os_cloud_node/points` (about 3.3 Hz), points at 0.7 to 50 m.

| Sequence | Scans | Path |
|---|---|---|
| `stairs` | 397 | 56 m |
| `cloister` | 929 | 427 m |
| `maths_easy` | 720 | 252 m |
| `underground_easy` | 471 | 162 m |
| total | 2,517 | |

## Oxford forests

Backpack LiDAR in two forests of the Oxford Forest Place Recognition dataset (Oh et al., "Evaluation and Deployment of
LiDAR-based Place Recognition in Dense Forests", IROS 2024): Evo, Finland (Hesai XT32) and Wytham Woods, UK (Hesai
QT64).

**Download.** The Google Drive folder linked from the
[dataset page](https://dynamic.robots.ox.ac.uk/datasets/oxford-forest/). Keep the folder structure of the Drive:

| Files | Size |
|---|---|
| `Single_session_SLAM/evo/slam_clouds/individual_clouds.zip` | 1.36 GB |
| `Single_session_SLAM/evo/slam_clouds/slam_poses.csv` | 112 kB |
| `Single_session_SLAM/wytham/slam_clouds/individual_clouds.zip` | 0.65 GB |
| `Single_session_SLAM/wytham/slam_clouds/slam_poses.csv` | 68 kB |

The archives can stay zipped; an extracted `individual_clouds/` folder next to them is used instead if present.

**Terms.** The dataset page and its README state no license; for uses beyond research, contact the authors.

**Prepare.** `--raw` is the folder that holds `Single_session_SLAM/`:

```bash
python tools/prepare_oxford_forests.py --raw /path/to/downloads/oxford_forests
```

Frame `k` is the `k`-th row of `slam_poses.csv`, a SLAM keyframe: its individual cloud, in the keyframe's sensor
frame, with the points at 0.5 to 100 m, and its SLAM pose.

| Sequence | Scans | Path |
|---|---|---|
| `evo` | 1,002 | 1,480 m |
| `wytham` | 625 | 694 m |
| total | 1,627 | |

## HeLiPR

Vehicle with, among others, a Velodyne VLP-16 and an Ouster OS2-128 (Jung et al., "HeLiPR: Heterogeneous LiDAR Dataset
for Inter-LiDAR Place Recognition under Spatiotemporal Variations", IJRR 2024). Sequences: Town01 with both sensors,
Town03 with the VLP-16.

**Download.** On request: fill in the form of the [download page](https://sites.google.com/view/heliprdataset/download)
(e-mail, name, affiliation and the sequences, here Town01 and Town03); the download links are sent to the e-mail
address. From each town download:

| Files | Size |
|---|---|
| `Town01/LiDAR/Velodyne.tar.gz` | 8.0 GB (11.1 GB extracted) |
| `Town01/LiDAR/Ouster.tar.gz` | 53.5 GB (74.6 GB extracted) |
| `Town01/LiDAR_GT/global_Velodyne_gt.txt`, `Town01/LiDAR_GT/global_Ouster_gt.txt` | 4 MB each |
| `Town03/LiDAR/Velodyne.tar.gz` | 8.4 GB (11.6 GB extracted) |
| `Town03/LiDAR_GT/global_Velodyne_gt.txt` | 4 MB |

and extract the scan archives where they are: `Velodyne.tar.gz` gives `VLP/`, `Ouster.tar.gz` gives `ouster/`.

```bash
cd /path/to/downloads/helipr/Town01/LiDAR && tar xzf Velodyne.tar.gz && tar xzf Ouster.tar.gz
cd /path/to/downloads/helipr/Town03/LiDAR && tar xzf Velodyne.tar.gz
```

**Terms.** The website and the request form state no license. The form asks to keep at most three download
connections at a time.

**Prepare.** `--raw` is the folder that holds `Town01/` and `Town03/`:

```bash
python tools/prepare_helipr.py --raw /path/to/downloads/helipr
```

Frame `k` is every third scan (about 3.3 Hz) among the scans with a ground-truth pose, points at 0.5 to 100 m. The
poses are the global ground truth (UTM, the same frame for both towns, which the inter-session test relies on) minus
a fixed offset of (320,000, 4,161,000, 0) m.

| Sequence | Scans | Path |
|---|---|---|
| `town01_vlp16` | 7,979 | 7,827 m |
| `town03_vlp16` | 8,428 | 8,897 m |
| `town01_os2` | 8,047 | 7,829 m |
| total | 24,454 | |

## NTU VIRAL

Aerial vehicle with two Ouster OS1-16, one horizontal and one vertical (Nguyen et al., "NTU VIRAL: A
Visual-Inertial-Ranging-Lidar Dataset, From an Aerial Vehicle Viewpoint", IJRR 2022). All 18 flights.

**Download.** The [dataset website](https://ntu-aris.github.io/ntu_viral_dataset/) links the authors'
[Hugging Face release](https://huggingface.co/datasets/Yuan-Shenghai/NTU-VIRAL-DATASET), which keeps the bytes of the
original [NTU Data Repository](https://doi.org/10.21979/N9/X39LEK) files: one archive per flight,
`sequences/<flight>.zip` (2.0 to 8.7 GB, 87 GB in total), and the ground truth,
`ground_truth/<flight>/ground_truth.csv`. Each archive extracts to `<flight>/<flight>.bag` (4.3 to 22.7 GB, 227 GB
for all flights):

```bash
hf download Yuan-Shenghai/NTU-VIRAL-DATASET --repo-type dataset --local-dir /path/to/downloads/ntu_viral \
    --include "sequences/*.zip" --include "ground_truth/*"
cd /path/to/downloads/ntu_viral && for archive in sequences/*.zip; do unzip -q "$archive"; done
```

To save space, extract, prepare (`--flight <flight>`) and delete one flight at a time.

**Terms.** "This work is licensed under a Creative Commons Attribution-NonCommercial-ShareAlike 4.0 International
License" and is intended for non-commercial academic use (dataset website).

**Prepare.** `--raw` is the folder that holds `<flight>/<flight>.bag` and `ground_truth/`:

```bash
python tools/prepare_ntu_viral.py --raw /path/to/downloads/ntu_viral                    # all 18 flights
python tools/prepare_ntu_viral.py --raw /path/to/downloads/ntu_viral --flight eee_01    # one flight
```

Every flight gives two sequences with paired frames, `<flight>_horizontal` (`/os1_cloud_node1/points`) and
`<flight>_vertical` (`/os1_cloud_node2/points`). Frame `k`: every third horizontal scan (about 3.3 Hz) inside the time
span of the ground truth, with a ground-truth sample within 0.2 s and a vertical scan within 0.05 s, which becomes
frame `k` of the vertical sequence. Points at 0.5 to 100 m. Both sequences share the poses: the prism position
interpolated at the horizontal scan's stamp, relative to the start of the flight; the ground truth has no
orientation.

| Flight | Scans | Path | Flight | Scans | Path | Flight | Scans | Path |
|---|---|---|---|---|---|---|---|---|
| `eee_01` | 1,121 | 237 m | `rtp_01` | 1,347 | 320 m | `spms_01` | 1,103 | 544 m |
| `eee_02` | 719 | 170 m | `rtp_02` | 792 | 199 m | `spms_02` | 933 | 697 m |
| `eee_03` | 503 | 128 m | `rtp_03` | 1,120 | 304 m | `spms_03` | 692 | 312 m |
| `nya_01` | 1,154 | 159 m | `sbs_01` | 955 | 202 m | `tnp_01` | 1,603 | 252 m |
| `nya_02` | 1,286 | 248 m | `sbs_02` | 1,037 | 183 m | `tnp_02` | 1,315 | 139 m |
| `nya_03` | 1,306 | 315 m | `sbs_03` | 1,053 | 198 m | `tnp_03` | 1,136 | 123 m |

19,175 scans per sensor in total.

## YUTO MMS

Vehicle with a Velodyne HDL-32E mounted about 45 degrees off vertical (Zhang et al., "YUTO MMS: A Comprehensive SLAM
Dataset for Urban Mobile Mapping with Tilted LiDAR and Panoramic Camera Integration", IJRR 2025). Sequences B and C.

**Download.** The [download page](https://ausmlab.github.io/yutomms/download.html) of the
[project website](https://ausmlab.github.io/yutomms) links one Zenodo record per part. The LiDAR data of B and C are:

| Link on the download page | File | Size | MD5 |
|---|---|---|---|
| Sequence B Part1 | `Sequence B Lidar Other Files.zip` | 6.3 GB | `4cfe9aa2af94f657f0e3373bc66c3d2e` |
| Sequence C Part1 | `Sequence C Files.zip` | 16.6 MB | `b95a1eb4c76692070d0874db4468ee32` |
| Sequence C Part2 | `Sequence C Lidar1.zip` | 4.1 GB | `45eaaeb5c5eb419324e172e826cc5a79` |
| Sequence C Part3 | `Sequence C Lidar2.zip` | 4.3 GB | `0f173b7410bb83f0cacefd9e19935e68` |

Extract the four archives in one folder (19 GB); they give `Sequence B Lidar Other Files/`, `Sequence C Files/`,
`Sequence C Lidar1/` and `Sequence C Lidar2/`.

**Terms.** The download page states "CC BY-NC-SA 4.0 License" ("This work is licensed under a Creative Commons
Attribution-NonCommercial-ShareAlike 4.0 International License"); the Zenodo records list Creative Commons Attribution
4.0 International.

**Prepare.** `--raw` is the folder of the extracted archives (a single merged `Sequence B/` or `Sequence C/` folder
also works):

```bash
python tools/prepare_yuto_mms.py --raw /path/to/downloads/yuto_mms
```

Scan `i` (files in the numeric order of their names) was recorded at line `i` of `LidarScanTimestamp.txt`. Frame `k`
is the scan nearest to each tick of a 0.3 s grid (about 3.3 Hz) over the time span shared by the scans and the ground
truth, kept when the two ground-truth samples around it are less than 1 s apart; points at 0.5 to 100 m. Each sequence
is written twice with the same frames and poses: `B` and `C` hold the scans as recorded by the tilted sensor,
`B_leveled` and `C_leveled` the same scans rotated by one fixed rotation per sequence that takes the ground normal of
the mount to vertical (what a user who knows the mount would do; the rotations are constants of
`gold/datasets/prepare/yuto_mms.py`). Poses: the ground-truth position of the panoramic camera, interpolated at the
scan time, minus a fixed offset of (618,000, 4,849,000, 0) m in UTM zone 17N.

| Sequence | Scans | Path |
|---|---|---|
| `B`, `B_leveled` | 3,460 | 7,034 m |
| `C`, `C_leveled` | 4,428 | 9,123 m |
| total | 7,888 | |

The leveled scans are a float64 product rounded to float32; with a BLAS library other than the image's, a few
coordinates may come out one float32 step apart.

## KITTI

Vehicle with a Velodyne HDL-64E (Geiger et al., "Are We Ready for Autonomous Driving? The KITTI Vision Benchmark
Suite", CVPR 2012). Sequence 00 is evaluated (Table I: 4,541 scans); training uses 03 to 10, validation 02 (and 08 for
the settings of the shortlist and of the verifier). Only the evaluation of 00 is needed to reproduce the paper's
results with the released weights; the training files are needed to train again ([TRAINING.md](TRAINING.md)).

**Download.**

- From the [KITTI odometry benchmark](https://www.cvlibs.net/datasets/kitti/eval_odometry.php), for the evaluation
  and the training: `data_odometry_velodyne.zip` ("velodyne laser data", 80 GB), `data_odometry_calib.zip`
  ("calibration files", 1 MB) and `data_odometry_poses.zip` ("ground truth poses", 4 MB).
- From [OverlapTransformer](https://github.com/haomo-ai/OverlapTransformer): for the evaluation,
  `loop_gt_seq00_0.3overlap_inactive.npz` (76 kB,
  [Google Drive](https://drive.google.com/file/d/1upAwJBF-_UIB7R8evW0PuJBM3RnrTbzl/view?usp=sharing)); for the
  training, `train_set_from_overlapnet.zip` (3 MB,
  [Google Drive](https://drive.google.com/file/d/1i333NUC1DnJglXasqkGYCmo9p45Fx28-/view?usp=sharing)).
- From [SemanticKITTI](https://semantic-kitti.org/dataset.html#download), for the training: `data_odometry_labels.zip`
  ("SemanticKITTI label data", 179 MB).

The KITTI downloads need an account on the KITTI website. `loop_gt_seq00_0.3overlap_inactive.npz` holds the
overlap-based loops of sequence 00 that the evaluation uses as revisits (they come from the authors of OverlapNet);
`train_set_from_overlapnet.zip` holds OverlapNet's training pairs (pairs of scans with their overlap); from
SemanticKITTI only the poses are used, which the training uses for distances between scans.

**Terms.** KITTI: "published under the Creative Commons Attribution-NonCommercial-ShareAlike 3.0 License" (KITTI
website). SemanticKITTI is distributed under the Creative Commons Attribution-NonCommercial-ShareAlike license
(SemanticKITTI website). OverlapTransformer's code is under the GPL-3.0 license; its README distributes the two
files above without further terms.

**Arrange.** KITTI keeps the layout of its benchmark: extract the velodyne data of sequences 00 and 02 to 10 (44 GB),
the calibration and the poses, and move them to `<data root>/kitti` (here `/path/to/data/kitti`):

```bash
cd /path/to/downloads/kitti
unzip -q data_odometry_velodyne.zip 'dataset/sequences/0[0-9]/*' 'dataset/sequences/10/*' -x 'dataset/sequences/01/*'
unzip -q data_odometry_calib.zip 'dataset/sequences/0[0-9]/*' 'dataset/sequences/10/*'
unzip -q data_odometry_poses.zip
mkdir -p /path/to/data/kitti && mv dataset/sequences dataset/poses /path/to/data/kitti/
```

Then add the other files and check everything (each file is compared with the one the paper used; without options
the tool only checks):

```bash
python tools/prepare_kitti.py --loop-gt /path/to/downloads/kitti/loop_gt_seq00_0.3overlap_inactive.npz \
    --pairs /path/to/downloads/kitti/train_set_from_overlapnet.zip \
    --labels /path/to/downloads/kitti/data_odometry_labels.zip
```

It writes `kitti/loop_gt/`, `kitti/overlapnet/train_set<XX>.npz` (03 to 10) and `kitti/sequences/<XX>/poses.txt` (the
SemanticKITTI poses of 02 to 10), prints a table of every sequence and says whether the evaluation and the training
have what they need.

| Sequence | Role | Scans |
|---|---|---|
| 00 | evaluation | 4,541 |
| 02 | validation | 4,661 |
| 03, 04, 05, 06, 07 | training | 801, 271, 2,761, 1,101, 1,101 |
| 08 | training, validation of the shortlist and verifier settings | 4,071 |
| 09, 10 | training | 1,591, 1,201 |

The evaluation on 00 takes the positions from the KITTI poses and the calibration (`poses/00.txt`, `calib.txt`). The
training takes them from the SemanticKITTI poses times the LiDAR-to-camera calibration of sequence 00, for every
sequence, as in the paper's runs. Its validation ground truth on 02, the pairs of scans whose overlap exceeds 0.3, was
computed for the paper with the MAD-tree of [MAD-ICP](https://github.com/rvp-group/mad-icp) and ships with the code
(`gold/datasets/prepare/kitti_02_overlaps.npz`, derived from KITTI and shared under its license).
