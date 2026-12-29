<h1 align="center">GOLD</h1>

<h3 align="center">Gravity-Free, Orientation-Invariant LiDAR Place Recognition with Utonia-Distilled Features</h3>

<p align="center"><a href="https://arxiv.org/abs/2612.43654">Paper (arXiv:2612.43654)</a></p>

![One LiDAR scan tilted from 0 to 180 degrees and back: the features of the Utonia teacher (above) change with the tilt, those of the GOLD student (below) stay almost unchanged](docs/tilt_teacher_student.gif)

*The features of one LiDAR scan while the scan is tilted from 0 to 180 degrees and back. Each strip is the range image
of the scan in its upright frame, colored by the features that a model computes on the tilted copy. Each model has its
own projection to colors, the same at every angle. The features of the teacher, Utonia, change with the tilt, and
those of GOLD's student stay almost unchanged. The scan is from HeLiPR.*

GOLD recognizes a place it has visited before from a single raw LiDAR scan, whatever the orientation at which the
scan was taken, without an inertial unit, a ground plane or a descriptor built on bird's-eye views or range images.
A compact student network is distilled from a frozen 3D foundation model (Utonia) under random rotations and sensor
masks of its input, so that it reproduces the teacher's upright per-point features from any orientation. On these
features GOLD builds a NetVLAD global descriptor and training-free shell-context local descriptors; a geometric
verifier matches them, ranks the candidates and returns the six-degree-of-freedom relative pose as a by-product.
It is trained on a few KITTI sequences and evaluated zero-shot on handheld, aerial and vehicle datasets.

![GOLD at inference: from a raw scan to the student's point features, the global and the shell-context descriptors, the shortlist, the verification, the re-ranking, and the recognized place with its pose](docs/gold_inference.png)

*GOLD at inference. From a raw scan in any orientation, the student computes point features, which are pooled into one
global descriptor and into shell-context descriptors at keypoints. With both, GOLD retrieves a shortlist of database
scans, verifies each candidate by registering it to the query, and returns the best one as the recognized place, with
its pose.*

This repository holds the code and the trained weights of the [paper](https://arxiv.org/abs/2612.43654), the tools
that reproduce the results the paper reports for GOLD (Tables I to VII, Tables VIII to XVIII in the appendix of the
paper, Figs. 1 and 5) up to the repeatability described in [docs/REPRODUCE.md](docs/REPRODUCE.md#repeatability), and
the code that trains every released weight file.

## Quick start

Everything runs in a Docker image; the commands below are run from the root of the repository.

1. **Build the image** (about two hours, mostly compiling FlashAttention; see [docs/INSTALL.md](docs/INSTALL.md)):

   ```bash
   docker/build.sh
   ```

2. **Get the data.** Download the two files of the Newer College sequence "Stairs" (6 GB) as described in
   [docs/DATASETS.md](docs/DATASETS.md#newer-college) and prepare them into the data root (default `data/`):

   ```bash
   GOLD_GPUS= GOLD_DOCKER_ARGS="-v /path/to/downloads:/downloads:ro" docker/run.sh \
       python tools/prepare_newer_college.py --raw /downloads/newer_college/2021-ouster-os0-128-alphasense \
       --sequence stairs
   ```

3. **The weights** are in [`weights/`](weights): the method's student, head, shell PCA and vocabulary, and those
   of the ablation rows, listed with their checksums and training commands in
   [`weights/MANIFEST.json`](weights/MANIFEST.json). Inference needs nothing else.

4. **Run a small reproduction**: GOLD on Newer College stairs, upright and tilted by 90 degrees (about five minutes
   on the GPU), compared run by run with the paper's runs:

   ```bash
   docker/run.sh scripts/reproduce.sh quick
   ```

   The last lines show R@1, R@25, AUC and R100 of each run next to the paper's. Outputs go to the work root
   (default `work/`): the runs in `work/runs/`, the scores in `work/results/`.

5. **Reproduce a table or everything**: `docker/run.sh scripts/reproduce.sh table2` (or `table1` to `table7`,
   `appendix`, `figures`, `tables`, `all`) prints the table next to the values of the paper. The complete
   reproduction needs all six datasets and takes about half a day; [docs/REPRODUCE.md](docs/REPRODUCE.md) gives the
   run time of each table, where its outputs land and how to read the comparison.

## Hardware

The paper's results were produced on one workstation with an Intel Core i9-14900KF, 64 GB of RAM and an NVIDIA GeForce
RTX 5090 with 32 GB of memory. GOLD keeps its map on the GPU: the peak GPU memory on KITTI 00 is 8,576 MiB (Table VI)
and the map of a HeLiPR sequence takes about 10 GiB; `nvidia-smi` showed 28.5 GB for the inter-session run of Table II
and 31 GB for the HeLiPR run of Table VII (PyTorch's cache included). GPUs with less memory are untested. The
attention layers need a GPU of compute capability 8.0 or newer ([docs/INSTALL.md](docs/INSTALL.md#requirements)).

## Documentation

- [docs/INSTALL.md](docs/INSTALL.md): the Docker image, the teacher's weights, the tested hardware, known pitfalls.
- [docs/DATASETS.md](docs/DATASETS.md): where to download each dataset, its terms, and how to prepare it.
- [docs/REPRODUCE.md](docs/REPRODUCE.md): every table and figure of the paper: command, run time, outputs,
  comparison with the paper, and what to expect from a re-run.
- [docs/TRAINING.md](docs/TRAINING.md): training every released weight file from scratch.
- [reference/README.md](reference/README.md): the paper's numbers the reproduction is compared with.

## Repository layout

```
gold/               the Python package
  datasets/           dataset registry, scan sequences, data preparation
  features/           orientation-free input features and their cache
  geometry/           evaluation and training rotations, voxel grid
  models/             student, teacher, NetVLAD head, weight files
  retrieval/          shell-context descriptors, match kernel, shortlist, fitting of the PCA and the vocabulary
  verification/       geometric verifier: matching, spectral consistency, registration, free space
  pipeline/           describing scans, maps, localizing a query, the runs of the paper and their variants, cost
  evaluation/         protocol, metrics, ranking keys, real tilts, pose accuracy, the paper's tables
  training/           distillation, head training, ablation trainers
  figures/            Figs. 1 and 5
tools/              command-line tools (each has --help): data preparation, runs, evaluation, tables, figures,
                    cost, training
scripts/            reproduce.sh (the paper's results), compare_sequences.py, setup_third_party.sh
weights/            released weights, MANIFEST.json and their license
reference/          the paper's numbers, and the BEVPlace++ outputs Table V(a) and Table VII use
docker/             Dockerfile, build.sh, run.sh, pinned Python packages
docs/               INSTALL, DATASETS, REPRODUCE, TRAINING, and the two pictures of this page
tests/              unit tests: python -m unittest discover -s tests
```

## License

- **Code.** The code and everything else in this repository, except the three items below, are released under the
  BSD 3-Clause license ([LICENSE](LICENSE)).
- **Weights.** The released weights (the files listed in [`weights/MANIFEST.json`](weights/MANIFEST.json)) are
  licensed under the Creative Commons Attribution-NonCommercial-ShareAlike 4.0 International license
  ([CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/), full text in
  [`weights/LICENSE`](weights/LICENSE)): they can be used, shared and adapted for non-commercial purposes, with
  credit and under the same license. They derive from material under similar terms, credited below: the students
  were distilled from the weights of Utonia ([CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/)), and
  every file was trained or fitted on KITTI ([CC BY-NC-SA 3.0](https://creativecommons.org/licenses/by-nc-sa/3.0/)).
- **KITTI ground truth.** The validation ground truth of the training,
  [`gold/datasets/prepare/kitti_02_overlaps.npz`](gold/datasets/prepare/kitti_02_overlaps.npz), derives from KITTI
  and is shared under KITTI's license (CC BY-NC-SA 3.0).
- **Pictures.** The two pictures of this page, [`docs/tilt_teacher_student.gif`](docs/tilt_teacher_student.gif) and
  [`docs/gold_inference.png`](docs/gold_inference.png), are illustrations and are not under the BSD license: they
  show scans of HeLiPR, whose authors state no license, colored by features computed with the released student
  (CC BY-NC-SA 4.0) and, in the first, with the weights of Utonia (CC BY-NC 4.0).

## Acknowledgments

GOLD builds on the work of others, used under their terms:

- **Code.** [LitePT](https://github.com/prs-eth/LitePT) (MIT license) provides the student's backbone, LitePT-S;
  [Utonia](https://github.com/Pointcept/Utonia) (Apache-2.0 license) the teacher. Both are fetched unmodified at
  fixed commits ([docs/INSTALL.md](docs/INSTALL.md#what-is-in-the-image)). The image also contains, among others,
  PyTorch (BSD-3-Clause), FlashAttention (BSD-3-Clause), spconv (Apache-2.0), torch-scatter (MIT), Open3D (MIT),
  timm (Apache-2.0), NumPy and SciPy (BSD) and rosbags (Apache-2.0); [`docker/constraints.txt`](docker/constraints.txt)
  pins every package.
- **Models.** The teacher's weights are Utonia's, released under the CC BY-NC 4.0 license (non-commercial use only)
  and downloaded from its authors ([docs/INSTALL.md](docs/INSTALL.md#the-teachers-weights-utonia)). The released
  students were distilled from Utonia's weights (CC BY-NC 4.0), and every released weight file was trained or fitted
  on KITTI (CC BY-NC-SA 3.0).
- **Datasets.** KITTI (CC BY-NC-SA 3.0) with the poses of SemanticKITTI (CC BY-NC-SA) and the loop ground truth and
  training pairs distributed with OverlapTransformer and OverlapNet; Newer College (CC BY-NC-SA 4.0); the Oxford
  forests and HeLiPR (no license stated by their authors); NTU VIRAL (CC BY-NC-SA 4.0); YUTO MMS (CC BY-NC-SA 4.0 on
  its download page). [docs/DATASETS.md](docs/DATASETS.md) quotes the terms of each and the papers to cite.
- **BEVPlace++.** [`reference/bevplace/`](reference/bevplace) holds outputs of BEVPlace++ that GOLD results of the
  paper depend on: the candidate lists that the row "ours on BEVPlace++'s shortlist" of Table V(a) verifies, and the
  queries BEVPlace++ recognizes, on which Table VII compares the poses. No code of BEVPlace++ or of any other method
  is included.

## Citation

If you use GOLD, please cite the paper:

```bibtex
@misc{ferrari2026gold,
  title         = {{GOLD}: Gravity-Free, Orientation-Invariant {LiDAR} Place Recognition with {Utonia}-Distilled Features},
  author        = {Ferrari, Simone and Giacomini, Emanuele and Di Giammarino, Luca and Grisetti, Giorgio},
  year          = {2026},
  eprint        = {2612.43654},
  archivePrefix = {arXiv},
  primaryClass  = {cs.RO},
  url           = {https://arxiv.org/abs/2612.43654}
}
```
