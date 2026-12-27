# Installation

GOLD runs in a Docker image that reproduces the software environment in which the results of the paper were
produced: same CUDA toolkit, same Python, the same version of every Python package, and the same third-party model
code. This is the tested route. A route without Docker is described at the end; it is not tested.

The image contains the environment only. `docker/run.sh` mounts the repository, the data and the outputs into the
container at run time, so editing the code or adding data never requires a rebuild.

## Requirements

- **Linux x86-64 with an NVIDIA GPU** of compute capability 8.0 or newer (Ampere or later: the attention layers of
  the student and of the teacher run on FlashAttention 2, which needs it) and an NVIDIA driver that supports
  CUDA 12.8 (driver 570 or newer; the paper's results were produced with driver 580).
- **GPU memory.** GOLD keeps its map on the GPU: on KITTI 00 (4,541 scans) its peak GPU memory is 8,576 MiB (Table VI
  of the paper) and the map of a HeLiPR sequence takes about 10 GiB; `nvidia-smi` showed 28.5 GB for the process of
  the inter-session runs of Table II and 31 GB for the HeLiPR run of Table VII, which registers 50 candidates per
  query (PyTorch's cache included). All results of the paper were produced on a 32 GB GPU (NVIDIA GeForce RTX 5090);
  GPUs with less memory are untested.
- **Docker** 19.03 or newer with the [NVIDIA Container Toolkit][toolkit]:
  `docker run --rm --gpus all ubuntu nvidia-smi` must list your GPU.
- **Disk.** The image takes 20.3 GB; building it needs about 25 GB of free space. The datasets and the outputs live
  outside the image (see [DATASETS.md](DATASETS.md) and [REPRODUCE.md](REPRODUCE.md); training needs a large
  teacher-feature cache, see [TRAINING.md](TRAINING.md)).
- **Memory and time to build.** About two hours and 20 GB of RAM, almost all of it compiling FlashAttention
  (see [Known pitfalls](#known-pitfalls)).
- **Network access while building**: Docker Hub, the Ubuntu package archive (archive.ubuntu.com,
  security.ubuntu.com) and NVIDIA's CUDA package repository (developer.download.nvidia.com), repo.anaconda.com,
  pypi.org, download.pytorch.org (and pypi.nvidia.com, where it links the cuDNN wheels), data.pyg.org and github.com.

## Build

```bash
docker/build.sh
```

This builds the image `gold:latest` from [`docker/Dockerfile`](../docker/Dockerfile). Settings, as environment
variables:

| Variable     | Default       | Meaning                                                              |
|--------------|---------------|----------------------------------------------------------------------|
| `GOLD_IMAGE` | `gold:latest` | tag of the image                                                     |
| `MAX_JOBS`   | `1`           | FlashAttention files compiled in parallel (about 20 GB of RAM each)  |

Further arguments go to `docker build`, for example `docker/build.sh --network=host`. On the tested workstation
(below) the build took 1 h 52 min, 1 h 46 min of it compiling FlashAttention, with the base image already
downloaded.

## The teacher's weights (Utonia)

The teacher is [Utonia](https://github.com/Pointcept/Utonia). Its weights are not ours to redistribute: download
them from the authors' [Hugging Face page](https://huggingface.co/Pointcept/Utonia). They are released under the
[CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/) license (non-commercial use only). The paper uses
`utonia.pth` from revision `9457f025e36c7001ee962a542f0d27a5b600e1e7` of that page:

```bash
wget -O weights/utonia.pth \
    https://huggingface.co/Pointcept/Utonia/resolve/9457f025e36c7001ee962a542f0d27a5b600e1e7/utonia.pth
echo "a0a2e5e234ce943082ae9ba26bcff74e285f16ed8d04fed5c36ffe8dc30ea353  weights/utonia.pth" | sha256sum --check
```

The file has 549,168,522 bytes. `weights/utonia.pth` is the default location (ignored by git); to keep it elsewhere,
set `GOLD_UTONIA_CKPT=/path/to/utonia.pth`.

GOLD's inference does not use the teacher, and the released weights (in `weights/`) are enough to reproduce the
evaluation. The teacher's weights are needed to train the student, for the ablation row that evaluates the teacher
itself (Table V(a)) and for Figs. 1 and 5.

## Run

```bash
docker/run.sh                                  # interactive shell in the container
docker/run.sh python tools/<tool>.py --help    # one command
```

`docker/run.sh` starts a container of `gold:latest` with all GPUs and 8 GB of shared memory (for the data-loader
workers). The container runs as the calling user, so every file it writes belongs to you. It mounts:

- the repository at `/workspace/gold`, which is on `PYTHONPATH`;
- `GOLD_DATA`, the prepared datasets ([DATASETS.md](DATASETS.md)), default `<repository>/data`, at `/data`;
- `GOLD_WORK`, caches, predictions, metrics, tables and figures, default `<repository>/work`, at `/work`;
- `GOLD_WEIGHTS`, the weights GOLD runs with, default `<repository>/weights`, at `/workspace/gold/weights`
  (a folder outside the repository at `/weights`);
- `GOLD_UTONIA_CKPT`, the teacher's weights, default `<repository>/weights/utonia.pth`, read-only at
  `/teacher/utonia.pth`.

The host locations are taken from these environment variables; inside the container the same variables point to
the container paths, and the tools read their defaults from them. More settings:

| Variable           | Default       | Meaning                                                                       |
|--------------------|---------------|-------------------------------------------------------------------------------|
| `GOLD_IMAGE`       | `gold:latest` | image to run                                                                  |
| `GOLD_GPUS`        | `all`         | value of `docker run --gpus`, e.g. `device=1`; empty: a container without GPU |
| `OMP_NUM_THREADS`  | `1`           | CPU threads of numpy and of PyTorch's CPU operators (the paper's runs used 1) |
| `GOLD_DOCKER_ARGS` | (none)        | more `docker run` options, separated by spaces                                |

For example, to cap the memory of the container and pin it to some CPUs:

```bash
GOLD_DOCKER_ARGS="--memory=36g --cpuset-cpus=0-15" docker/run.sh python tools/<tool>.py ...
```

## What is in the image

| Component          | Version                                                                                |
|--------------------|----------------------------------------------------------------------------------------|
| Base image         | `nvidia/cuda:12.8.0-devel-ubuntu22.04`, pinned by digest: Ubuntu 22.04, CUDA 12.8, gcc 11.4 |
| Python             | 3.10.20, conda environment `gold` (Miniconda 26.3.2)                                   |
| PyTorch            | 2.7.0+cu128 (cuDNN 9.7), torchvision 0.22.0                                            |
| FlashAttention     | 2.8.3, compiled from source in the image                                               |
| Sparse convolution | spconv-cu118 2.3.6, torch-scatter 2.1.2                                                |
| Others             | numpy 1.26.4, scipy 1.15.3, Open3D 0.19.0, timm 1.0.27, matplotlib 3.10.9, rosbags 0.11.11 |
| LitePT             | [prs-eth/LitePT][litept] at `436d04801c8151faebe66a1b2d368a9711e7e6aa`, MIT license     |
| Utonia             | [Pointcept/Utonia][utonia] at `f832deb77b9ea942e13dc9ef5a9e7e982b1d09ed`, Apache-2.0 license |

LitePT provides the student's backbone (LitePT-S), Utonia the teacher (its code; the weights are downloaded apart,
see above).

[`docker/requirements.txt`](../docker/requirements.txt) lists the Python packages GOLD uses directly and
[`docker/constraints.txt`](../docker/constraints.txt) pins every Python package of the environment. LitePT and Utonia
are fetched unmodified by [`scripts/setup_third_party.sh`](../scripts/setup_third_party.sh) into `/opt/third_party`.
The Ubuntu libraries and the conda packages under Python (OpenSSL, SQLite, ...) are not pinned: the build takes their
newest updates, which GOLD's computations do not depend on.

LitePT's optional PointROPE CUDA extension is deliberately **not** built. Without it LitePT uses its PyTorch
implementation of the rotary position embedding, which is the code path the paper's results were produced with.
LitePT announces it at every start with the line
`[PointROPE] CUDA implementation unavailable (...). Using slower Pytorch fallback.`, which is expected.

The image also contains the Liberation fonts (Ubuntu package `fonts-liberation`): Liberation Serif has the metrics of
Times New Roman, the text font of the paper, and the figure scripts set the labels of Figs. 1 and 5 in it when Times
New Roman is not installed.

## Tested hardware and software

All results of the paper were produced in this environment on one workstation: Intel Core i9-14900KF, 62 GB of RAM,
NVIDIA GeForce RTX 5090 (32 GB, compute capability 12.0), NVIDIA driver 580, Linux 6.11 (Ubuntu). The containers ran
with `--gpus all --shm-size=8g --memory=36g` and `OMP_NUM_THREADS=1`; the timings of Table VI were measured with 8 CPU
threads (`OMP_NUM_THREADS`, `MKL_NUM_THREADS` and `OPENBLAS_NUM_THREADS` set to 8). The image of this repository was
built and tested on the same workstation (Ubuntu 24.04, Docker 28.5, NVIDIA Container Toolkit 1.18). Other GPUs and
drivers are untested.

## Known pitfalls

- **Building FlashAttention takes long and needs memory.** Each file it compiles needs up to about 20 GB of RAM,
  because it is compiled for the four GPU architectures at once (measured peak 18.8 GiB). The default `MAX_JOBS=1`
  compiles one file at a time and takes about two hours; with n times that memory, `MAX_JOBS=<n> docker/build.sh`
  is faster. If the build is killed (out of memory) or a compiler process crashes, lower `MAX_JOBS` and run
  `docker/build.sh` again: the steps that finished are cached, so it resumes at FlashAttention.
- **Memory caps during the build.** With Docker's BuildKit (the default builder), `docker build` has no memory
  limit option; control the memory with `MAX_JOBS`. The classic builder accepts limits:
  `DOCKER_BUILDKIT=0 docker/build.sh --memory 40g`.
- **GPU architecture.** FlashAttention is compiled for compute capabilities 8.0, 9.0, 10.0 and 12.0; GPUs of
  compute capability 8.6 and 8.9 (RTX 30xx and 40xx) run the 8.0 kernels. Older GPUs (e.g. compute capability 7.5)
  cannot run GOLD.
- **Shared memory.** With Docker's default of 64 MB the data-loader workers can die with bus errors; `docker/run.sh`
  sets 8 GB. A `--shm-size` in `GOLD_DOCKER_ARGS` replaces it, e.g. `GOLD_DOCKER_ARGS="--shm-size=24g"` for training
  ([TRAINING.md](TRAINING.md)).
- **No user name in the container.** The container runs with your numeric user id, which has no entry in the
  container's user database: the shell prompt shows `I have no name!`. This is harmless. `HOME` is `/tmp/home`.
- **Messages at start.** The NVIDIA base image prints its CUDA banner and license notice, LitePT prints the
  PointROPE line above, and spconv may print deprecation warnings: all expected.
- **Differences between runs on the GPU.** Two runs of the same command are not always bitwise identical: for
  example, spconv chooses between equivalent convolution kernels by timing them at their first call, and some GPU
  operations add floating-point numbers in an order that is not fixed. In our checks on KITTI 00 scans, the
  per-voxel features of the student differed between two runs by about 1.5 % (relative L2 norm) and the global
  descriptors kept a cosine similarity above 0.99999. The paper's environment shows the same kind of variation.
- **Terms of the base software.** The base image is distributed under the NVIDIA Deep Learning Container License.
  Building the image accepts Anaconda's terms of service for its default package channels, from which the conda
  environment is created; make sure they allow your use.

## Without Docker (not the tested route)

You need an NVIDIA driver for CUDA 12.8, the CUDA 12.8 toolkit (`nvcc`, for FlashAttention) with a C++ compiler it
supports (the image uses gcc 11), conda, git, and the system libraries Open3D loads (`libgl1`, `libgomp1`). Then,
from the repository root:

```bash
conda create -y -n gold python=3.10.20 pip
conda activate gold
pip install -c docker/constraints.txt pip setuptools wheel
pip install -r docker/requirements.txt -c docker/constraints.txt

# FlashAttention 2.8.3 from source (about two hours with MAX_JOBS=1, see above); needs CUDA_HOME set to CUDA 12.8
FLASH_ATTENTION_FORCE_BUILD=TRUE MAX_JOBS=1 pip install --no-build-isolation --no-deps \
    "git+https://github.com/Dao-AILab/flash-attention.git@v2.8.3"

# LitePT and Utonia at the paper's commits, into third_party/ (ignored by git); prints the PYTHONPATH to export
scripts/setup_third_party.sh
export PYTHONPATH=$PWD:$PWD/third_party/LitePT:$PWD/third_party/Utonia

# where the data, the outputs, the weights and the teacher's weights are (defaults shown)
export GOLD_DATA=$PWD/data GOLD_WORK=$PWD/work GOLD_WEIGHTS=$PWD/weights GOLD_UTONIA_CKPT=$PWD/weights/utonia.pth
export OMP_NUM_THREADS=1
```

Do not build LitePT's PointROPE extension (`third_party/LitePT/libs/pointrope/setup.py`), for the reason given
above.

[toolkit]: https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html
[litept]: https://github.com/prs-eth/LitePT
[utonia]: https://github.com/Pointcept/Utonia
