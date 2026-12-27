# The software environment in which the results of the GOLD paper were produced.
#
#   build:  docker/build.sh                  (docker build -t gold:latest -f docker/Dockerfile <repository>)
#   run:    docker/run.sh [command ...]      (see docs/INSTALL.md)
#
# The image holds the environment only. The GOLD code is not copied into it: docker/run.sh mounts the repository at
# /workspace/gold, which is on PYTHONPATH together with the two third-party repositories GOLD builds on.

# CUDA 12.8 toolkit on Ubuntu 22.04, pinned to the exact image the paper's environment was built from.
FROM nvidia/cuda:12.8.0-devel-ubuntu22.04@sha256:54f18e2a8e1b3d03f77b9a6dc905533da46ac93a5513f10e8ba8e560db9fa5ab

ARG DEBIAN_FRONTEND=noninteractive

# Build tools (git and a C++ compiler for FlashAttention and the third-party code), and the OpenGL/EGL/X11 libraries
# that Open3D links against.
RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        build-essential ca-certificates git wget \
        libegl1-mesa-dev libgbm1 libgl1-mesa-dev libgl1-mesa-dri libglib2.0-0 \
        libosmesa6 libosmesa6-dev libsm6 libxext6 libxrender-dev \
    && rm -rf /var/lib/apt/lists/*

# Python 3.10.20 in a conda environment named gold. The Miniconda installer is pinned and its checksum verified.
# Creating the environment from Anaconda's default channels requires accepting Anaconda's terms of service, which
# the two "conda tos accept" commands do (see docs/INSTALL.md).
ARG MINICONDA_INSTALLER=Miniconda3-py313_26.3.2-2-Linux-x86_64.sh
ARG MINICONDA_SHA256=2284bafb7863a23411b19874d216e237964d4b32dd9beb6807fa8b2d84570961
RUN wget -q https://repo.anaconda.com/miniconda/${MINICONDA_INSTALLER} -O /tmp/miniconda.sh \
    && echo "${MINICONDA_SHA256}  /tmp/miniconda.sh" | sha256sum --check --quiet \
    && bash /tmp/miniconda.sh -b -p /opt/conda \
    && rm /tmp/miniconda.sh \
    && /opt/conda/bin/conda tos accept --override-channels --channel https://repo.anaconda.com/pkgs/main \
    && /opt/conda/bin/conda tos accept --override-channels --channel https://repo.anaconda.com/pkgs/r \
    && /opt/conda/bin/conda create -y -n gold python=3.10.20 pip \
    && /opt/conda/bin/conda clean -afy

ENV PATH=/opt/conda/envs/gold/bin:/opt/conda/bin:${PATH} \
    CONDA_DEFAULT_ENV=gold \
    CUDA_HOME=/usr/local/cuda \
    PYTHONUNBUFFERED=1

# Every Python package is installed at the version of the paper's environment: docker/constraints.txt pins the whole
# dependency tree, docker/requirements.txt lists what GOLD needs directly.
COPY docker/constraints.txt /opt/gold/constraints.txt
RUN pip install --no-cache-dir -c /opt/gold/constraints.txt pip setuptools wheel

# PyTorch 2.7.0 built with CUDA 12.8, and what the FlashAttention build below needs.
RUN pip install --no-cache-dir -c /opt/gold/constraints.txt --extra-index-url https://download.pytorch.org/whl/cu128 \
        torch torchvision einops ninja packaging psutil

# FlashAttention 2.8.3, which runs the attention layers of both the student (LitePT) and the teacher (Utonia). It is
# compiled from source, as in the paper's environment, so that its kernels come from this CUDA compiler and match this
# PyTorch build; it compiles kernels for compute capabilities 8.0, 9.0, 10.0 and 12.0 (e.g. A100, H100, B200,
# RTX 50xx). FLASH_ATTENTION_FORCE_BUILD stops its setup script from downloading a precompiled wheel instead.
# Each kernel file is compiled for the four architectures at once, which takes up to about 20 GB of memory, and
# MAX_JOBS files are compiled at the same time: the default of one keeps the build at about 20 GB and takes about two
# hours. With more memory, build with --build-arg MAX_JOBS=<n> (about n x 20 GB); MAX_JOBS only sets how many files
# are compiled at the same time.
ARG MAX_JOBS=1
ARG FLASH_ATTENTION_COMMIT=060c9188beec3a8b62b33a3bfa6d5d2d44975fab
RUN git clone -q --depth 1 --branch v2.8.3 https://github.com/Dao-AILab/flash-attention.git /tmp/flash-attention \
    && cd /tmp/flash-attention \
    && test "$(git rev-parse HEAD)" = "${FLASH_ATTENTION_COMMIT}" \
    && FLASH_ATTENTION_FORCE_BUILD=TRUE MAX_JOBS=${MAX_JOBS} \
        pip install --no-cache-dir --no-build-isolation --no-deps --verbose . \
    && cd / \
    && rm -rf /tmp/flash-attention

# The remaining Python packages.
COPY docker/requirements.txt /opt/gold/requirements.txt
RUN pip install --no-cache-dir -r /opt/gold/requirements.txt -c /opt/gold/constraints.txt

# LitePT (the student's backbone) and Utonia (the teacher), unmodified, at the commits of the paper. LitePT's optional
# PointROPE CUDA extension is deliberately not built: the paper's results come from LitePT's PyTorch implementation of
# the rotary embedding, which LitePT uses when the extension is absent (it prints a notice about it at import).
COPY scripts/setup_third_party.sh /workspace/gold/scripts/setup_third_party.sh
RUN bash /workspace/gold/scripts/setup_third_party.sh /opt/third_party \
    && rm -rf /workspace/gold/scripts

# Liberation Serif has the metrics of Times New Roman, the text font of the paper: where Times New Roman is not
# installed, the figure scripts set the labels of Figs. 1 and 5 in it.
RUN apt-get update \
    && apt-get install -y --no-install-recommends fonts-liberation \
    && rm -rf /var/lib/apt/lists/*

# Locations inside the container. docker/run.sh mounts the repository at /workspace/gold, the data root at /data, the
# work root at /work and the teacher's weights, and runs as the calling user with HOME=/tmp/home.
ENV PYTHONPATH=/workspace/gold:/opt/third_party/LitePT:/opt/third_party/Utonia \
    GOLD_DATA=/data \
    GOLD_WORK=/work \
    GOLD_WEIGHTS=/workspace/gold/weights \
    GOLD_UTONIA_CKPT=/workspace/gold/weights/utonia.pth
RUN mkdir -m 1777 /tmp/home /data /work
WORKDIR /workspace/gold
CMD ["bash"]
