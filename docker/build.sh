#!/usr/bin/env bash
# Builds the GOLD Docker image from docker/Dockerfile (about two hours, almost all of it compiling FlashAttention).
#
#   usage: docker/build.sh [docker build options ...]
#
# Environment:
#   GOLD_IMAGE   tag of the image                                 default gold:latest
#   MAX_JOBS     FlashAttention files compiled in parallel,       default 1
#                about 20 GB of memory each (see docker/Dockerfile)
#
# Extra options go to "docker build", e.g. docker/build.sh --network=host
set -euo pipefail

REPOSITORY=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)

exec docker build \
    --tag "${GOLD_IMAGE:-gold:latest}" \
    --file "$REPOSITORY/docker/Dockerfile" \
    --build-arg MAX_JOBS="${MAX_JOBS:-1}" \
    "$@" \
    "$REPOSITORY"
