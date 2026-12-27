#!/usr/bin/env bash
# Starts a container of the GOLD image with the repository, the data and the outputs mounted. The container runs as
# the calling user, so every file it writes belongs to you.
#
#   usage: docker/run.sh                           interactive shell
#          docker/run.sh <command> [argument ...]  one command, e.g. docker/run.sh python tools/<tool>.py --help
#
# Host locations (environment variables), their defaults and where they appear inside the container:
#   GOLD_DATA         prepared datasets, see docs/DATASETS.md        <repository>/data     -> /data
#   GOLD_WORK         caches, predictions, metrics, tables, figures  <repository>/work     -> /work
#   GOLD_WEIGHTS      the weights GOLD runs with                     <repository>/weights  -> /workspace/gold/weights
#                     (a folder outside the repository is mounted at /weights instead)
#   GOLD_UTONIA_CKPT  the teacher's weights utonia.pth (read-only),  <repository>/weights/utonia.pth
#                     not needed for inference                       -> /teacher/utonia.pth
# The repository itself is mounted at /workspace/gold, which is on PYTHONPATH.
#
# Other settings:
#   GOLD_IMAGE        image to run                                   default gold:latest
#   GOLD_GPUS         value of "docker run --gpus"; empty: no GPU    default all
#   OMP_NUM_THREADS   CPU threads of numpy and PyTorch CPU operators default 1 (as in the paper's runs)
#   GOLD_DOCKER_ARGS  more "docker run" options, separated by spaces, e.g. a memory cap and a CPU set:
#                     GOLD_DOCKER_ARGS="--memory=36g --cpuset-cpus=0-15" docker/run.sh ...
set -euo pipefail

REPOSITORY=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)
IMAGE=${GOLD_IMAGE:-gold:latest}
GPUS=${GOLD_GPUS-all}

if ! docker image inspect "$IMAGE" > /dev/null 2>&1; then
    echo "docker/run.sh: image $IMAGE not found; build it with docker/build.sh" >&2
    exit 1
fi

# Create the host folders before mounting them, so that they belong to the caller and not to root.
host_folder() {
    mkdir -p "$1"
    (cd "$1" && pwd -P)
}
DATA=$(host_folder "${GOLD_DATA:-$REPOSITORY/data}")
WORK=$(host_folder "${GOLD_WORK:-$REPOSITORY/work}")
WEIGHTS=$(host_folder "${GOLD_WEIGHTS:-$REPOSITORY/weights}")

options=(
    --rm --init -i
    --user "$(id -u):$(id -g)"
    --shm-size=8g
    -e HOME=/tmp/home
    -e OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
    -v "$REPOSITORY:/workspace/gold"
    -v "$DATA:/data" -e GOLD_DATA=/data
    -v "$WORK:/work" -e GOLD_WORK=/work
)
[ -t 0 ] && [ -t 1 ] && options+=(-t)
[ -n "$GPUS" ] && options+=(--gpus "$GPUS")

if [ "$WEIGHTS" = "$REPOSITORY/weights" ]; then
    options+=(-e GOLD_WEIGHTS=/workspace/gold/weights)
else
    options+=(-v "$WEIGHTS:/weights" -e GOLD_WEIGHTS=/weights)
fi

TEACHER=${GOLD_UTONIA_CKPT:-$REPOSITORY/weights/utonia.pth}
if [ -f "$TEACHER" ]; then
    options+=(-v "$(realpath "$TEACHER"):/teacher/utonia.pth:ro" -e GOLD_UTONIA_CKPT=/teacher/utonia.pth)
elif [ -n "${GOLD_UTONIA_CKPT:-}" ]; then
    echo "docker/run.sh: GOLD_UTONIA_CKPT=$GOLD_UTONIA_CKPT is not a file; the teacher will not be available" >&2
fi

# Start in the folder of the repository the command was called from.
HERE=$(pwd -P)
case "$HERE/" in
    "$REPOSITORY"/*) options+=(-w "/workspace/gold${HERE#"$REPOSITORY"}") ;;
    *) options+=(-w /workspace/gold) ;;
esac

read -r -a extra <<< "${GOLD_DOCKER_ARGS:-}"

exec docker run "${options[@]}" ${extra[@]+"${extra[@]}"} "$IMAGE" "$@"
