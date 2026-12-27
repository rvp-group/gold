#!/usr/bin/env bash
# Fetches the third-party model code GOLD builds on, unmodified, at the commits the paper's results were produced with:
#
#   LitePT  https://github.com/prs-eth/LitePT    MIT license          the student's backbone (LitePT-S)
#   Utonia  https://github.com/Pointcept/Utonia  Apache-2.0 license   the teacher (its weights are downloaded apart,
#                                                                     see docs/INSTALL.md)
#
# The Docker image runs this script when it is built (docker/Dockerfile). Without Docker, run it once and export the
# PYTHONPATH it prints. LitePT's optional PointROPE CUDA extension (libs/pointrope/setup.py) must NOT be built: the
# paper's results come from LitePT's PyTorch implementation of the rotary embedding, which LitePT uses when the
# extension is absent (it prints a notice about it at import).
#
# usage: scripts/setup_third_party.sh [destination]        default destination: <repository>/third_party
set -euo pipefail

LITEPT_URL=https://github.com/prs-eth/LitePT.git
LITEPT_COMMIT=436d04801c8151faebe66a1b2d368a9711e7e6aa
UTONIA_URL=https://github.com/Pointcept/Utonia.git
UTONIA_COMMIT=f832deb77b9ea942e13dc9ef5a9e7e982b1d09ed

if [ "${1:-}" = "-h" ] || [ "${1:-}" = "--help" ]; then
    sed -n '2,/^set /{/^set /d;s/^# \{0,1\}//p}' "${BASH_SOURCE[0]}"
    exit 0
fi

REPOSITORY=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
DESTINATION=${1:-$REPOSITORY/third_party}

fetch() {  # fetch <url> <commit> <directory>
    local url=$1 commit=$2 directory=$3
    if [ -e "$directory" ]; then
        if [ "$(git -C "$directory" rev-parse HEAD 2>/dev/null)" = "$commit" ]; then
            echo "$directory: already at $commit"
            return
        fi
        echo "error: $directory exists but is not a checkout of $commit; move it away and run again" >&2
        exit 1
    fi
    echo "fetching $url at $commit into $directory"
    git init -q "$directory"
    git -C "$directory" remote add origin "$url"
    # Fetch only the pinned commit; fall back to the whole history for servers that refuse a fetch by commit hash.
    git -C "$directory" fetch -q --depth 1 origin "$commit" || git -C "$directory" fetch -q origin
    git -C "$directory" -c advice.detachedHead=false checkout -q "$commit"
    if [ "$(git -C "$directory" rev-parse HEAD)" != "$commit" ]; then
        echo "error: $directory is not at $commit after the checkout" >&2
        exit 1
    fi
}

mkdir -p "$DESTINATION"
DESTINATION=$(cd "$DESTINATION" && pwd)
fetch "$LITEPT_URL" "$LITEPT_COMMIT" "$DESTINATION/LitePT"
fetch "$UTONIA_URL" "$UTONIA_COMMIT" "$DESTINATION/Utonia"

echo
echo "Done. Make GOLD, LitePT and Utonia importable with:"
echo "  export PYTHONPATH=$REPOSITORY:$DESTINATION/LitePT:$DESTINATION/Utonia\${PYTHONPATH:+:\$PYTHONPATH}"
