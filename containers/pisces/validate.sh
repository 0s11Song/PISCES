#!/usr/bin/env bash
set -euo pipefail

image=${PISCES_IMAGE:-pisces:cuda11.3.1}
gpu=${PISCES_GPU:-0}
evidence=${1:-"$PWD/pisces-validation-$(date +%Y%m%d-%H%M%S)"}
mkdir -p "$evidence"
evidence=$(cd "$evidence" && pwd)

docker run --rm --network none --gpus "device=$gpu" \
    --user "$(id -u):$(id -g)" \
    -e HOME=/tmp -e XDG_CACHE_HOME=/tmp/pisces-cache \
    -e MPLCONFIGDIR=/tmp/pisces-matplotlib -e OPENBLAS_NUM_THREADS=1 \
    -e OMP_NUM_THREADS=2 -e PYTHONUNBUFFERED=1 \
    --mount "type=bind,source=$evidence,target=/evidence" \
    --entrypoint python3 "$image" \
    /opt/pisces-container/validate.py --outdir /evidence/results
