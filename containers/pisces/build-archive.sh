#!/usr/bin/env bash
set -euo pipefail

scripts=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
source_dir=${PISCES_SOURCE:-$(cd -- "$scripts/../.." && pwd)}
psrchive_source=${PISCES_PSRCHIVE_SOURCE:-"$source_dir/dependencies/psrchive"}
dspsr_source=${PISCES_DSPSR_SOURCE:-"$source_dir/dependencies/dspsr"}
base=${PISCES_BASE_IMAGE:-pisces:latest}
image=${PISCES_IMAGE:-pisces:latest}
context=$(mktemp -d /tmp/pisces-archive.XXXXXXXX)
trap 'rm -rf -- "$context"' EXIT

git -C "$psrchive_source" archive 1f0451eb0fadcb88d5fe57cb87007a0d06ce06ff > "$context/psrchive.tar"
git -C "$psrchive_source/Util/epsic" archive a29a17363046a06018de322d81f9f83a7bdbe3e7 > "$context/epsic.tar"
git -C "$dspsr_source/resources/gtest" archive b4aaf97d8f7eaffab79aa15e10a91b331b941fe2 > "$context/gtest.tar"
# Prefer the exact previously prepared source archive when supplied.
if [[ -n "${PISCES_DSPSR_ARCHIVE:-}" ]]; then
    cp "$PISCES_DSPSR_ARCHIVE" "$context/dspsr.tar.gz"
else
    mkdir "$context/dspsr"
    git -C "$dspsr_source" archive b04e558ce43a68c38415264939d70a28d2ff6dfa | tar -xf - -C "$context/dspsr"
    printf '%s\n' b04e558ce43a68c38415264939d70a28d2ff6dfa > "$context/dspsr/SOURCE_REVISION"
    tar -czf "$context/dspsr.tar.gz" -C "$context/dspsr" .
    rm -rf "$context/dspsr"
fi
cp "$scripts/psrchive-topocentric.patch" "$context/"
cp -a "$scripts/astroflow-wheels" "$context/"
mkdir "$context/pipeline"
cp -a "$source_dir/pipeline/models" "$context/pipeline/"
cp "$source_dir"/pipeline/*.py "$source_dir"/pipeline/*.yaml "$source_dir"/pipeline/CRAFTS.zaplist "$context/pipeline/"

if [[ "${PISCES_STAGE_ONLY:-0}" == 1 ]]; then
    printf 'Archive context staging passed (Docker build not run).\n'
    exit 0
fi
docker build --progress=plain --build-arg BASE_IMAGE="$base" \
    --build-arg BUILD_JOBS="${BUILD_JOBS:-8}" \
    -f "$scripts/Dockerfile.archive" -t "$image" "$@" "$context"
