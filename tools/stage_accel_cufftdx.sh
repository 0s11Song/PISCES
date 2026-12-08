#!/usr/bin/env bash
# Stage optional CUDA 11 MathDx headers for an offline container build.
set -euo pipefail
root=$1
dest=$2
mode=${PISCES_ACCEL_DX:-auto}
mkdir -p "$dest"
if [[ "$mode" == 0 ]]; then
    exit 0
fi
src=${PISCES_CUFFTDX_ROOT:-"$root/.deps/mathdx-25.06"}
if [[ ! -f "$src/include/cufftdx.hpp" ]]; then
    if [[ "$mode" == 1 || -n "${PISCES_CUFFTDX_ROOT:-}" ]]; then
        echo "Missing cuFFTDx headers: $src" >&2
        exit 1
    fi
    echo "No local CUDA 11 MathDx headers; build will retain cuFFT." >&2
    exit 0
fi
grep -q '^#define CUFFTDX_VERSION 10500$' "$src/include/cufftdx/cufftdx_version.hpp" || {
    echo "CUDA 11 container requires cuFFTDx 1.5.0" >&2
    exit 1
}
mkdir -p "$dest/include"
rsync -a "$src/include/cufftdx.hpp" "$src/include/cufftdx" "$src/include/commondx" "$dest/include/"
cutlass="$src/include"
if [[ ! -f "$cutlass/cutlass/cutlass.h" ]]; then
    cutlass="$src/external/cutlass/include"
fi
rsync -a "$cutlass/cutlass" "$cutlass/cute" "$dest/include/"
test -f "$dest/include/cutlass/cutlass.h"
if [[ -d "$src/licenses" ]]; then
    rsync -a "$src/licenses/" "$dest/licenses/"
fi
for license in "$src"/LICENSE* "$src"/EULA*; do
    [[ ! -f "$license" ]] || cp "$license" "$dest/"
done
