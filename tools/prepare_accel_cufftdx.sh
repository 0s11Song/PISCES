#!/usr/bin/env bash
# Prepare the pinned, previously validated CUDA 11 MathDx headers offline.
# Usage: prepare_accel_cufftdx.sh mathdx-25.06.0.conda cutlass-3.9.0.conda [DEST]
set -euo pipefail
if (( $# < 2 || $# > 3 )); then
    echo "Usage: $0 mathdx-25.06.0.conda cutlass-3.9.0.conda [DEST]" >&2
    exit 2
fi
root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
dest=${3:-"$root/.deps/mathdx-25.06"}
mathdx=$(realpath "$1")
cutlass=$(realpath "$2")
printf '%s  %s\n' \
    b6281c4e03db8c9c0990145945f599cf900129356c8722cc3ff06896de08c36e "$mathdx" \
    5191e1f20911727fb794ed7a7aba673431e8207f033522a5cf67fb2b67fcfd42 "$cutlass" | sha256sum -c -
if [[ -e "$dest" ]]; then
    echo "Destination exists: $dest; not overwriting it" >&2
    exit 2
fi
mkdir -p "$(dirname -- "$dest")"
tmp=$(mktemp -d "$(dirname -- "$dest")/.mathdx.XXXXXXXX")
trap 'rm -rf -- "$tmp"' EXIT
for pkg in "$mathdx" "$cutlass"; do
    name=$(basename -- "$pkg" .conda)
    mkdir -p "$tmp/licenses/$name"
    unzip -p "$pkg" 'pkg-*.tar.zst' | tar --zstd -xf - -C "$tmp" include
    unzip -p "$pkg" 'pkg-*.tar.zst' | tar --zstd -xf - -C "$tmp/licenses/$name" info/licenses
done
test -f "$tmp/include/cufftdx.hpp"
test -f "$tmp/include/cutlass/cutlass.h"
grep -q '^#define CUFFTDX_VERSION 10500$' "$tmp/include/cufftdx/cufftdx_version.hpp"
mv -- "$tmp" "$dest"
echo "Prepared cuFFTDx 1.5.0 at $dest"
