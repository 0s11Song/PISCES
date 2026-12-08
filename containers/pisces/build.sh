#!/usr/bin/env bash
set -euo pipefail

bundle_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
pisces_source=${PISCES_SOURCE:-$(cd -- "$bundle_dir/../.." && pwd)}
presto_source=${PISCES_PRESTO_SOURCE:-"$pisces_source/dependencies/PrestoZL"}
warp_source=${PISCES_WARP_SOURCE:-"$pisces_source/vendor/warp_gffa"}
coherent_source=${PISCES_COHERENT_SOURCE:-"$pisces_source/vendor/CoherentSearch_C"}
tempo_source=${PISCES_TEMPO_SOURCE:-"$pisces_source/dependencies/tempo"}
multi_source=${PISCES_MULTI_SOURCE:-$presto_source/docker_code/Multi}
image=${PISCES_IMAGE:-pisces:cuda11.3.1}
context_dir=$(mktemp -d /tmp/pisces-build.XXXXXXXX)
trap 'rm -rf -- "$context_dir"' EXIT

for source in "$presto_source" "$pisces_source" "$warp_source" "$coherent_source" "$tempo_source" "$multi_source"; do
    test -d "$source" || { printf 'Missing source directory: %s\n' "$source" >&2; exit 1; }
done

copy_source() {
    rsync -a --exclude=.git --exclude=.venv --exclude=__pycache__ --exclude='*.pyc' \
        --exclude='*.o' --exclude='*.d' --exclude='*.so*' --exclude='*.a' \
        --exclude='*.bak*' --exclude='*.backup*' --exclude='*.pre_fix' \
        --exclude=build --exclude=build_native --exclude='*.egg-info' "$@"
}

mkdir -p "$context_dir"/{presto/lib,presto/bin,presto/docker_code,pisces/lib,pisces/bin,warp,coherent,tempo,multi,container,wheels}
"$pisces_source/tools/stage_accel_cufftdx.sh" "$pisces_source" "$context_dir/mathdx"
cp -a "$bundle_dir/astroflow-wheels" "$context_dir/"
for package in \
    numpy-1.26.4-cp310-cp310-manylinux_2_17_x86_64.manylinux2014_x86_64.whl \
    cupy_cuda11x-13.6.0-cp310-cp310-manylinux2014_x86_64.whl \
    pyslalib-1.0.10.tar.gz; do
    if test -f "$presto_source/prestozl_wheels/$package"; then
        cp "$presto_source/prestozl_wheels/$package" "$context_dir/wheels/"
    fi
done
copy_source "$presto_source/src" "$presto_source/include" "$presto_source/python" "$context_dir/presto/"
cp "$presto_source/setup.py" "$presto_source/pyproject.toml" "$context_dir/presto/"
if [[ -f "$presto_source/LICENSE" ]]; then cp "$presto_source/LICENSE" "$context_dir/presto/"; fi
copy_source "$presto_source/lib/" "$context_dir/presto/lib/"
copy_source --include='*/' --include='*.py' --include='*.sh' --exclude='*' "$presto_source/bin/" "$context_dir/presto/bin/"
copy_source "$pisces_source/src" "$pisces_source/include" "$pisces_source/pipeline" "$pisces_source/tools" "$context_dir/pisces/"
cp "$pisces_source/Makefile" "$context_dir/pisces/"
cp "$pisces_source/bin/single_pulse_search.py" "$context_dir/pisces/bin/"
copy_source "$warp_source/src" "$warp_source/include" "$warp_source/python" "$context_dir/warp/"
cp "$warp_source/Makefile" "$context_dir/warp/"
if [[ -f "$warp_source/LICENSE" ]]; then cp "$warp_source/LICENSE" "$context_dir/warp/"; fi
copy_source "$coherent_source/src" "$coherent_source/include" "$coherent_source/third_party" "$context_dir/coherent/"
cp "$coherent_source/Makefile" "$context_dir/coherent/"
# Keep the upstream checkout untouched; build the validated CRAFTS kernels in the image.
pending_patches=()
for relative_patch in fourth/coherent_merge_chunks.patch third/coherent_score_preload.patch followup/coherent_grid_score.patch; do
    coherent_patch="$pisces_source/tools/coherent_pascal/$relative_patch"
    if patch -d "$context_dir/coherent" -p1 -R --forward --dry-run --batch < "$coherent_patch" >/dev/null; then
        break
    fi
    pending_patches=("$coherent_patch" "${pending_patches[@]}")
done
for coherent_patch in "${pending_patches[@]}"; do
    patch -d "$context_dir/coherent" -p1 --forward --batch < "$coherent_patch"
done
copy_source --exclude=/src/tempo --exclude=config.log --exclude=config.status --exclude=Makefile \
    "$tempo_source/src" "$tempo_source/config" "$tempo_source/clock" "$tempo_source/ephem" \
    "$tempo_source/tzpar" "$tempo_source/util" "$tempo_source/test" "$context_dir/tempo/"
cp "$tempo_source"/{configure,configure.ac,Makefile.am,Makefile.in,aclocal.m4,prepare,obsys.dat,tempo.hlp,tempo.cfg.in} "$context_dir/tempo/"
copy_source --exclude=test_dataloader --exclude=dataset --exclude=denoise_trained --exclude=denoise_vis \
    --exclude=checkpoints --exclude=finetune_checkpoints --exclude='*.jpg' "$multi_source/" "$context_dir/multi/"
# Patch only the staged Multi sources; the host checkout is left unchanged.
multi_patch="$pisces_source/tools/coherent_pascal/multi_fixed_batch.patch"
if ! patch -d "$context_dir/multi" -p1 -R --forward --dry-run --batch < "$multi_patch" >/dev/null; then
    patch -d "$context_dir/multi" -p1 --forward --batch < "$multi_patch"
fi
cp "$bundle_dir/Dockerfile" "$context_dir/Dockerfile"
cp "$bundle_dir"/*.py "$bundle_dir"/*.sh "$context_dir/container/"
(cd "$context_dir" && find presto pisces warp coherent tempo multi mathdx -type f -print0 | sort -z | xargs -0 sha256sum) > "$context_dir/container/source-sha256.txt"
printf 'Building %s from filtered local source context (%s)\n' "$image" "$(du -sh "$context_dir" | cut -f1)"
if [[ "${PISCES_STAGE_ONLY:-0}" == 1 ]]; then
    printf 'Source context staging passed (Docker build not run).\n'
    exit 0
fi
docker build --progress=plain --build-arg BUILD_JOBS="${BUILD_JOBS:-4}" --build-arg ACCEL_DX="${PISCES_ACCEL_DX:-auto}" \
    -t "$image" "$@" "$context_dir"
