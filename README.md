# PISCES — Pulsar Integrated Search & Candidate Extraction System

PISCES is a CUDA-accelerated pulsar survey search pipeline for SIGPROC
filterbank and search-mode PSRFITS observations. It combines RFI mitigation,
DM planning and dedispersion, periodic and single-pulse search, candidate
sifting, folding, and machine-learning classification.

## Search engines

- FFT acceleration and jerk search, with harmonic summing and CUDA/cuFFT
  optimizations (optional cuFFTDx).
- Phase-coherent harmonic search with the modified C/CUDA CoherentSearch
  backend and constant-acceleration time-domain resampling.
- Warp-FFA, with GPU quadratic time-domain resampling, fast folding and
  DM-batched search.
- Hybrid CoherentSearch/FFA and a survey-specific CRAFTS entry point.
- Native GPU folding, PRESTO DAT folding and Multi classification;
  optionally DSPSR, CLFD and PDMP archive folding.

The actual modified CoherentSearch and Warp-FFA sources are included in
`vendor/`. The build does not fetch their unmodified upstream versions.
The CoherentSearch production CUDA patches are already applied in this
snapshot; the builder also supports externally supplied compatible source.

## Requirements

Build on Linux with NVIDIA Docker support (Docker, NVIDIA Container Toolkit,
Bash, rsync and git). The default container uses CUDA 11.3.1 and Python 3.10.

PISCES includes a small, source-built PRESTO CPU core under
`vendor/presto_core/`: candidate statistics and refinement, FFT and
barycentric routines, DAT folding, and the Python sifting interfaces. This
preserves the numerical behavior of the algorithms used by PISCES without
requiring a separate PrestoZL or PRESTO checkout. The core is not a complete
standalone PRESTO distribution.

Barycentric correction uses ERFA in-process, including the raw-data
CoherentSearch entry point. Neither the core nor the search pipeline
requires the legacy TEMPO program or its ephemeris installation.
PISCES folds candidates using explicit search-derived spin parameters;
existing polycos remain supported. The legacy `prepfold -par/-timing`
polyco-generation mode is retained and requires an optional, separately
installed TEMPO only when invoked. Alternatively, generate timing polycos
with a separate PRESTO/TEMPO2 installation. The optional PSRCHIVE archive layer
uses a small static site table with its historical `TEMPO` configuration
interface, not the TEMPO executable.

The following dependencies are supplied separately:

| Component | Build variable | Default source location |
|---|---|---|
| Multi source and trained weights | `PISCES_MULTI_SOURCE` | `dependencies/Multi` |
| PSRCHIVE source with epsic (optional archive layer) | `PISCES_PSRCHIVE_SOURCE` | `dependencies/psrchive` |
| DSPSR source with gtest (optional archive layer) | `PISCES_DSPSR_SOURCE` | `dependencies/dspsr` |

Multi is an independent inference dependency and needs both
`trained_model/denoise_model.pth` and
`trained_model/weight_0.9954_0.9830.pth`. Multi is not redistributed in this source snapshot. See `THIRD_PARTY_NOTICES.txt` for source provenance.

### Build the container

Set the path to the independent Multi source checkout:

```bash
export PISCES_MULTI_SOURCE=/path/to/Multi

# Optional: verify the dependency staging and production patches without Docker.
PISCES_STAGE_ONLY=1 bash containers/pisces/build.sh

# Build a separate image tag.
BUILD_JOBS=4 PISCES_IMAGE=pisces:cuda11.3.1 bash containers/pisces/build.sh
```

The default native CUDA architectures are SM60/61/70/75/80/86, with compute_86
PTX. The build downloads the pinned Python packages; optionally provide the
matching offline wheels via `PISCES_WHEELS_DIR`. AstroFlow runtime wheels
can be supplied under `containers/pisces/astroflow-wheels/`.
The native CPU core also supports optional local FFTW wisdom generation:
run `makewisdom` in its `lib/` directory with `PRESTO` pointing to the
core. Machine-specific wisdom files are not included in the source release.
For cuFFTDx on CUDA 11, prepare MathDx 25.06.0 and CUTLASS 3.9.0 with
`tools/prepare_accel_cufftdx.sh`, or set `PISCES_CUFFTDX_ROOT` to the
compatible headers. `PISCES_ACCEL_DX=1` requires these headers;
`PISCES_ACCEL_DX=0` builds the cuFFT backend. The default `auto` uses cuFFT
when the optional headers are absent.

To add DSPSR/PSRCHIVE/CLFD/PDMP with their pinned source revisions:

```bash
export PISCES_PSRCHIVE_SOURCE=/path/to/psrchive
export PISCES_DSPSR_SOURCE=/path/to/dspsr
PISCES_BASE_IMAGE=pisces:cuda11.3.1 PISCES_IMAGE=pisces:archive \
    bash containers/pisces/build-archive.sh
```

### Run the pipeline

In the container all dependencies and search executables are configured.
Use a new writable output directory for every run:

```bash
docker run --rm --gpus device=0 \
    --user "$(id -u):$(id -g)" -e HOME=/tmp \
    -v /path/to/input:/input:ro -v /path/to/output:/output \
    pisces:cuda11.3.1 \
    python3 /opt/pisces/pipeline/pisces_pipeline.py /input/observation.fil \
    --outdir /output/fft_run --dm-min 0 --dm-max 200 --ddm 1 \
    --zmax 200 --numharm 16 --pool-size 4 --dm-batch 4
```

For a CoherentSearch run including nonzero acceleration trials (in m/s²):

```bash
docker run --rm --gpus device=0 \
    --user "$(id -u):$(id -g)" -e HOME=/tmp \
    -v /path/to/input:/input:ro -v /path/to/output:/output \
    pisces:cuda11.3.1 \
    python3 /opt/pisces/pipeline/pisces_pipeline_coherent.py /input/observation.fil \
    --outdir /output/coherent_run --dm-min 0 --dm-max 200 --ddm 1 \
    --pmin 0.01 --pmax 5 --a-min -100 --a-max 100 --blocksize 8192
```

The default CoherentSearch acceleration interval is zero; nonzero bounds
enable time-domain resampling. Omit `--da` to use DM-dependent adaptive
acceleration steps, or supply an explicit fixed step.

Additional entry points (each supports `--help`):

- `pipeline/pisces_pipeline_ffa.py`: Warp-FFA; tune acceleration and period
  bounds in a custom `--ffa-config` YAML (see `pipeline/ffa_config.yaml`).
- `pipeline/pisces_pipeline_hybrid.py`: CoherentSearch + Warp-FFA with
  `--split-period` and shared acceleration bounds.
- `pipeline/pisces_pipeline_CRAFTS.py`: CRAFTS search policy.
- `pipeline/pisces_pipeline.py --s`: additional single-pulse search
  (`--sp-only` for a single-pulse-only run).

Use the archive-layer image with `--fold-dspsr` for optional archive folding.

### Verify a build

Use the bundled executable smoke-validation script on an available GPU.
It generates synthetic data locally rather than requiring observation data
or historical test reports.

```bash
PISCES_IMAGE=pisces:cuda11.3.1 PISCES_GPU=0 \
    bash containers/pisces/validate.sh /path/to/new_validation
```

It exercises GPU runtime, nonzero acceleration resampling in CoherentSearch
and Warp-FFA, FFT, Multi, single-pulse search, FFA, CoherentSearch, hybrid and
raw folding. Review the generated report for failures before a survey run.
The original research tests, benchmark reports, observation data and host
compiled binaries are deliberately excluded from this repository.

## Credits and source terms

PISCES uses a bundled PRESTO-derived CPU core, ERFA, the C implementation of CoherentSearch
and GAFFA/Warp-FFA, as well as Multi and AstroFlow models. The vendored
components retain their original notices and license terms. See
`THIRD_PARTY_NOTICES.txt`.
