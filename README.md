# PISCES — Pulsar Integrated Search & Candidate Extraction System

PISCES is a CUDA-accelerated pulsar survey search pipeline for SIGPROC
filterbank and search-mode PSRFITS observations. It combines RFI mitigation,
DM planning and dedispersion, periodic pulsar search, candidate sifting,
folding, and machine-learning classification.

## Search engines

- FFT acceleration and jerk search, with harmonic summing and CUDA/cuFFT
  optimizations (optional cuFFTDx).
- Phase-coherent harmonic search with the modified C/CUDA CoherentSearch
  backend and constant-acceleration time-domain resampling.
- Warp-FFA, with GPU quadratic time-domain resampling, fast folding and
  DM-batched search.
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
matching offline wheels via `PISCES_WHEELS_DIR`.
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

For Warp-FFA, use `pipeline/pisces_pipeline_ffa.py`. Configure the period
and acceleration ranges with `--ffa-config` (see `pipeline/ffa_config.yaml`).

Use the archive-layer image with `--fold-dspsr` for optional archive folding.

For unsigned 8-bit search-mode PSRFITS, the native input path transfers
the original samples and applies calibration and polarization combination
on the GPU, including native-memory-cache replay. It uses AA + BB for
AABB/AABBCRCI and I for IQUV. The CPU reference path can be selected with
`PISCES_RFI_NATIVE_INPUT=0`.

Final native-fold PFD files store a portable plot basename. In the directory
containing a moved PFD, use PRESTO's `show_pfd candidate.pfd -noxwin` or
PISCES's `prepfoldzz --render-pfd candidate.pfd` to regenerate diagnostics.

### Verify a build

Use the bundled executable smoke-validation script on an available GPU.
It generates synthetic data locally rather than requiring observation data
or historical test reports.

```bash
PISCES_IMAGE=pisces:cuda11.3.1 PISCES_GPU=0 \
    bash containers/pisces/validate.sh /path/to/new_validation
```

It checks the GPU runtime, periodic-search backends, acceleration
resampling, Multi classification, and folding. Review the generated report
for failures before a survey run.
The original research tests, benchmark reports, observation data and host
compiled binaries are deliberately excluded from this repository.

## Acknowledgements and references

PISCES builds on the following pulsar search and candidate classification
software. We gratefully acknowledge their developers and contributors.

- **Multi** ([source code](https://github.com/ifuqy/Multi)) — candidate
  classification. Fu et al. (2025), *Improving pulsar search efficiency in
  next-generation pulsar surveys with artificial intelligence*, MNRAS, 544,
  4422–4433. [doi:10.1093/mnras/staf1952](https://doi.org/10.1093/mnras/staf1952).
- **PRESTO** ([source code](https://github.com/scottransom/presto)) —
  foundational pulsar search and folding routines. Ransom (2011),
  [ASCL:1107.017](https://www.ascl.net/1107.017); Fourier-domain acceleration
  search: [Ransom, Eikenberry & Middleditch (2002)](https://arxiv.org/abs/astro-ph/0204349);
  jerk search: [Andersen & Ransom (2018)](https://ui.adsabs.harvard.edu/abs/2018ApJ...863L..13A/abstract).
- **GAFFA** ([source code](https://github.com/lintian233/gaffa)) —
  GPU fast-folding backend on which Warp-FFA is based.
- **CoherentSearch.jl** ([source code](https://github.com/scottransom/CoherentSearch.jl)) —
  original phase-coherent harmonic-summing search. Ransom (2026),
  [*A Coherent Harmonic Summing Pulsar Search Code*](https://arxiv.org/abs/2610.11749).
- **CoherentSearch_C** ([source code](https://github.com/zdj649150499/CoherentSearch_C)) —
  C implementation of CoherentSearch, used as the basis for the modified
  CoherentSearch backend in PISCES.

The bundled components retain their original notices and license terms.
See [THIRD_PARTY_NOTICES.txt](THIRD_PARTY_NOTICES.txt) for source provenance
and redistribution information.
