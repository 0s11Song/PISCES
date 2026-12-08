#!/usr/bin/env python3
"""Run GPU-accelerated CoherentSearch (C implementation) with time-domain resampling acceleration search."""

import math
import os
import re
import shutil
import sys
import time
from pathlib import Path

# Add pipeline directory to sys.path if not present
sys.path.insert(0, str(Path(__file__).resolve().parent))
from sifter import read_inf_metadata, candidate_from_coherent
from coherent_acceleration import adaptive_acceleration_step, adaptive_acceleration_trials, acceleration_cell
from pisces_pipeline import run_command


def resolve_coherent_period_range(period_min, period_max, lofreq=None, hifreq=None,
                                  *, observation_sec=None):
    """Resolve explicit bounds, or use one observed rotation as the longest period."""
    for value in (lofreq, hifreq):
        if value is not None and (not math.isfinite(value) or value <= 0):
            raise ValueError("CoherentSearch frequency bounds must be finite and positive (Hz)")
    if hifreq is not None:
        period_min = 1.0 / hifreq
    if lofreq is not None:
        period_max = 1.0 / lofreq
    if period_max is None:
        period_max = observation_sec
    if (not math.isfinite(period_min) or period_min <= 0 or
            (period_max is not None and
             (not math.isfinite(period_max) or period_max <= period_min))):
        raise ValueError("CoherentSearch requires 0 < lowest frequency < highest frequency")
    return period_min, period_max


def acceleration_trials(a_min, a_max, da):
    """Include both requested bounds; final interval may be shorter than da."""
    if not all(math.isfinite(v) for v in (a_min, a_max, da)) or da <= 0 or a_min > a_max:
        raise ValueError("Acceleration bounds must be finite and ordered; da must be positive")
    if a_min == a_max:
        return [float(a_min)]
    steps = (a_max - a_min) / da
    if not math.isfinite(steps):
        raise ValueError("Acceleration grid is not representable")
    count = math.floor(steps)
    values = [a_min + index * da for index in range(count + 1)]
    if math.isclose(values[-1], a_max, rel_tol=1e-12, abs_tol=1e-12 * da):
        values[-1] = a_max
    else:
        values.append(a_max)
    return values


def resolve_coherent_search_binary(explicit=None):
    candidates = [
        explicit,
        os.environ.get("COHERENT_SEARCH_BIN"),
        str(Path(__file__).resolve().parents[1] / "vendor/CoherentSearch_C/bin/coherent_search"),
        shutil.which("coherent_search"),
    ]
    for c in candidates:
        if c and Path(c).is_file() and os.access(c, os.X_OK):
            return str(Path(c).resolve())
    raise FileNotFoundError("CoherentSearch executable not found. Build vendor/CoherentSearch_C or set COHERENT_SEARCH_BIN.")


def parse_cohout_file(cohout_path, dat_path, inf_path, tobs, dm, accel, accel_cell=None):
    """Parse .cohout file containing ranked candidates from coherent_search."""
    candidates = []
    with open(cohout_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split()
            # Format: Num S/N Frequency(Hz) Period(ms) #Harm Ducy(%)
            if len(parts) < 5:
                continue
            rank = int(parts[0])
            snr = float(parts[1])
            freq = float(parts[2])
            period_ms = float(parts[3])
            numharm = int(parts[4])
            ducy = float(parts[5]) if len(parts) > 5 and parts[5] != "-" else None

            record = {
                "rank": rank,
                "snr": snr,
                "freq": freq,
                "period": period_ms / 1000.0,
                "period_ms": period_ms,
                "numharm": numharm,
                "ducy": ducy,
                "dm": dm,
                "accel": accel,
                "accel_cell": accel_cell,
                "source_file": str(dat_path),
                "source_inf": str(inf_path),
                "observation_sec": tobs,
            }
            cand = candidate_from_coherent(record)
            candidates.append(cand)
    return candidates


def run_gpu_coherent_search(
    inf_files,
    a_min=0.0,
    a_max=0.0,
    da=None,
    period_min=0.0005,
    period_max=None,
    snr_threshold=5.5,
    nharms=120,
    maxdecim=12,
    device_id=0,
    outdir="./candidates_coherent",
    zaplist="",
    c_bin=None,
    ncands=100,
    blocksize=8192,
    *,
    inf_metadata=None,
    limit_spin_frequency=False,
    fundamental_max=None,
    cache_chunks=False,
    duplicate_bins=None,
    period_snr_thresholds=None,
    cpu_threads=None,
    adaptive_accel=None,
    acc_tol=1.10,
    acc_pulse_width_us=64.0,
):
    """Run GPU CoherentSearch, optionally limiting candidate spin frequency before merging."""
    if not inf_files:
        raise ValueError("No current-run INF files supplied to CoherentSearch")
    if not math.isfinite(snr_threshold):
        raise ValueError("Invalid period bounds or SNR threshold")
    period_min, period_max = resolve_coherent_period_range(period_min, period_max)
    if period_max is None:
        # A single native command shares its low-frequency bound across all DATs.
        # Use the shortest current observation so every trial spans a full turn.
        if inf_metadata is None:
            inf_metadata = {Path(inf): read_inf_metadata(Path(inf)) for inf in inf_files}
        observation_sec = min(float(inf_metadata[Path(inf)]["N"]) *
                              float(inf_metadata[Path(inf)]["dt"]) for inf in inf_files)
        period_min, period_max = resolve_coherent_period_range(
            period_min, period_max, observation_sec=observation_sec)

    if blocksize <= 0:
        raise ValueError("CoherentSearch blocksize must be positive")

    resolved_bin = resolve_coherent_search_binary(c_bin)
    if adaptive_accel is None:
        adaptive_accel = da is None
    da = 1.0 if da is None else da
    if not all(math.isfinite(v) for v in (a_min, a_max, da, acc_tol, acc_pulse_width_us)):
        raise ValueError("Acceleration options must be finite")
    if a_min > a_max or da <= 0 or acc_tol <= 1 or acc_pulse_width_us <= 0:
        raise ValueError("Invalid acceleration bounds, step or smearing tolerance")
    adaptive = adaptive_accel and a_min != a_max
    fixed_accels = None if adaptive else acceleration_trials(a_min, a_max, da)

    outdir_path = Path(outdir).resolve()
    cands_dir = outdir_path / "cohout_files"
    cands_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = outdir_path / "coherent_trials.tsv"
    lofreq = 1.0 / period_max
    spin_fmax = 1.0 / period_min
    hifreq_global = spin_fmax if fundamental_max is None else fundamental_max
    if not math.isfinite(hifreq_global) or hifreq_global <= lofreq:
        raise ValueError("CoherentSearch trial fundamental upper bound must exceed its lower bound")
    frequency_format = ".17g" if limit_spin_frequency else ".6f"

    dat_entries = []
    with open(manifest_path, "w", encoding="utf-8") as manifest:
        for inf_p in inf_files:
            inf_path = Path(inf_p).resolve()
            meta = (read_inf_metadata(inf_path) if inf_metadata is None
                    else inf_metadata[Path(inf_p)])
            dat_path = inf_path.with_suffix(".dat")
            if not dat_path.is_file():
                raise FileNotFoundError(f"Missing DAT file for {inf_path}: {dat_path}")

            nsamples = int(meta["N"])
            dt = float(meta["dt"])
            dm = float(meta.get("dm", meta.get("DM")))
            tobs = nsamples * dt

            # Compute frequency bounds
            nyquist = 0.5 / dt
            hifreq = min(hifreq_global, nyquist)
            if hifreq <= lofreq:
                raise ValueError(f"DM {dm}: resolved hifreq={hifreq:.2f} Hz <= lofreq={lofreq:.2f} Hz")

            # Validate warp monotonicity: |a| * T < 2 * c
            if max(abs(a_min), abs(a_max)) * tobs >= 2 * 299792458.0:
                raise ValueError("Time-domain warp must be monotonic over observation duration")

            if adaptive:
                step = adaptive_acceleration_step(meta, acc_tol, acc_pulse_width_us)
                accels = adaptive_acceleration_trials(a_min, a_max, step)
                accels_str = ",".join(format(a, ".17g") for a in accels)
            else:
                accels_str = ",".join(f"{a:.4f}" for a in fixed_accels)
                accels = [float(a) for a in accels_str.split(",")]
            # Native output names retain only three decimal places. Never silently
            # overwrite one trial with another or read it under the wrong acceleration.
            tags = [f"{a:+.3f}" if a != 0 else "+0.000" for a in accels]
            if len(set(tags)) != len(tags):
                raise ValueError(f"DM {dm}: acceleration grid exceeds native .cohout filename precision (0.001 m/s^2)")
            manifest.write(f"{dat_path}\t{accels_str}\t{hifreq:{frequency_format}}\n")
            dat_entries.append((dat_path, inf_path, tobs, dm, accels, tags))

    cmd = [
        resolved_bin,
        "--manifest", str(manifest_path),
        "--outdir", str(cands_dir),
        "--threshold", str(snr_threshold),
        "--nharms", str(nharms),
        "--maxdecim", str(maxdecim),
        "--lofreq", format(lofreq, ".17g"),
        "--hifreq", f"{hifreq_global:{frequency_format}}",
        "--ncands", str(ncands),
        "--blocksize", str(blocksize),
        "--gpu", str(device_id),
    ]
    if limit_spin_frequency:
        cmd.extend(["--output-fmax", f"{spin_fmax:{frequency_format}}"])
    if duplicate_bins is not None:
        cmd.extend(["--drtol", str(duplicate_bins)])
    if period_snr_thresholds is not None:
        cmd.extend(["--period-thresholds", ",".join(map(str, period_snr_thresholds))])
    if zaplist and Path(zaplist).is_file():
        cmd.extend(["--zaplist", str(Path(zaplist).resolve())])

    started = time.monotonic()
    extra_env = {}
    if cpu_threads is not None:
        extra_env["OMP_NUM_THREADS"] = str(cpu_threads)
    if cache_chunks:
        extra_env["COH_CRAFTS_CHUNK_CACHE"] = os.environ.get("COH_CRAFTS_CHUNK_CACHE", "1")

    counts = [len(entry[4]) for entry in dat_entries]
    total_trials = sum(counts)
    if adaptive:
        grid_summary = f"{len(dat_entries)} DMs, {total_trials} templates ({min(counts)}–{max(counts)} per DM, adaptive)"
    else:
        grid_summary = f"{len(dat_entries)} DMs x {counts[0]} accels"
    run_command(cmd, f"GPU CoherentSearch ({grid_summary})", extra_env=extra_env)

    all_candidates = []
    for dat_path, inf_path, tobs, dm, accels, tags in dat_entries:
        stem = dat_path.stem
        for index, (a, tag) in enumerate(zip(accels, tags)):
            cell = acceleration_cell(accels, index) if adaptive else None
            expected_cohout = cands_dir / f"{stem}_acc{tag}_red.cohout"
            if expected_cohout.is_file():
                cands = parse_cohout_file(expected_cohout, dat_path, inf_path, tobs, dm, a, cell)
                all_candidates.extend(cands)

    elapsed = time.monotonic() - started
    print(f"[CoherentSearch] Searched {grid_summary} in {elapsed:.2f}s; {len(all_candidates)} raw detections")
    return all_candidates
