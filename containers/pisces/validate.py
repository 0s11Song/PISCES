#!/usr/bin/env python3
"""Exercise the installed PISCES image on dispersed synthetic pulsars.

Run inside the image with no network and no host source mounts. Every check is
required; a skipped GPU or empty classifier result is a failure.
"""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import struct
import subprocess
import sys
import time

import numpy as np


def runCommand(command, log, timeout=600):
    print("Running:", " ".join(map(str, command)), flush=True)
    started = time.monotonic()
    with log.open("w") as stream:
        result = subprocess.run(list(map(str, command)), stdout=stream,
                                stderr=subprocess.STDOUT, timeout=timeout)
    if result.returncode:
        tail = log.read_text(errors="replace")[-6000:]
        raise RuntimeError(f"Command failed ({result.returncode}); {log}\n{tail}")
    return round(time.monotonic() - started, 3)


def writeFilterbank(path, data, dt):
    def string(value):
        encoded = value.encode()
        return struct.pack("<i", len(encoded)) + encoded

    header = string("HEADER_START")
    fields = [("source_name", "pisces-container-injection"), ("nchans", data.shape[1]),
              ("nbits", 32), ("nifs", 1), ("tsamp", dt), ("fch1", 400.0),
              ("foff", 0.5), ("tstart", 60000.125), ("src_raj", 0.0),
              ("src_dej", 0.0), ("telescope_id", 21)]
    for key, value in fields:
        header += string(key)
        header += string(value) if isinstance(value, str) else struct.pack(
            "<i" if isinstance(value, int) else "<d", value)
    path.write_bytes(header + string("HEADER_END") + data.astype("<f4").tobytes())


def checkFoldProducts(directory, validatePfd):
    manifest = json.loads((directory / "folding_manifest.json").read_text())
    entries = manifest["candidates"]
    if not entries:
        raise RuntimeError(f"No raw-fold candidates: {directory}")
    for entry in entries:
        pfd = Path(entry["pfd"])
        validatePfd(pfd)
        for suffix in (".ps", ".png"):
            product = Path(str(pfd) + suffix)
            if not product.is_file() or product.stat().st_size == 0:
                raise RuntimeError(f"Missing fold diagnostic: {product}")
    return len(entries)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--outdir", type=Path, required=True,
                        help="New writable directory for evidence and logs")
    args = parser.parse_args()
    outdir = args.outdir.resolve()
    outdir.mkdir(parents=True, exist_ok=False)
    root = Path(os.environ.get("PISCES_HOME", "/opt/pisces"))
    pipeline = root / "pipeline"
    multi = Path(os.environ.get("MULTI_DIR", "/code/Multi"))
    sys.path.insert(0, str(pipeline))
    from pisces_pipeline import validate_screening_pfd
    from sifter import read_inf_metadata

    report = {"success": False, "uid": os.getuid(), "python": sys.version,
              "pisces_home": str(root), "checks": {}, "errors": {}}
    report_path = outdir / "report.json"
    weights = sorted((multi / "trained_model").glob("*.pth"))
    checksums = {str(path): hashlib.sha256(path.read_bytes()).hexdigest() for path in weights}

    def check(name, action):
        try:
            report["checks"][name] = action()
            print(f"PASS {name}", flush=True)
        except Exception as error:
            report["errors"][name] = str(error)
            print(f"FAIL {name}: {error}", flush=True)
        report_path.write_text(json.dumps(report, indent=2))

    def checkGpu():
        import ctypes
        import cupy as cp
        count = cp.cuda.runtime.getDeviceCount()
        if count < 1:
            raise RuntimeError("No CUDA device")
        values = cp.arange(16, dtype=cp.float32)
        np.testing.assert_array_equal(cp.asnumpy(values * values), np.arange(16) ** 2)
        # CuPy wheels report their statically linked CUDA build runtime. Check
        # the image's native shared runtime independently, as used by PISCES.
        runtime_path = Path("/usr/local/cuda/lib64/libcudart.so").resolve()
        native_runtime = ctypes.CDLL(str(runtime_path))
        native_version = ctypes.c_int()
        status = native_runtime.cudaRuntimeGetVersion(ctypes.byref(native_version))
        if status != 0 or native_version.value != 11030:
            raise RuntimeError(f"Expected native CUDA 11.3 runtime (11030), got "
                               f"{native_version.value}, status={status}: {runtime_path}")
        properties = cp.cuda.runtime.getDeviceProperties(0)
        name = properties["name"]
        return {"devices": count, "native_runtime": native_version.value,
                "native_runtime_path": str(runtime_path),
                "cupy_wheel_runtime": cp.cuda.runtime.runtimeGetVersion(),
                "cupy_version": cp.__version__,
                "device": name.decode() if isinstance(name, bytes) else name}

    check("cuda", checkGpu)

    def checkTimeWarp():
        from warp_gffa.searcher import WarpFfaSearcher

        samples, dt, period, accel = 2**20, .001, .128, 300.
        x = np.arange(samples, dtype=np.float64)
        # Inverse of the native, midpoint-referenced acceleration warp.
        src = x + accel * dt / (2 * 299792458.) * x * (x - samples)
        t = np.interp(x, src, x) * dt
        phase = (t / period + .5) % 1 - .5
        data = (np.random.default_rng(913).normal(0, 1, samples) +
                .55 * np.exp(-.5 * (phase / .035)**2)).astype(np.float32)
        directory = outdir / "accelerated_dat"
        directory.mkdir()
        dat = directory / "synthetic_DM20.00.dat"
        data.tofile(dat)
        dat.with_suffix(".inf").write_text(
            f" Number of bins in the time series = {samples}\n"
            f" Width of each time series bin (sec) = {dt}\n"
            " Dispersion measure (cm-3 pc) = 20\n")
        manifest = directory / "trials.tsv"
        trials = [-accel, 0., accel]
        manifest.write_text(f"{dat}\t-300,0,300\t8.2\n")
        command = [os.environ["COHERENT_SEARCH_BIN"], "--manifest", manifest,
                   "--outdir", directory, "--threshold", "5", "--nharms", "16",
                   "--maxdecim", "1", "--lofreq", "7.5", "--hifreq", "8.2",
                   "--ncands", "5", "--blocksize", "8192", "--gpu", "0"]
        runCommand(command, directory / "coherent.log")
        coherent = {}
        for trial in trials:
            path = directory / f"{dat.stem}_acc{trial:+.3f}_red.cohout"
            rows = [row.split() for row in path.read_text().splitlines()
                    if row.strip() and not row.startswith("#")]
            coherent[trial] = max((float(row[1]) for row in rows
                                    if abs(float(row[3]) / 1000 - period) < .002 * period),
                                   default=0.)
        if coherent[accel] <= max(coherent[-accel], coherent[0.], 5.):
            raise RuntimeError(f"CoherentSearch failed to recover accelerated pulsar: {coherent}")

        searcher = WarpFfaSearcher(nsamples=samples, tsamp=dt,
                                  period_min=.125, period_max=.131,
                                  bins_min=64, bins_max=128, min_periods=8,
                                  duty_cycle_max=.2, series_tile_size=1,
                                  enable_gpu_preprocess=True, device_id=0)
        ffa = {}
        try:
            searcher.load_dm_batch(data, dms=[20.], preprocess_on_gpu=True)
            for trial in trials:
                peaks = searcher.search_acceleration(trial, snr_threshold=5.)
                ffa[trial] = max((float(peak.snr) for peak in peaks
                                  if abs(peak.period - period) < .002 * period),
                                 default=0.)
        finally:
            searcher.close()
        if ffa[accel] <= max(ffa[-accel], ffa[0.], 5.):
            raise RuntimeError(f"Warp-FFA failed to recover accelerated pulsar: {ffa}")
        return {"period_sec": period, "accel_m_s2": accel,
                "coherent_snr": coherent, "warp_ffa_snr": ffa}

    check("accelerated_dat", checkTimeWarp)

    n, channels, dt, dm = 65536, 32, 0.001, 20.0
    fast_period, slow_period = 0.128, 0.731
    frequencies = 400.0 + 0.5 * np.arange(channels)
    factors = np.asarray(4148.808 / dt * (frequencies ** -2 - frequencies.max() ** -2),
                         dtype=np.float32)
    delays = np.rint(np.float32(dm) * factors).astype(int)
    raw_time = np.arange(n)[:, None] * dt - delays[None, :] * dt
    data = 100.0 + np.random.default_rng(713).normal(0, 1, (n, channels))
    for period, amplitude, width in ((fast_period, 8.0, 0.08), (slow_period, 5.0, 0.05)):
        phase = (raw_time / period - 0.3 + 0.5) % 1 - 0.5
        data += amplitude * np.exp(-0.5 * (phase / width) ** 2)
    data = data.astype(np.float32)
    fil = outdir / "injected.fil"
    writeFilterbank(fil, data, dt)
    report["injection"] = {"samples": n, "channels": channels, "dt": dt, "dm": dm,
                           "periods": [fast_period, slow_period], "seed": 713,
                           "filterbank_sha256": hashlib.sha256(fil.read_bytes()).hexdigest()}
    common = [str(fil), "--dm-min", "19", "--dm-max", "21", "--ddm", "1",
              "--gulp", "4096", "--nsub", "8", "--npart", "8", "--nbin", "64",
              "--not-rm", "--no-zerodm", "--no-iqrm", "--no-runavg", "--clfd", "0",
              "--pool-size", "2", "--max-cands", "4", "--no-cache-stokes"]
    # JSON is a YAML subset; keep the validation search settings explicit.
    ffa_config = outdir / "ffa_config.yaml"
    ffa_config.write_text(json.dumps(dict(period_min=.70, period_max=.82, snr_threshold=6,
                                         bins_min=64, bins_max=128, batch_size=2)))
    jobs = [
        ("fft_multi_singlepulse", "pisces_pipeline.py",
         ["--numharm", "2", "--batchsize", "2", "--sigmacut", "6", "--sigma", "6",
          "--fmin", "7", "--fmax", "9", "--s"], [fast_period]),
        ("ffa", "pisces_pipeline_ffa.py",
         ["--ffa-config", str(ffa_config)], [slow_period]),
        ("coherent", "pisces_pipeline_coherent.py",
         ["--pmin", "0.12", "--pmax", "0.14", "--snr", "5.5", "--nharms", "8",
          "--ncands", "8"], [fast_period]),
        ("hybrid", "pisces_pipeline_hybrid.py",
         ["--pmin", "0.12", "--pmax", "0.82", "--split-period", "0.5",
          "--nharms", "8", "--ncands", "8", "--ffa-config", str(ffa_config)],
         [fast_period, slow_period]),
    ]

    def checkPipeline(name, script, options, expected_periods):
        directory = outdir / name
        command = [sys.executable, pipeline / script, *common, "--outdir", directory, *options]
        elapsed = runCommand(command, outdir / f"{name}.log")
        summary = json.loads((directory / "pipeline_summary.json").read_text())
        candidates = json.loads((directory / "candidates.json").read_text())["candidates"]
        # Hybrid intentionally merges harmonic coincidences across engines.
        # Preserve the distinction between its chosen representative and the
        # original detected period stored in cross-engine provenance.
        provenance = []
        pending = list(candidates)
        for candidate in pending:
            matches = candidate.get("cross_engine_matches", [])
            provenance.extend(matches)
            pending.extend(matches)
        recoveries = []
        for period in expected_periods:
            representatives = [cand for cand in candidates if abs(cand["period"] - period) < 0.002 * period]
            matches = [cand for cand in provenance if abs(cand["period"] - period) < 0.002 * period]
            if not representatives and not matches:
                raise RuntimeError(f"Did not recover injected P={period}: {directory}")
            recoveries.append({"injected_period": period,
                               "representative_periods": [cand["period"] for cand in representatives],
                               "cross_engine_provenance_periods": [cand["period"] for cand in matches]})
        dats = [Path(row) for row in (directory / "datfiles.txt").read_text().splitlines() if row]
        if len(dats) != 3:
            raise RuntimeError(f"Expected three DM trials, got {len(dats)}")
        for dat in dats:
            trial_dm = read_inf_metadata(dat.with_suffix(".inf"))["dm"]
            trial_delays = np.rint(np.float32(trial_dm) * factors).astype(int)
            padded = np.pad(data, ((0, int(trial_delays.max())), (0, 0)))
            expected = np.zeros(n, dtype=np.float32)
            for channel in range(channels):
                expected += padded[trial_delays[channel]:trial_delays[channel] + n, channel]
            np.testing.assert_allclose(np.fromfile(dat, dtype=np.float32), expected,
                                       rtol=1e-6, atol=0.002)
        result = {"elapsed_sec": elapsed, "candidate_count": len(candidates),
                  "recovered_periods": expected_periods, "recoveries": recoveries,
                  "dat_trials_checked": len(dats),
                  "timing": summary["timing"]}
        if name != "fft_multi_singlepulse":
            result["raw_pfds"] = checkFoldProducts(directory, validate_screening_pfd)
            return result
        manifest = json.loads((directory / "dat_folding_manifest.json").read_text())
        expected_pfds = {str(Path(item["pfd"]).resolve()) for item in manifest}
        probabilities = {}
        for row in (directory / "dat_clf_result.txt").read_text().splitlines():
            filename, value = row.rsplit(None, 1)
            probability = float(value)
            if filename in probabilities or not math.isfinite(probability) or not 0 <= probability <= 1:
                raise RuntimeError(f"Invalid or duplicate Multi score: {row}")
            probabilities[filename] = probability
        if not probabilities or set(probabilities) != expected_pfds:
            raise RuntimeError("Multi did not score every DAT screening PFD exactly once")
        for pfd in expected_pfds:
            validate_screening_pfd(pfd)
        if not (directory / "injected_singlepulse.ps").is_file():
            raise RuntimeError("Missing observation-level single-pulse summary")
        if len(list(directory.glob("*.singlepulse"))) != len(dats):
            raise RuntimeError("Missing per-DM single-pulse results")
        result["multi_probabilities"] = probabilities
        result["singlepulse_trials"] = len(dats)
        result["raw_pfds"] = checkFoldProducts(directory, validate_screening_pfd) if (
            directory / "folding_manifest.json").is_file() else 0
        # Exercise raw folding even when the actual model rejects this injection.
        fold_list = outdir / "fft_recovered_candidate.txt"
        fold_list.write_text(f"{dm} {fast_period} 0 0\n")
        raw_dir = outdir / "fft_raw_fold"
        runCommand([root / "bin/pulsar_fold", fil, "--cands", fold_list,
                    "--gulp", "4096", "--nsub", "8", "--npart", "8", "--nbin", "64",
                    "--outdir", raw_dir, "--no-runavg", "--clfd", "0", "--prepfold",
                    "--plot", "--pool-size", "2"], outdir / "fft_raw_fold.log")
        result["independent_raw_pfds"] = checkFoldProducts(raw_dir, validate_screening_pfd)
        return result

    for name, script, options, expected in jobs:
        check(name, lambda: checkPipeline(name, script, options, expected))

    def checkWeights():
        after = {str(path): hashlib.sha256(path.read_bytes()).hexdigest() for path in weights}
        if len(weights) < 2 or checksums != after:
            raise RuntimeError("Both Multi weights must be present and unchanged")
        return after

    check("model_integrity", checkWeights)
    report["success"] = not report["errors"]
    report_path.write_text(json.dumps(report, indent=2))
    print(f"Validation {'passed' if report['success'] else 'failed'}: {report_path}", flush=True)
    return 0 if report["success"] else 1


if __name__ == "__main__":
    sys.exit(main())
