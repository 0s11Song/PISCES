#!/usr/bin/env python3
"""Run warp_gffa without discarding DM provenance or hiding search failures."""

import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np

from ffa_config import DEFAULT_FFA_CONFIG, read_ffa_yaml

WARP_GFFA_PATH = os.environ.get("WARP_GFFA_PYTHON", str(Path(__file__).resolve().parents[1] / "vendor/warp_gffa/python"))
if WARP_GFFA_PATH not in sys.path:
    sys.path.insert(0, WARP_GFFA_PATH)
try:
    from warp_gffa.searcher import WarpFfaSearcher
    from warp_gffa.infodata import read_inf
    HAVE_WARP_GFFA = True
except ImportError:
    HAVE_WARP_GFFA = False


def load_dat_file(dat_path, nsamples, normalise=True):
    if os.path.getsize(dat_path) != nsamples * 4:
        raise ValueError(f"DAT length does not match INF: {dat_path}")
    data = np.fromfile(dat_path, dtype=np.float32)
    if data.size != nsamples or not np.all(np.isfinite(data)):
        raise ValueError(f"Invalid or incomplete DAT samples: {dat_path}")
    if not normalise:
        return data
    # Compatibility helper for callers requesting only global normalisation.
    # The search path loads raw samples and uses native running-median preprocessing.
    mean = np.mean(data, dtype=np.float64)
    std = np.std(data, dtype=np.float64)
    if std == 0.0:
        data.fill(0.0)
    else:
        np.subtract(data, mean, out=data)
        np.divide(data, std, out=data)
    return data


def acceleration_trials(a_min, a_max, da):
    """Include both requested bounds; the final interval may be shorter than da."""
    if not all(math.isfinite(v) for v in (a_min, a_max, da)) or da <= 0 or a_min > a_max:
        raise ValueError("FFA acceleration bounds must be finite and ordered; da must be positive")
    if a_min == a_max:
        return [float(a_min)]
    steps = (a_max - a_min) / da
    if not math.isfinite(steps):
        raise ValueError("FFA acceleration grid is not representable")
    count = math.floor(steps)
    values = [a_min + index * da for index in range(count + 1)]
    if math.isclose(values[-1], a_max, rel_tol=1e-12, abs_tol=1e-12 * da):
        values[-1] = a_max
    else:
        values.append(a_max)
    return values


def ffa_search_segments(period_min, period_max, bins_min=None, bins_max=None,
                        snr_threshold=None, segment_definitions=None):
    if (not all(math.isfinite(v) for v in (period_min, period_max))
            or not 0 < period_min < period_max):
        raise ValueError("FFA requires finite 0 < period_min < period_max")
    if snr_threshold is not None and not math.isfinite(snr_threshold):
        raise ValueError("FFA SNR threshold must be finite")
    for value in (bins_min, bins_max):
        if value is not None and (not isinstance(value, int) or value <= 0):
            raise ValueError("FFA profile bins must be positive integers")
    if bins_min is not None and bins_max is not None and bins_min > bins_max:
        raise ValueError("FFA bins_min must not exceed bins_max")
    definitions = list(segment_definitions if segment_definitions is not None
                       else read_ffa_yaml(DEFAULT_FFA_CONFIG)["segments"])
    if period_min < definitions[0][1]:
        first = definitions[0]
        definitions.insert(0, ("below-" + first[0], period_min, first[1], *first[3:]))
    if period_max > definitions[-1][2]:
        last = definitions[-1]
        definitions.append(("extended-" + last[0], last[2], period_max, *last[3:]))
    segments = []
    for name, low, high, bmin, bmax, duty, threshold in definitions:
        low, high = max(low, period_min), min(high, period_max)
        if low >= high:
            continue
        bmin = bmin if bins_min is None else bins_min
        bmax = bmax if bins_max is None else bins_max
        if bmin > bmax:
            raise ValueError(f"FFA bins_min exceeds bins_max for segment {name}")
        segments.append({"name": name, "period_min": low, "period_max": high,
                         "bins_min": bmin, "bins_max": bmax,
                         "min_periods": 8, "duty_cycle_max": duty,
                         "width_trial_spacing": 1.5,
                         "snr_threshold": threshold if snr_threshold is None else snr_threshold})
    return segments


def stage_device_batch(cupy, searcher, data, device_id):
    if cupy is None or getattr(searcher, "supports_device_batches", False) is not True:
        return None
    try:
        # Disable the pool so a batch releases staging memory before the next.
        with cupy.cuda.Device(device_id), cupy.cuda.using_allocator(None):
            return cupy.asarray(data)
    except cupy.cuda.memory.OutOfMemoryError:
        print("[FFA] Insufficient device staging memory; using the host batch")
        return None


def automatic_ffa_segments(period_min, period_max, tsamp, snr_threshold=None):
    """Octaves anchored at the requested lower bound, with >=200 us bins."""
    if (not all(math.isfinite(v) for v in (period_min, period_max, tsamp))
            or not 0 < period_min < period_max or tsamp <= 0):
        raise ValueError("FFA requires ordered positive periods and sampling interval")
    resolution = max(tsamp, 200e-6)
    if period_min < 2 * resolution:
        raise ValueError(f"FFA minimum period must be >= {2 * resolution:g} s (two bins)")
    segments = []
    low = period_min
    while low < period_max:
        high = min(2 * low, period_max)
        bmin = min(1024, math.floor(low / resolution))
        # Avoid roundoff violating the native plan's strict sampling constraint.
        while bmin * resolution > low:
            bmin -= 1
        threshold = 7.0 if low < .5 else 6.5
        segments.append({"name": f"octave-{len(segments)}",
                         "period_min": low, "period_max": high,
                         "bins_min": bmin, "bins_max": math.ceil(bmin * 1.1),
                         "min_periods": 8, "duty_cycle_max": .15 if low < .1 else .10,
                         "width_trial_spacing": 1.5,
                         "snr_threshold": threshold if snr_threshold is None else snr_threshold,
                         "initial_bin_seconds": low / bmin})
        low = high
    return segments


def search_loaded_batch(searcher, items, accels, segment, duration):
    for accel in accels:
        peaks = searcher.search_acceleration(accel=float(accel),
                                            snr_threshold=segment["snr_threshold"])
        for peak in peaks:
            if not segment["period_min"] <= peak.period <= segment["period_max"]:
                continue
            info, path = items[peak.series_index]
            yield {"dm": float(info.DM), "period": float(peak.period),
                   "freq": float(peak.frequency), "snr": float(peak.snr),
                   "width": int(peak.width), "accel": float(peak.accel),
                   "source_file": path, "source_inf": str(Path(path).with_suffix(".inf")),
                   "observation_sec": duration, "type": "FFA",
                   "ffa_segment": segment["name"], "ffa_segment_config": segment.copy()}


def run_gpu_ffa(inf_files, period_min=0.1, period_max=10.0, bins_min=None,
                bins_max=None, snr_threshold=None, batch_size=8, device_id=0,
                a_min=0.0, a_max=0.0, da=1.0, outdir="./candidates",
                running_median_width_seconds=5.0, auto_segments=False, segment_definitions=None):
    if not HAVE_WARP_GFFA:
        raise RuntimeError("warp_gffa is required when --ffa is enabled")
    if not inf_files:
        raise ValueError("No current-run INF files supplied to FFA")
    segments = ffa_search_segments(period_min, period_max, bins_min, bins_max, snr_threshold,
                                   segment_definitions)
    if (batch_size <= 0 or not math.isfinite(running_median_width_seconds)
            or running_median_width_seconds <= 0):
        raise ValueError("Invalid FFA batch size or running median width")
    accels = acceleration_trials(a_min, a_max, da)
    Path(outdir).mkdir(parents=True, exist_ok=True)
    info_list = [(read_inf(p), str(Path(p).with_suffix(".dat"))) for p in inf_files]
    nsamples, tsamp = int(info_list[0][0].N), float(info_list[0][0].dt)
    if nsamples <= 0 or not math.isfinite(tsamp) or tsamp <= 0:
        raise ValueError("FFA requires positive N and dt")
    for info, path in info_list:
        if info.N != nsamples or info.dt != tsamp or os.path.getsize(path) != nsamples * 4:
            raise ValueError(f"Inconsistent FFA DAT/INF metadata: {path}")
    if auto_segments:
        if bins_min is not None or bins_max is not None:
            raise ValueError("Automatic FFA segments do not accept manual bin overrides")
        segments = automatic_ffa_segments(period_min, period_max, tsamp, snr_threshold)
    if max(abs(a_min), abs(a_max)) * nsamples * tsamp >= 2 * 299792458.0:
        raise ValueError("FFA warp must be monotonic over the observation")
    duration = nsamples * tsamp
    skipped = []
    active = []
    for segment in segments:
        low, high = segment["period_min"], segment["period_max"]
        min_periods = max(2, min(segment["min_periods"], math.floor(duration / high)))
        effective_max = min(high, duration / min_periods)
        if effective_max <= low:
            skipped.append({**segment, "reason": "fewer than two periods fit"})
            print(f"[FFA] Skipping {segment['name']} ({low:g}..{high:g} s): "
                  f"two periods do not fit in the {duration:g} s observation")
            continue
        active.append({**segment, "requested_period_max": high, "period_max": effective_max,
                       "min_periods": min_periods})
    segments = active
    manifest = {"complete": False, "segments": segments, "skipped_segments": skipped, "accels": accels,
                "nsamples": nsamples, "tsamp": tsamp,
                "preprocessing": {"method": "riptide_running_median_gpu",
                                  "width_seconds": running_median_width_seconds,
                                  "min_points": 101, "normalise": True},
                "inputs": [{"source_inf": str(Path(path).with_suffix(".inf")),
                            "source_dat": path, "dm": float(info.DM)}
                           for info, path in info_list]}
    manifest_path = Path(outdir, "ffa_search_manifest.json")
    manifest_path.write_text(json.dumps(manifest, indent=2))
    started = time.monotonic()
    peaks_by_segment = {segment["name"]: [] for segment in segments}
    upload_modes = set()
    cupy = None
    if len(segments) > 1:
        try:
            import cupy
        except ImportError:
            pass

    # Keep one host batch and one segment plan live. The device API copies
    # the staging array before applying its segment-specific preprocessing.
    for first in range(0, len(info_list) if segments else 0, batch_size):
        items = info_list[first:first + batch_size]
        dms = [float(info.DM) for info, path in items]
        data = np.stack([load_dat_file(path, nsamples, normalise=False) for info, path in items])
        device_data = None
        for index, segment in enumerate(segments):
            searcher = WarpFfaSearcher(nsamples=nsamples, tsamp=tsamp,
                                      period_min=segment["period_min"], period_max=segment["period_max"],
                                      bins_min=segment["bins_min"], bins_max=segment["bins_max"],
                                      min_periods=segment["min_periods"],
                                      duty_cycle_max=segment["duty_cycle_max"],
                                      width_trial_spacing=segment["width_trial_spacing"],
                                      series_tile_size=len(items), device_id=device_id,
                                      enable_gpu_preprocess=True,
                                      running_median_width_seconds=running_median_width_seconds)
            try:
                if index == 0:
                    device_data = stage_device_batch(cupy, searcher, data, device_id)
                if device_data is None:
                    upload_modes.add("host_per_segment")
                    searcher.load_dm_batch(data, dms=dms, preprocess_on_gpu=True)
                else:
                    upload_modes.add("shared_device_batch")
                    searcher.load_dm_batch(device_data, dms=dms, preprocess_on_gpu=True)
                peaks_by_segment[segment["name"]].extend(
                    search_loaded_batch(searcher, items, accels, segment, duration))
            finally:
                searcher.close()
        del device_data, data

    all_peaks = []
    for segment in segments:
        peaks = peaks_by_segment[segment["name"]]
        segment["raw_peaks"] = len(peaks)
        all_peaks.extend(peaks)
        print(f"[FFA] {segment['name']}: {segment['period_min']:g}..{segment['period_max']:g} s, "
              f"bins={segment['bins_min']}..{segment['bins_max']}, "
              f"min_periods={segment['min_periods']}, "
              f"S/N >= {segment['snr_threshold']:g}: {segment['raw_peaks']} raw peaks")
    manifest["upload_modes"] = sorted(upload_modes)
    manifest["complete"] = True
    manifest["elapsed_sec"] = time.monotonic() - started
    manifest_path.write_text(json.dumps(manifest, indent=2))
    print(f"[FFA] Searched {len(info_list)} DMs x {len(accels)} accelerations x {len(segments)} segments "
          f"in {manifest['elapsed_sec']:.2f}s; {len(all_peaks)} raw peaks")
    return all_peaks
