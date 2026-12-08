#!/usr/bin/env python3
"""Parse PRESTO output and sift candidates at the observation's resolution."""

import argparse
from bisect import bisect_left, bisect_right
import copy
import glob
import json
import math
import os
import re
import struct
from decimal import Decimal
from pathlib import Path
from typing import List, Optional


class Candidate:
    def __init__(self, dm, period, freq, sigma, sum_power=0.0, coh_power=0.0,
                 num_harm=1, fdot=0.0, fdotdot=0.0, cand_id=0,
                 source_file="", cand_type="FFT", observation_sec=0.0):
        self.dm = float(dm)
        self.period = float(period)
        self.freq = float(freq)
        self.sigma = float(sigma)
        self.search_sigma = self.sigma
        self.harm_powers = []
        self.sum_power = float(sum_power)
        self.coh_power = float(coh_power)
        self.num_harm = int(num_harm)
        self.fdot = float(fdot)
        self.fdotdot = float(fdotdot)
        self.fold_period = self.period
        self.fold_freq = self.freq
        self.fold_fdot = self.fdot
        self.fold_fdotdot = self.fdotdot
        self.fft_r = None
        self.fft_z = None
        self.fft_w = None
        self.frequency_error_bins = None
        self.dm_merge_tolerance_bins = None
        self.has_adjacent_dm = False
        self.is_dm_edge = None
        self.fft_amplitude_snr = None
        self.fft_sift_threshold = None
        self.fft_reference_threshold = None
        self.fft_trial_ratio = None
        self.fft_sift_policy = "legacy"
        self.cross_engine_matches = []
        self.accel = None
        self.accel_cell = None
        self.warp_frequency = None
        self.coherent_duty_cycle = None
        self.search_frame = "topo"
        self.fold_frame = "topo"
        self.candidate_epoch_mjd = None
        self.fold_epoch_mjd = None
        self.ffa_segment = None
        self.ffa_segment_config = None
        self.spin_reference = "observation start"
        self.fold_phase_error_bound = 0.0
        self.spin_precision_source = "input_parameters"
        self.source_binary = ""
        self.cand_id = int(cand_id)
        self.source_cand_id = int(cand_id)
        self.source_file = str(source_file)
        self.source_inf = ""
        self.source_dat = ""
        self.cand_type = cand_type
        self.observation_sec = float(observation_sec)
        self.metric = "ffa_snr" if cand_type == "FFA" else ("coherent_snr" if cand_type == "COHERENT" else "presto_sigma")
        if not all(math.isfinite(value) for value in (self.dm, self.period, self.freq, self.sigma,
                                                      self.fdot, self.fdotdot, self.observation_sec)):
            raise ValueError("Candidate parameters must be finite")
        if self.dm < 0 or self.period <= 0 or self.freq <= 0 or self.observation_sec < 0:
            raise ValueError("Invalid candidate DM, period, frequency, or observation length")
        self.hits = [{"dm": self.dm, "score": self.sigma,
                      "source_file": self.source_file, "source_cand_id": self.source_cand_id}]
        self.is_harmonic = False
        self.parent_cand_id = None
        self.harmonic_relation = ""

    @property
    def dm_hits(self):
        return len({hit["dm"] for hit in self.hits})

    def to_dict(self):
        return {"id": self.cand_id, "type": self.cand_type, "dm": self.dm,
                "period": self.period, "freq": self.freq, "fdot": self.fdot,
                "fdotdot": self.fdotdot, "sigma": self.sigma, "search_sigma": self.search_sigma,
                "harm_powers": self.harm_powers, "metric": self.metric,
                "fold_period": self.fold_period, "fold_freq": self.fold_freq,
                "fold_fdot": self.fold_fdot, "fold_fdotdot": self.fold_fdotdot,
                "accel": self.accel, "accel_cell": self.accel_cell, "warp_frequency": self.warp_frequency,
                "coherent_duty_cycle": self.coherent_duty_cycle,
                "spin_reference": self.spin_reference,
                "search_frame": self.search_frame, "fold_frame": self.fold_frame,
                "cross_engine_matches": self.cross_engine_matches,
                "candidate_epoch_mjd": self.candidate_epoch_mjd, "fold_epoch_mjd": self.fold_epoch_mjd,
                "ffa_segment": self.ffa_segment, "ffa_segment_config": self.ffa_segment_config,
                "fold_phase_error_bound": self.fold_phase_error_bound,
                "fft_r": self.fft_r, "fft_z": self.fft_z, "fft_w": self.fft_w,
                "frequency_error_bins": self.frequency_error_bins,
                "dm_merge_tolerance_bins": self.dm_merge_tolerance_bins,
                "has_adjacent_dm": self.has_adjacent_dm,
                **({"is_dm_edge": self.is_dm_edge} if self.is_dm_edge is not None else {}),
                "fft_amplitude_snr": self.fft_amplitude_snr,
                "fft_sift_threshold": self.fft_sift_threshold,
                "fft_reference_threshold": self.fft_reference_threshold,
                "fft_trial_ratio": self.fft_trial_ratio,
                "fft_sift_policy": self.fft_sift_policy,
                "spin_precision_source": self.spin_precision_source, "source_binary": self.source_binary,
                "sum_power": self.sum_power, "coh_power": self.coh_power,
                "num_harm": self.num_harm, "dm_hits": self.dm_hits,
                "hits": self.hits, "is_harmonic": self.is_harmonic,
                "harmonic_relation": self.harmonic_relation,
                "source_file": self.source_file, "source_cand_id": self.source_cand_id,
                "source_inf": self.source_inf, "source_dat": self.source_dat,
                "observation_sec": self.observation_sec}


def candidate_from_ffa(record):
    """Convert warp-coordinate frequency to a raw-time phase Taylor expansion."""
    candidate = Candidate(record["dm"], record["period"], record["freq"], record["snr"],
                          source_file=record["source_file"], cand_type="FFA",
                          observation_sec=record["observation_sec"])
    candidate.ffa_segment = record.get("ffa_segment")
    candidate.ffa_segment_config = record.get("ffa_segment_config")
    accel = float(record["accel"])
    duration = candidate.observation_sec
    c = 299792458.0
    if not math.isfinite(accel) or duration <= 0 or abs(accel) * duration >= 2 * c:
        raise ValueError("FFA acceleration requires a finite monotonic warp and positive duration")
    # Raw t = q*u + a*u²/(2c). Differentiate its inverse u(t) at t=0.
    q = 1.0 - accel * duration / (2.0 * c)
    frequency = candidate.freq
    candidate.fold_freq = frequency / q
    candidate.fold_period = 1.0 / candidate.fold_freq
    candidate.fold_fdot = -accel * frequency / (c * q ** 3)
    candidate.fold_fdotdot = 3.0 * (accel / c) ** 2 * frequency / q ** 5
    candidate.fdot = candidate.fold_fdot
    candidate.fdotdot = candidate.fold_fdotdot
    candidate.accel = accel
    candidate.warp_frequency = frequency
    candidate.spin_reference = "raw observation start; search frequency in warped time"
    candidate.spin_precision_source = "warp_inverse_taylor"
    # Taylor's theorem, using the largest fourth derivative across raw [0,T].
    min_jacobian = 1.0 - abs(accel) * duration / (2.0 * c)
    candidate.fold_phase_error_bound = (5.0 / 8.0 * frequency * duration
                                      * abs(accel * duration / c) ** 3 / min_jacobian ** 7)
    if not all(math.isfinite(v) for v in (candidate.fold_freq, candidate.fold_period,
            candidate.fold_fdot, candidate.fold_fdotdot, candidate.fold_phase_error_bound)):
        raise ValueError("FFA folding parameters are not finite")
    candidate.source_dat = str(record["source_file"])
    candidate.source_inf = str(record.get("source_inf", Path(candidate.source_dat).with_suffix(".inf")))
    candidate.hits[0].update(accel=accel, warp_frequency=frequency,
                             source_inf=candidate.source_inf, ffa_segment=candidate.ffa_segment,
                             ffa_segment_config=candidate.ffa_segment_config)
    return candidate

def candidate_from_coherent(record):
    """Convert CoherentSearch detection in warped coordinates to a raw-time phase Taylor expansion."""
    freq = float(record["freq"])
    period = float(record.get("period", 1.0 / freq if freq > 0 else record["period_ms"] / 1000.0))
    snr = float(record["snr"])
    dm = float(record["dm"])
    tobs = float(record["observation_sec"])
    candidate = Candidate(dm, period, freq, snr,
                          sum_power=snr**2, coh_power=snr**2,
                          num_harm=int(record.get("numharm", 1)),
                          cand_id=int(record.get("rank", 0)),
                          source_file=record["source_file"], cand_type="COHERENT",
                          observation_sec=tobs)
    if record.get("ducy") is not None:
        candidate.coherent_duty_cycle = record["ducy"] / 100.0
    accel = float(record.get("accel", 0.0))
    c = 299792458.0
    if not math.isfinite(accel) or tobs <= 0 or abs(accel) * tobs >= 2 * c:
        raise ValueError("CoherentSearch acceleration requires a finite monotonic warp and positive duration")
    q = 1.0 - accel * tobs / (2.0 * c)
    candidate.fold_freq = freq / q
    candidate.fold_period = 1.0 / candidate.fold_freq
    candidate.fold_fdot = -accel * freq / (c * q ** 3)
    candidate.fold_fdotdot = 3.0 * (accel / c) ** 2 * freq / q ** 5
    candidate.fdot = candidate.fold_fdot
    candidate.fdotdot = candidate.fold_fdotdot
    candidate.accel = accel
    candidate.accel_cell = record.get("accel_cell")
    candidate.warp_frequency = freq
    candidate.spin_reference = "raw observation start; search frequency in warped time"
    candidate.spin_precision_source = "warp_inverse_taylor"
    min_jacobian = 1.0 - abs(accel) * tobs / (2.0 * c)
    candidate.fold_phase_error_bound = (5.0 / 8.0 * freq * tobs
                                      * abs(accel * tobs / c) ** 3 / min_jacobian ** 7)
    if not all(math.isfinite(v) for v in (candidate.fold_freq, candidate.fold_period,
            candidate.fold_fdot, candidate.fold_fdotdot, candidate.fold_phase_error_bound)):
        raise ValueError("CoherentSearch folding parameters are not finite")
    candidate.source_dat = str(record["source_file"])
    candidate.source_inf = str(record.get("source_inf", Path(candidate.source_dat).with_suffix(".inf")))
    candidate.hits[0].update(accel=accel, warp_frequency=freq,
                             source_inf=candidate.source_inf)
    if candidate.accel_cell is not None:
        candidate.hits[0]["accel_cell"] = candidate.accel_cell
    return candidate


def read_inf_metadata(path):
    fields = {}
    with open(path, encoding="utf-8") as stream:
        for line in stream:
            if "=" in line:
                key, value = line.rsplit("=", 1)
                fields[key.strip()] = value.strip()
    try:
        n = int(float(fields["Number of bins in the time series"]))
        dt = float(fields["Width of each time series bin (sec)"])
        dm = float(fields["Dispersion measure (cm-3 pc)"])
    except (KeyError, ValueError) as exc:
        raise ValueError(f"Invalid time-series metadata in {path}: {exc}") from exc
    if n <= 0 or not math.isfinite(dt) or dt <= 0 or not math.isfinite(dm) or dm < 0:
        raise ValueError(f"Invalid N/dt/DM in {path}")
    metadata = {"N": n, "dt": dt, "dm": dm, "observation_sec": n * dt}
    if "Epoch of observation (MJD)" in fields:
        metadata["epoch_mjd"] = float(fields["Epoch of observation (MJD)"])
        if not math.isfinite(metadata["epoch_mjd"]):
            raise ValueError(f"Invalid epoch in {path}")
    if "Barycentered?           (1=yes, 0=no)" in fields:
        metadata["barycentric"] = bool(int(fields["Barycentered?           (1=yes, 0=no)"]))
    for key, field in (("fmin_mhz", "Central freq of low channel (Mhz)"),
                       ("channel_width_mhz", "Channel bandwidth (Mhz)"),
                       ("nchans", "Number of channels")):
        if field in fields:
            metadata[key] = float(fields[field])
    return metadata


def extract_dm_from_filename(filename):
    match = re.search(r"_DM([+]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?)", Path(filename).name)
    if not match:
        raise ValueError(f"No DM in candidate filename: {filename}")
    return float(match.group(1))


def parse_presto_number(token):
    # PRESTO's fixed-width uncertainty can be truncated, e.g. 2027220.500(63.
    value = re.sub(r"\([^)]*(?:\)|$)", "", token)
    value = value.replace("x10^", "e").replace("×10^", "e")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"Non-finite PRESTO value: {token}")
    return result


def presto_rounding_step(token):
    value = re.sub(r"\([^)]*(?:\)|$)", "", token)
    value = value.replace("x10^", "e").replace("×10^", "e")
    return float(Decimal(10) ** Decimal(value).as_tuple().exponent)


def presto_coordinate(token, exact=None):
    try:
        rounded = parse_presto_number(token)
    except ValueError:
        # PRESTO's fixed-width table can cut off a scientific exponent.
        if exact is not None and math.isfinite(exact) and re.fullmatch(
                r"[+-]?[0-9.]+\([0-9.]+\)[x×](?:1(?:0(?:\^[+-]?)?)?)?", token):
            return exact
        raise
    if exact is None:
        return rounded
    if not math.isfinite(exact) or abs(exact - rounded) > max(
            .51 * presto_rounding_step(token), abs(exact) * 1e-12):
        raise ValueError("Text/binary PRESTO candidate coordinates disagree")
    return exact


def parse_accel_text_file(filepath, observation_sec=None, dm=None, *, require_inf=False):
    filepath = Path(filepath)
    root = re.sub(r"_ACCEL_\d+(?:_JERK_\d+)?$", "", str(filepath))
    inf_path = Path(root + ".inf")
    if require_inf or inf_path.exists():
        metadata = read_inf_metadata(inf_path)
        dm = metadata["dm"] if dm is None else dm
        observation_sec = metadata["observation_sec"] if observation_sec is None else observation_sec
    if dm is None:
        dm = extract_dm_from_filename(filepath)
    jerk = "_JERK_" in filepath.name
    if jerk and (observation_sec is None or observation_sec <= 0):
        raise ValueError(f"Observation length required to convert FFT w to fddot: {filepath}")
    binary_path = Path(str(filepath) + ".cand")
    binary_records = None
    if binary_path.is_file():
        # presto.h FOURIERPROPS and accelsearch_lib.c write identical ordered fundamentals.
        record = struct.Struct("@dfdfd12f")
        payload = binary_path.read_bytes()
        if record.size != 88 or len(payload) % record.size:
            raise ValueError(f"Invalid native PRESTO fourierprops file: {binary_path}")
        binary_records = list(record.iter_unpack(payload))
    source_inf = str(inf_path) if inf_path.is_file() else ""
    dat_path = Path(root + ".dat")
    source_dat = str(dat_path) if dat_path.is_file() else ""
    cands = []
    with open(filepath, encoding="utf-8", errors="strict") as stream:
        for line_number, line in enumerate(stream, 1):
            if re.match(r"^\s*Cand\s+Harm\s+Sigma", line):
                break
            if not re.match(r"^\s*\d+\s", line):
                continue
            fields = line.split()
            try:
                if len(fields) < (12 if jerk else 11):
                    raise ValueError("missing candidate columns")
                cid = int(fields[0])
                sigma, power, coherent = [parse_presto_number(value) for value in fields[1:4]]
                period = parse_presto_number(fields[5]) * 1e-3
                freq = parse_presto_number(fields[6])
                fdot = parse_presto_number(fields[8])
                if binary_records is not None:
                    if cid != len(cands) + 1 or cid > len(binary_records):
                        raise ValueError("Text/binary PRESTO candidate ordering disagrees")
                    props = binary_records[cid - 1]
                    fft_r = presto_coordinate(fields[7], props[0])
                    fft_z = presto_coordinate(fields[9], props[2])
                    fft_w = presto_coordinate(fields[10], props[4]) if jerk else props[4]
                else:
                    fft_r = presto_coordinate(fields[7])
                    fft_z = presto_coordinate(fields[9])
                    fft_w = presto_coordinate(fields[10]) if jerk else 0.0
                fddot = fft_w / observation_sec ** 3 if jerk else 0.0
                if period <= 0 or freq <= 0:
                    raise ValueError("non-positive period/frequency")
                candidate = Candidate(dm, period, freq, sigma, power, coherent,
                                      int(fields[4]), fdot, fddot, cid, filepath,
                                      observation_sec=observation_sec or 0.0)
                candidate.fft_r, candidate.fft_z, candidate.fft_w = fft_r, fft_z, fft_w
                candidate.spin_precision_source = "presto_fourierprops" if binary_records is not None else "rounded_accel_text"
                candidate.source_binary = str(binary_path) if binary_records is not None else ""
                if binary_records is not None or fft_z != 0 or fft_w != 0:
                    if observation_sec is None or observation_sec <= 0:
                        raise ValueError("Observation length required to convert mean FFT parameters to fold start")
                    # PRESTO prepfold.c: average r,z must be shifted to the observation start.
                    start_z = fft_z - .5 * fft_w
                    start_r = fft_r - .5 * start_z - fft_w / 6.
                    candidate.fold_freq = start_r / observation_sec
                    candidate.fold_fdot = start_z / observation_sec ** 2
                    candidate.fold_fdotdot = fft_w / observation_sec ** 3
                    if candidate.fold_freq <= 0 or not all(math.isfinite(value) for value in
                            (candidate.fold_freq, candidate.fold_fdot, candidate.fold_fdotdot)):
                        raise ValueError("Invalid spin parameters at folding start")
                    candidate.fold_period = 1. / candidate.fold_freq
                candidate.source_inf = source_inf
                candidate.source_dat = source_dat
                cands.append(candidate)
            except (ValueError, IndexError) as exc:
                raise ValueError(f"Malformed ACCEL candidate at {filepath}:{line_number}: {line.strip()}") from exc
    if binary_records is not None and len(binary_records) != len(cands):
        raise ValueError(f"Text/binary PRESTO candidate counts disagree: {filepath}")
    return cands


def effective_search_limits(zmax, wmax=0):
    if zmax < 0 or wmax < 0:
        raise ValueError("zmax/wmax must be non-negative")
    return ((zmax + 1) // 2 * 2, (wmax + 19) // 20 * 20)


def parse_accel_directory(dir_path, zmax=None, wmax=0, dat_files=None, allow_missing=False):
    if zmax is None:
        files = [Path(p) for p in sorted(glob.glob(os.path.join(dir_path, "*_ACCEL_*")))
                 if re.search(r"_ACCEL_\d+(?:_JERK_\d+)?$", p)]
        if dat_files is not None:
            roots = {str(Path(p).with_suffix("")) for p in dat_files}
            files = [p for p in files if re.sub(r"_ACCEL_\d+(?:_JERK_\d+)?$", "", str(p)) in roots]
    else:
        zmax, wmax = effective_search_limits(zmax, wmax)
        suffix = f"_ACCEL_{zmax}" + (f"_JERK_{wmax}" if wmax else "")
        if dat_files is None:
            files = [Path(p) for p in sorted(glob.glob(os.path.join(dir_path, "*" + suffix)))]
        else:
            expected_files = [Path(str(Path(p).with_suffix("")) + suffix) for p in dat_files]
            if not allow_missing:
                missing = [str(p) for p in expected_files if not p.is_file()]
                if missing:
                    raise FileNotFoundError(f"Missing ACCEL products for current manifest: {missing}")
                files = expected_files
            else:
                files = [p for p in expected_files if p.is_file()]
    result = []
    for path in files:
        # With a DAT manifest, the matching INF is required for the scientific DM.
        result.extend(parse_accel_text_file(path, require_inf=dat_files is not None))
    return result


def candidate_tolerance(a, b, observation_sec=None, cluster_bins=1.0, freq_tol_frac=None):
    duration = observation_sec or min(a.observation_sec, b.observation_sec)
    if duration > 0:
        return cluster_bins / duration
    if freq_tol_frac is not None:
        return freq_tol_frac * min(a.freq, b.freq)
    raise ValueError("Observation length is required for candidate clustering")


def coherent_midpoint_frequency(candidate):
    """Exact inverse-warp frequency at the midpoint of raw time.

    u -> t = (1-aT/(2c))*u + a*u**2/(2c); at t=T/2,
    dt/du = sqrt(1+(aT/(2c))**2). Avoid a truncated Taylor shift.
    """
    drift = candidate.accel * candidate.observation_sec / (2 * 299792458.0)
    return candidate.warp_frequency / math.hypot(1., drift)


def candidates_match(a, b, observation_sec, cluster_bins, freq_tol_frac,
                     dm_indices=None, accel_step=None):
    if a.cand_type != b.cand_type:
        return False
    tolerance = candidate_tolerance(a, b, observation_sec, cluster_bins, freq_tol_frac)
    duration = observation_sec or min(a.observation_sec, b.observation_sec)
    if (a.accel_cell is not None and b.accel_cell is not None and a.dm != b.dm):
        # The seed and the new hit must admit a common physical acceleration.
        # Split missing DM trials after clustering; never count gaps as support.
        overlap = max(a.accel_cell[0], b.accel_cell[0]) <= min(a.accel_cell[1], b.accel_cell[1]) + 1e-12
        return (dm_indices is not None and overlap and abs(coherent_midpoint_frequency(a) -
                                coherent_midpoint_frequency(b)) <= tolerance)
    freq_a = a.fold_freq if a.cand_type in ("FFA", "COHERENT") else a.freq
    freq_b = b.fold_freq if b.cand_type in ("FFA", "COHERENT") else b.freq
    if max(abs(freq_a - freq_b), abs(a.fdot - b.fdot) * duration,
           abs(a.fdotdot - b.fdotdot) * duration ** 2) <= tolerance:
        return True
    # Across adjacent DM trials a warp search can pick the neighbouring acceleration
    # grid point. Compare frequency at mid-observation to remove the associated
    # shift in start frequency. Keep the original resolution for same-DM peaks.
    if (accel_step is not None and dm_indices is not None and a.accel is not None
            and b.accel is not None and abs(dm_indices[a.dm] - dm_indices[b.dm]) == 1
            and abs(a.accel - b.accel) <= accel_step * (1 + 1e-9)):
        midpoint = duration / 2
        mid_a = freq_a + a.fdot * midpoint + .5 * a.fdotdot * midpoint**2
        mid_b = freq_b + b.fdot * midpoint + .5 * b.fdotdot * midpoint**2
        return abs(mid_a - mid_b) <= tolerance
    return False


# Ratios of two harmonics of a common fundamental, including 6/5 and 8/3.
HARMONIC_RATIOS = tuple((n, d) for n in range(1, 17) for d in range(1, 17)
                        if n != d and math.gcd(n, d) == 1)
HARMONIC_SCALES = sorted(n / d for n, d in HARMONIC_RATIOS)
# Cross-engine coincidences use integer multiples and their reciprocals.
CROSS_ENGINE_SCALES = sorted([1.] + [scale for n in range(2, 17) for scale in (n, 1/n)])


def dm_trial_indices(dm_grid, cands):
    if dm_grid is None:
        return None
    values = list(dm_grid)
    if len(set(values)) != len(values) or any(not math.isfinite(x) or x < 0 for x in values):
        raise ValueError("DM grid must contain unique finite non-negative trials")
    indices = {dm: i for i, dm in enumerate(sorted(values))}
    if any(hit["dm"] not in indices for c in cands for hit in c.hits):
        raise ValueError("Candidate DM hit is missing from the full trial grid")
    return indices


def coherent_dm_core(candidate, dm_indices):
    """Contiguous DM support within 10% of the score at the candidate's peak trial."""
    peak = dm_indices[candidate.dm]
    threshold = .9 * max(hit["score"] for hit in candidate.hits if hit["dm"] == candidate.dm)
    above_cut = {dm_indices[hit["dm"]] for hit in candidate.hits if hit["score"] >= threshold}
    low = high = peak
    while low - 1 in above_cut:
        low -= 1
    while high + 1 in above_cut:
        high += 1
    return low, high


def nearby_dm_hits(cand, parent, dm_indices, steps):
    cand_dms = {hit["dm"] for hit in cand.hits}
    parent_dms = {hit["dm"] for hit in parent.hits}
    if cand_dms & parent_dms:
        return True
    if dm_indices is None:
        return False
    parent_trials = {dm_indices[dm] for dm in parent_dms}
    return any(dm_indices[dm] + offset in parent_trials for dm in cand_dms
               for offset in range(-steps, steps + 1))


def harmonic_matches(cand, parent, observation_sec, cluster_bins, freq_tol_frac,
                     dm_indices=None, harmonic_dm_steps=1, cross_engine=False, same_spin_only=False):
    same_engine = parent.cand_type == cand.cand_type
    if cross_engine:
        if (same_engine or parent.search_frame != cand.search_frame
                or parent.candidate_epoch_mjd != cand.candidate_epoch_mjd):
            return False
    elif not same_engine or parent.sigma < cand.sigma:
        return False
    coherent = "COHERENT" in (cand.cand_type, parent.cand_type)
    if not coherent and not nearby_dm_hits(cand, parent, dm_indices, harmonic_dm_steps):
        return False
    duration = observation_sec or min(cand.observation_sec, parent.observation_sec)
    bins = min(.25, cluster_bins) if coherent else cluster_bins
    tolerance = candidate_tolerance(cand, parent, observation_sec, bins, freq_tol_frac)
    freq_cand = cand.fold_freq if cand.cand_type in ("FFA", "COHERENT") else cand.freq
    freq_parent = parent.fold_freq if parent.cand_type in ("FFA", "COHERENT") else parent.freq
    fd_cand, fd_parent = cand.fdot, parent.fdot
    fdd_cand, fdd_parent = cand.fdotdot, parent.fdotdot
    scales = HARMONIC_SCALES
    if cross_engine:
        freq_cand, freq_parent = cand.fold_freq, parent.fold_freq
        fd_cand, fd_parent = cand.fold_fdot, parent.fold_fdot
        fdd_cand, fdd_parent = cand.fold_fdotdot, parent.fold_fdotdot
        scales = (1.,) if same_spin_only else CROSS_ENGINE_SCALES
    # Search only nearby ratios, then apply the exact forward tolerance check.
    # One guard ratio on either side covers inverse-bound floating-point rounding.
    begin = max(0, bisect_left(scales, (freq_cand - tolerance) / freq_parent) - 1)
    end = bisect_right(scales, (freq_cand + tolerance) / freq_parent) + 1
    spin_match = any(max(abs(freq_cand - scale * freq_parent),
                         abs(fd_cand - scale * fd_parent) * duration,
                         abs(fdd_cand - scale * fdd_parent) * duration ** 2)
                     <= tolerance * (min(1., scale) if coherent else 1.)
                     for scale in scales[begin:end])
    if not spin_match:
        return False
    if not coherent:
        return True
    if dm_indices is None:
        return cand.dm == parent.dm
    if same_spin_only:
        return abs(dm_indices[cand.dm] - dm_indices[parent.dm]) <= harmonic_dm_steps
    low, high = coherent_dm_core(cand, dm_indices)
    parent_low, parent_high = coherent_dm_core(parent, dm_indices)
    return max(low, parent_low) - min(high, parent_high) <= harmonic_dm_steps


def period_sigma_threshold(period, sigmas, edges=(.1, 1.)):
    """Use the higher period band for candidates on a boundary."""
    return sigmas[bisect_right(edges, period)]


def split_dm_trial_groups(cands, dm_indices):
    """Split a near-frequency group of raw candidates at missing DM trials."""
    trials = sorted({dm_indices[cand.dm] for cand in cands})
    starts = [trial for prev, trial in zip(trials, trials[1:]) if trial > prev + 1]
    groups = {}
    for cand in cands:
        group = bisect_right(starts, dm_indices[cand.dm])
        groups.setdefault(group, []).append(cand)
    return groups.values()


def sift_candidates(cands, min_sigma=4.0, period_min=0.0005, period_max=20.0,
                    freq_tol_frac=None, min_dm_hits=1, remove_harmonics=True,
                    observation_sec=None, cluster_bins=1.0, dm_grid=None, harmonic_dm_steps=1, accel_step=None,
                    period_sigmas=None, *, split_dm_gaps=False, period_sigma_edges=(.1, 1.),
                    single_dm_period_sigmas=None, representative_filter=None):
    if min_dm_hits < 1 or cluster_bins <= 0:
        raise ValueError("min_dm_hits and cluster_bins must be positive")
    if not isinstance(harmonic_dm_steps, int) or harmonic_dm_steps < 0:
        raise ValueError("Harmonic DM steps must be a non-negative integer")
    dm_indices = dm_trial_indices(dm_grid, cands)
    filtered = []
    for candidate in cands:
        threshold = (min_sigma if period_sigmas is None else
                     period_sigma_threshold(candidate.period, period_sigmas, period_sigma_edges))
        if candidate.sigma >= threshold and period_min <= candidate.period <= period_max:
            filtered.append(copy.copy(candidate))
    # Candidate fields are immutable scalars; only the flat hit dictionaries need ownership.
    for candidate in filtered:
        candidate.hits = [hit.copy() for hit in candidate.hits]
    filtered.sort(key=lambda c: (c.cand_type, -c.sigma))
    clusters = []
    frequency_buckets = {}
    bucket_width = cluster_bins / observation_sec if observation_sec else None
    for cand in filtered:
        indices = range(len(clusters))
        adaptive = cand.accel_cell is not None
        use_buckets = bucket_width is not None and (adaptive or accel_step is None)
        if use_buckets:
            frequency = (coherent_midpoint_frequency(cand) if adaptive else
                         cand.fold_freq if cand.cand_type in ("FFA", "COHERENT") else cand.freq)
            bucket = math.floor(frequency / bucket_width)
            # Include the strict same-DM spin check as well as the midpoint
            # comparison. Two bins cover its start-frequency/derivative shift.
            radius = 2 if adaptive else 1
            indices = sorted(index for nearby in range(bucket - radius, bucket + radius + 1)
                             for index in frequency_buckets.get((cand.cand_type, nearby), ()))
        cluster = next((clusters[i] for i in indices if candidates_match(
            cand, clusters[i][0], observation_sec, cluster_bins, freq_tol_frac, dm_indices, accel_step)), None)
        if cluster is None:
            if use_buckets:
                frequency_buckets.setdefault((cand.cand_type, bucket), []).append(len(clusters))
            clusters.append([cand])
        else:
            cluster.append(cand)

    representatives = set()
    for cluster in clusters:
        adaptive = cluster[0].accel_cell is not None
        groups = split_dm_trial_groups(cluster, dm_indices) if split_dm_gaps or (adaptive and dm_indices is not None) else (cluster,)
        for master, *members in groups:
            master.hits.extend(hit for cand in members for hit in cand.hits)
            representatives.add(master)
    clustered = [c for c in filtered if c in representatives and c.dm_hits >= min_dm_hits]
    if single_dm_period_sigmas is not None:
        # Measure support on the low-threshold DM groups. Discard isolated
        # peaks before they can suppress another candidate as a harmonic.
        clustered = [c for c in clustered
                     if c.dm_hits > 1 or c.sigma >= period_sigma_threshold(
                         c.period, single_dm_period_sigmas, period_sigma_edges)]
    if representative_filter is not None:
        clustered = [c for c in clustered if representative_filter(c)]
    if remove_harmonics:
        kept = []
        for cand in clustered:
            if not any(harmonic_matches(cand, parent, observation_sec, cluster_bins, freq_tol_frac,
                                        dm_indices, harmonic_dm_steps)
                       for parent in kept):
                kept.append(cand)
        clustered = kept
    for index, cand in enumerate(clustered, 1):
        cand.cand_id = index
    return clustered


def merge_search_candidates(cands, observation_sec, dm_grid, *, same_spin_only=False,
                            keep_candidate_ids=False):
    """Reconcile engines, preferring FFA except for the FFT-primary supplement."""
    if len({cand.cand_type for cand in cands}) < 2:
        return list(cands)
    indices = dm_trial_indices(dm_grid, cands)
    kept = {}
    by_type = {}
    # FFA is already eligible for raw folding. Scores from different engines
    # are not comparable, so prefer that route for a confirmed coincidence.
    preferred = "FFT" if same_spin_only else "FFA"
    for cand in sorted(cands, key=lambda c: c.cand_type != preferred):
        others = (parent for kind, group in by_type.items()
                  if kind != cand.cand_type for parent in group)
        match = next((parent for parent in others if harmonic_matches(
            cand, parent, observation_sec, 1., None, indices, cross_engine=True,
            same_spin_only=same_spin_only)), None)
        if match is None:
            representative = cand if keep_candidate_ids else copy.copy(cand)
            if not keep_candidate_ids:
                representative.cross_engine_matches = list(cand.cross_engine_matches)
            kept[id(cand)] = representative
            by_type.setdefault(cand.cand_type, []).append(representative)
        else:
            match.cross_engine_matches.append(cand.to_dict())
    selected = [kept[id(cand)] for cand in cands if id(cand) in kept]
    if not keep_candidate_ids:
        for index, cand in enumerate(selected, 1):
            cand.cand_id = index
    if len(selected) < len(cands):
        label = "coincidences at matching period and peak DM" if same_spin_only else "duplicates or harmonics"
        print(f"[SIFT] Merged {len(cands) - len(selected)} cross-engine {label}")
    return selected


def candidate_budget(cands, maximum):
    """Use per-method input rank and alternate methods when a total cap applies."""
    if maximum < 0:
        raise ValueError("Maximum candidate count must be non-negative")
    if not maximum or len(cands) <= maximum:
        return list(cands)
    groups = {}
    for cand in cands:
        groups.setdefault(cand.cand_type, []).append(cand)
    selected = []
    for position in range(max(map(len, groups.values()))):
        for group in groups.values():
            if position < len(group):
                selected.append(group[position])
                if len(selected) == maximum:
                    return selected
    return selected


def limit_candidates(cands, maximum):
    """Round-robin method quotas avoid comparing FFT sigma against FFA S/N."""
    if maximum < 0:
        raise ValueError("Maximum candidate count must be non-negative")
    maximum = maximum or len(cands)
    groups = {kind: sorted([c for c in cands if c.cand_type == kind], key=lambda c: c.sigma, reverse=True)
              for kind in sorted({c.cand_type for c in cands}, key=lambda kind: (kind != "FFT", kind))}
    selected = []
    while len(selected) < maximum and any(groups.values()):
        for group in groups.values():
            if group and len(selected) < maximum:
                selected.append(group.pop(0))
    for index, cand in enumerate(selected, 1):
        cand.cand_id = index
    return selected


def limit_ffa_candidates(cands, maximum):
    """Cap only sifted FFA candidates, sharing slots across period octaves."""
    if maximum < 0:
        raise ValueError("FFA candidate limit must be non-negative")
    ffa = [c for c in cands if c.cand_type == "FFA"]
    if not maximum or len(ffa) <= maximum:
        return limit_candidates(cands, 0)
    groups = {}
    for cand in sorted(ffa, key=lambda c: c.sigma, reverse=True):
        octave = math.floor(math.log2(cand.period))
        groups.setdefault(octave, []).append(cand)
    # Start with the strongest octave; then visit every occupied octave in turn.
    chosen = []
    positions = {octave: 0 for octave in groups}
    while len(chosen) < maximum:
        for octave, group in groups.items():
            position = positions[octave]
            if position < len(group) and len(chosen) < maximum:
                chosen.append(group[position])
                positions[octave] += 1
    print(f"[SIFT] FFA budget: {len(ffa)} -> {len(chosen)} candidates "
          f"across {len(groups)} period octaves; other methods uncapped")
    return limit_candidates([c for c in cands if c.cand_type != "FFA"] + chosen, 0)


def save_candidates(cands, out_txt_path, out_json_path=None, dm_decimals=None):
    Path(out_txt_path).parent.mkdir(parents=True, exist_ok=True)
    with open(out_txt_path, "w", encoding="utf-8") as stream:
        stream.write("# DM(pc/cm^3) Period(s) fdot(Hz/s) fdotdot(Hz/s^2) # Spin epoch: observation start; ID Type Metric Score DMHits\n")
        for c in cands:
            dm_text = f"{c.dm:.17g}" if dm_decimals is None else f"{c.dm:.{dm_decimals}f}"
            stream.write(f"{dm_text} {c.fold_period:.17g} {c.fold_fdot:.17g} {c.fold_fdotdot:.17g} "
                         f"# ID={c.cand_id} Type={c.cand_type} Metric={c.metric} Score={c.sigma:.9g} DMHits={c.dm_hits}\n")
    if out_json_path:
        Path(out_json_path).write_text(json.dumps({"total_candidates": len(cands), "candidates": [c.to_dict() for c in cands]}, indent=2), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--accel-dir", required=True)
    parser.add_argument("--zmax", type=int)
    parser.add_argument("--wmax", type=int, default=0)
    parser.add_argument("--min-sigma", type=float, default=4.0)
    parser.add_argument("--pmin", type=float, default=0.0005)
    parser.add_argument("--pmax", type=float, default=20.0)
    parser.add_argument("--min-dm-hits", type=int, default=1)
    parser.add_argument("--tobs", type=float)
    parser.add_argument("--out", default="candidates.txt")
    parser.add_argument("--json", default="candidates.json")
    args = parser.parse_args()
    raw = parse_accel_directory(args.accel_dir, args.zmax, args.wmax)
    sifted = sift_candidates(raw, args.min_sigma, args.pmin, args.pmax,
                             min_dm_hits=args.min_dm_hits, observation_sec=args.tobs)
    save_candidates(sifted, args.out, args.json)
    print(f"Parsed {len(raw)} records; retained {len(sifted)} candidates")
