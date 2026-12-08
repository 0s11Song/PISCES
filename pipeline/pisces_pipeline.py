#!/usr/bin/env python3
"""
pisces_pipeline.py -- PISCES (Pulsar Integrated Search and Candidate Extraction System)

An end-to-end high-performance pulsar search pipeline:
Raw Data -> DM Planning -> GPU Zero-DM & IQRM -> GPU Dedispersion ->
GPU Accelsearch / Warp-FFA -> Candidate Sifting -> GPU Candidate Folding & Diagnostic Plotting.
"""

import os
import sys
import time
import argparse
import subprocess
import math
import json
import shutil
import re
import struct
import tempfile
import shlex
import signal
import zlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from multi_gpu import parse_devices, run_coherent_shards, run_accel_shards, run_fold_shards
from presto_singlepulse_list import run_presto_singlepulse_list, add_singlepulse_options

# Add current pipeline dir to path
PIPELINE_DIR = os.path.dirname(os.path.abspath(__file__))
PISCES_HOME = os.path.dirname(PIPELINE_DIR)
DEFAULT_PRESTO = str(Path(PISCES_HOME) / "dependencies/PrestoZL")
DEFAULT_MULTI_DIR = str(Path(os.environ.get("PRESTO", DEFAULT_PRESTO)) / "docker_code/Multi")
sys.path.insert(0, PIPELINE_DIR)

from sifter import (
    parse_accel_directory,
    sift_candidates,
    save_candidates,
    Candidate,
    candidate_from_ffa,
    candidate_budget,
    merge_search_candidates,
    limit_ffa_candidates,
    read_inf_metadata,
    effective_search_limits
)
from gulp_fft_sifting import sift_fft_candidates
from crafts_screening import (
    CRAFTS_COH_DUPLICATE_BINS, is_raw_forward_fold, keep_best_long_period_plots,
    report_period_counts, screen_final_profiles, sift_coherent_candidates,
)
from ffa_search import run_gpu_ffa, HAVE_WARP_GFFA
from ffa_config import add_ffa_config_option, configure_ffa, ffa_search_options
from coherent_acceleration import add_coherent_accel_options, resolve_coherent_accel_options, coherent_accel_options
from archive_fold import add_archive_options, validate_archive_options, fold_archive_candidates, read_zap_channels
from psrfits import psrfits_subint
from memory_cache import (add_memory_options, prepare_memory_cache, publish_memory_cache,
                          release_native_cache, cache_process_options)

DEFAULT_MULTI_CHUNK_SIZE = 768
CRAFTS_COH_MIN_PERIOD = .08
CRAFTS_ACCEL_MAX_PERIOD = .1
CRAFTS_COH_PERIOD_EDGES = (.01, .1)


def banner():
    print(r"""
========================================================================
    ____  ____ _____  ______ _____ _____ 
   / __ \/  _// ___/ / ____// ____// ___/ 
  / /_/ // /  \__ \ / /    / __/   \__ \  
 / ____// /  ___/ // /___ / /___  ___/ /  
/_/   /___/ /____/ \____//_____/ /____/   
  Pulsar Integrated Search & Candidate Extraction System (GPU accelerated)
========================================================================
""")


def run_command(cmd, desc="", extra_env=None):
    print(f"\n[PIPELINE] >>> Running {desc}:")
    print(f"  Command: {' '.join(cmd) if isinstance(cmd, list) else cmd}\n")
    t0 = time.time()

    env = os.environ.copy()
    env["PISCES_HOME"] = PISCES_HOME
    env.setdefault("PRESTO", DEFAULT_PRESTO)
    env["LD_LIBRARY_PATH"] = f"{PISCES_HOME}/lib:{env.get('LD_LIBRARY_PATH', '')}"
    env["PATH"] = f"{PISCES_HOME}/bin:{env['PRESTO']}/bin:{env.get('PATH', '')}"

    if extra_env:
        env.update(extra_env)
    ret = subprocess.run(cmd, check=False, env=env, **cache_process_options(cmd))
    elapsed = time.time() - t0

    if ret.returncode != 0:
        print(f"[PIPELINE] Error: {desc} failed with exit code {ret.returncode} ({elapsed:.2f} s)")
        raise RuntimeError(f"{desc} failed with exit code {ret.returncode}")

    print(f"[PIPELINE] <<< Finished {desc} successfully in {elapsed:.2f} s")
    return elapsed


def read_dat_manifest(path, *, include_metadata=False):
    files = [Path(line.strip()).resolve() for line in Path(path).read_text().splitlines() if line.strip()]
    if not files or len(files) != len(set(files)):
        raise ValueError("DAT manifest must contain unique current-run files")
    metadata = []
    for dat in files:
        inf = read_inf_metadata(dat.with_suffix(".inf"))
        if dat.stat().st_size != inf["N"] * 4:
            raise ValueError(f"DAT size disagrees with INF: {dat}")
        metadata.append(inf)
    if any(info["N"] != metadata[0]["N"] or info["dt"] != metadata[0]["dt"] for info in metadata):
        raise ValueError("Current DM series have inconsistent time grids")
    observation_sec = metadata[0]["observation_sec"]
    if include_metadata:
        return files, observation_sec, dict(zip(files, metadata))
    return files, observation_sec


def validate_dedispersion_mode(outdir, inverse, iqrm_edge=False):
    path = Path(outdir, "dedispersion_mode.json")
    if not path.exists():
        if inverse:
            raise ValueError("Inverse DAT provenance is missing; rerun dedispersion in a fresh outdir")
        if iqrm_edge:
            raise ValueError("IQRM edge-detector provenance is missing; rerun dedispersion in a fresh outdir")
        print("[PIPELINE] Legacy DAT manifest has no direction metadata; assuming forward dedispersion")
        return
    config = json.loads(path.read_text())
    if config.get("invDM") is not inverse:
        raise ValueError("DAT dedispersion direction disagrees with --invDM")
    if config.get("iqrm_edge", False) is not iqrm_edge:
        raise ValueError("DAT IQRM edge-detector setting disagrees with --iqrm-edge")


def dm_grid_options(args):
    if args.dmlist:
        return ["--dmlist", str(args.dmlist)]
    if args.ddm > 0:
        return ["--ddm", str(args.ddm)]
    # Reuse the CRAFTS grid for ordinary searches as well as standalone CRAFTS COH.
    if not getattr(args, "crafts", False) or args.engine in ("coh", "singlepulse"):
        return ["--crafts-dm-grid"]
    return []


def convert_topocentric_zaplist(path, outdir, frame):
    """Convert both edges of each birdie band using the actual DAT time stretch."""
    original_samples = frame["input_samples"]
    resampled_samples = frame["output_samples"] - frame["alignment_padding"]
    scale = original_samples / resampled_samples
    target = Path(outdir, "search_bary.zaplist")
    lines = [f"# Source: {Path(path).resolve()}", f"# topo-to-bary frequency scale: {scale:.17g}"]
    for number, line in enumerate(Path(path).read_text().splitlines(), 1):
        fields = line.split("#", 1)[0].split()
        if not fields:
            continue
        if len(fields) != 2:
            raise ValueError(f"Invalid zaplist row {number}: {path}")
        center, width = map(float, fields)
        if not (math.isfinite(center) and math.isfinite(width) and center >= 0 and width > 0):
            raise ValueError(f"Invalid zaplist band at row {number}: {path}")
        lines.append(f"{center * scale:.12f} {width * scale:.12f}")
    target.write_text("\n".join(lines) + "\n")
    print(f"[PIPELINE] Topocentric zaplist -> barycentric: {path} -> {target}; "
          f"frequency scale={scale:.12f}; bands={len(lines) - 2}")
    return str(target.resolve())


def prepare_search_outputs(args, outdir, base):
    """Resolve the actual search frame and the generated persistent channel mask."""
    path = Path(outdir, "dedispersion_frame.json")
    expected = "bary" if getattr(args, "bary", False) else "topo"
    if path.is_file():
        metadata = json.loads(path.read_text())
        if metadata.get("frame") != expected:
            raise ValueError("Existing DAT time frame disagrees with --bary; rerun dedispersion")
        if expected == "bary" and (not metadata.get("applied") or
                metadata.get("method") != "presto-erfa-insert-delete-v1"):
            raise ValueError("DAT lacks verified barycentric resampling; rerun dedispersion")
    elif expected == "bary":
        raise ValueError("Barycentric DAT provenance is missing; rerun dedispersion in a fresh outdir")
    generated = Path(outdir, base + "_zap.chans")
    if generated.is_file():
        channels = set()
        for mask in (getattr(args, "zap", ""), str(generated)):
            if mask:
                channels.update(read_zap_channels(mask))
        generated.write_text(",".join(map(str, sorted(channels))) + "\n")
        args.zap = str(generated.resolve())
    args.search_frame = expected
    if (expected == "bary" and getattr(args, "zaplist_frame", "search") == "topo"
            and getattr(args, "zaplist", "")):
        args.zaplist_source = str(Path(args.zaplist).resolve())
        args.zaplist = convert_topocentric_zaplist(args.zaplist_source, outdir, metadata)
    Path(outdir, "run_config.json").write_text(json.dumps(vars(args), indent=2), encoding="utf-8")


def record_candidate_frames(args, candidates):
    frame = "bary" if getattr(args, "bary", False) else "topo"
    for candidate in candidates:
        candidate.search_frame = frame
        candidate.fold_frame = frame
        inf = Path(candidate.source_inf) if candidate.source_inf else None
        if inf is not None and inf.is_file():
            candidate.candidate_epoch_mjd = read_inf_metadata(inf).get("epoch_mjd")


def raw_fold_spin(cand, observation_sec, bary_epoch_mjd=None):
    """Translate the search-DAT spin epoch to the raw observation's fold epoch."""
    frequency, fdot, fddot = derive_t0_spin(cand, observation_sec)
    if bary_epoch_mjd is not None:
        if cand.candidate_epoch_mjd is None:
            raise ValueError("Barycentric candidate is missing its source DAT epoch")
        offset = (bary_epoch_mjd - cand.candidate_epoch_mjd) * 86400.0
        frequency += fdot * offset + 0.5 * fddot * offset * offset
        fdot += fddot * offset
        cand.fold_epoch_mjd = bary_epoch_mjd
    else:
        cand.fold_epoch_mjd = cand.candidate_epoch_mjd
    if frequency <= 0 or not all(math.isfinite(value) for value in (frequency, fdot, fddot)):
        raise ValueError("Invalid spin parameters at raw fold epoch")
    return frequency, fdot, fddot


def selected_cuda_device(device):
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    if visible is None:
        return str(device)
    devices = [value.strip() for value in visible.split(",") if value.strip()]
    if device >= len(devices):
        raise ValueError(f"--device {device} is outside CUDA_VISIBLE_DEVICES={visible}")
    return devices[device]


def read_filterbank_metadata(path):
    strings = {"rawdatafile", "source_name", "pisces_telescope", "pisces_ra", "pisces_dec", "pisces_nsamples"}
    integers = {"machine_id", "telescope_id", "data_type", "nchans", "nbits", "nifs",
                "nsamples", "barycentric", "pulsarcentric", "nbeams", "ibeam"}
    doubles = {"fch1", "foff", "tstart", "tsamp", "src_raj", "src_dej", "refdm", "period",
               "az_start", "za_start"}
    with open(path, "rb") as stream:
        def read_string():
            size = struct.unpack("<i", stream.read(4))[0]
            if not 0 <= size <= 65536:
                raise ValueError("Invalid filterbank header string")
            data = stream.read(size)
            if len(data) != size:
                raise ValueError("Truncated filterbank header")
            return data.decode("utf-8")

        if read_string() != "HEADER_START":
            raise ValueError("Missing filterbank header")
        # The native SIGPROC parser defaults to one IF and 8-bit samples.
        metadata = {"nifs": 1, "nbits": 8}
        while stream.tell() < 1024 * 1024:
            key = read_string()
            if key == "HEADER_END":
                metadata["header_bytes"] = stream.tell()
                # Match PRESTO and the native PISCES reader: the legacy nsamples
                # field may refer to only the first block of an appended file.
                if metadata.get("rawdatafile") != "PISCES_STOKES_CACHE_V1":
                    spectrum_bits = metadata["nchans"] * metadata["nifs"] * metadata["nbits"]
                    payload_bytes = os.fstat(stream.fileno()).st_size - metadata["header_bytes"]
                    if spectrum_bits <= 0 or spectrum_bits % 8 or payload_bytes < 0:
                        raise ValueError("Invalid SIGPROC spectrum dimensions")
                    metadata["nsamples"] = payload_bytes // (spectrum_bits // 8)
                return metadata
            if key in strings:
                metadata[key] = read_string()
            elif key in integers:
                metadata[key] = struct.unpack("<i", stream.read(4))[0]
            elif key in doubles:
                metadata[key] = struct.unpack("<d", stream.read(8))[0]
            elif key == "signed":
                metadata[key] = struct.unpack("b", stream.read(1))[0]
            else:
                raise ValueError(f"Unknown filterbank header key: {key}")
    raise ValueError("Filterbank header is too large")


def prepare_pipeline_cache(args, input_path, dedisp_cmd, outdir, timing_report):
    return prepare_memory_cache(args, input_path, dedisp_cmd, outdir, timing_report,
                                read_filterbank_metadata)


def parse_time_window(value):
    try:
        first, last = map(float, value.split(":"))
    except (ValueError, TypeError):
        raise argparse.ArgumentTypeError("--T expects start:end fractions") from None
    if not (0 <= first < last <= 1):
        raise argparse.ArgumentTypeError("--T requires 0 <= start < end <= 1")
    return f"{first:.17g}:{last:.17g}"


def parse_sub_window(value):
    match = re.fullmatch(r"(\d+):(\d+)/(\d+)", value)
    if match is None:
        raise argparse.ArgumentTypeError("--Sub expects first:last/count, e.g. 1:1/9")
    first, last, count = map(int, match.groups())
    if not 1 <= first <= last <= count:
        raise argparse.ArgumentTypeError("--Sub requires 1 <= first <= last <= count")
    return f"{first}:{last}/{count}"


def plan_sub_window(path, selection, downsample=1):
    """Partition PSRFITS rows; retain identical raw samples in both native readers."""
    from astropy.io import fits
    first, last, count = map(int, re.split(r"[:/]", parse_sub_window(selection)))
    with fits.open(path, memmap=True) as hdus:
        primary = hdus[0].header
        subint = psrfits_subint(hdus)
        header = subint.header
        rows, nsblk = int(header["NAXIS2"]), int(header["NSBLK"])
        tsamp = float(header["TBIN"])
        epoch = primary["STT_IMJD"] + (primary["STT_SMJD"] + primary["STT_OFFS"]) / 86400.
        if rows > 0 and "OFFS_SUB" in subint.columns.names:
            epoch += (float(subint.data["OFFS_SUB"][0]) - nsblk * tsamp / 2) / 86400.
        del subint.columns
    if rows <= 0 or nsblk <= 0 or not math.isfinite(tsamp) or tsamp <= 0:
        raise ValueError("--Sub requires positive PSRFITS row count, NSBLK and TBIN")
    if count > rows:
        raise ValueError("--Sub count exceeds SUBINT rows; some segments would be empty")
    start_row, stop_row = rows * (first - 1) // count, rows * last // count
    start, stop, total = start_row * nsblk, stop_row * nsblk, rows * nsblk
    if downsample <= 0 or start % downsample or (stop - start) % (2 * downsample):
        raise ValueError("--Sub requires aligned downsampling and an even DAT length; change --sumNsamp or segment selection")
    # --T uses floor(start*N), ceil(stop*N). Ratios must round to these exact samples.
    left, right = start / total, stop / total
    if math.floor(total * left) != start:
        left = math.nextafter(left, 1.0)
    if math.ceil(total * right) != stop:
        right = math.nextafter(right, 0.0)
    if math.floor(total * left) != start or math.ceil(total * right) != stop:
        raise ValueError("Cannot represent --Sub boundaries exactly with native --T fractions")
    return {"selection": selection, "total_rows": rows, "nsblk": nsblk, "tsamp": tsamp,
            "start_row": start_row, "stop_row": stop_row,
            "start_sample": start, "stop_sample": stop,
            "topo_epoch_mjd": epoch + start * tsamp / 86400.,
            "search_input_samples": (stop - start) // downsample,
            "time_window": f"{left:.17g}:{right:.17g}",
            "dspsr_start_seconds": start * tsamp,
            "dspsr_duration_seconds": (stop - start) * tsamp}


def prepare_sub_window(parser, args, input_path):
    if not args.sub_window:
        return None
    if Path(input_path).suffix.lower() not in (".fits", ".fit", ".sf"):
        parser.error("--Sub requires PSRFITS input with a SUBINT table")
    if args.num_gulps:
        parser.error("--Sub cannot be combined with --num-gulps; use complete row-aligned segments")
    try:
        plan = plan_sub_window(input_path, args.sub_window, args.sumNsamp)
    except (OSError, ValueError, KeyError, ImportError) as exc:
        parser.error(str(exc))
    args.time_window = plan["time_window"]
    return plan


def validate_sub_search(plan, outdir):
    frame = json.loads(Path(outdir, "dedispersion_frame.json").read_text())
    if (frame["input_samples"] != plan["search_input_samples"] or
            not math.isclose(frame["topo_epoch_mjd"], plan["topo_epoch_mjd"], rel_tol=0, abs_tol=1e-10)):
        raise ValueError("Search DAT input span differs from --Sub / DSPSR; rerun in a fresh outdir")


def write_dspsr_command(args, input_path, outdir, base, plan):
    """Write a command accepting an existing, correctly referenced barycentric par."""
    command = ["dspsr", "-cuda", str(args.device), "-A", "-L", "10", "-y", "-Lmin", "0", "-b", str(args.nbin or 256),
               "-E", "candidate.par", "-O", str(Path(outdir, base + "_dspsr")),
               "-S", format(plan["dspsr_start_seconds"], ".17g"),
               "-T", format(plan["dspsr_duration_seconds"], ".17g"), input_path]
    plan = dict(plan, input_file=input_path, dspsr_command=command)
    Path(outdir, "sub_window.json").write_text(json.dumps(plan, indent=2) + "\n")
    rendered = shlex.join(command)
    par_index = command.index("-E")
    script_command = shlex.join(command[:par_index])
    script_command += ' -E "$par_file" ' + shlex.join(command[par_index + 2:])
    script = ('#!/usr/bin/env bash\nset -e\n'
              'par_file=${1:?Usage: bash dspsr_fold.sh /path/to/candidate.par}\n'
              '# Keep the par spin reference epoch; -S selects the raw data window.\n'
              + script_command + "\n")
    Path(outdir, "dspsr_fold.sh").write_text(script)
    print(f"[PIPELINE] --Sub {plan['selection']}: SUBINT rows [{plan['start_row']}, {plan['stop_row']}), "
          f"raw samples [{plan['start_sample']}, {plan['stop_sample']})")
    print(f"[PIPELINE] DSPSR command (replace candidate.par with your ephemeris):\n  {rendered}")
    print(f"[PIPELINE] Saved {Path(outdir, 'dspsr_fold.sh')}; pass the par as its first argument")


def validate_reused_window(parser, args, outdir):
    previous = Path(outdir, "run_config.json")
    if not args.skip_dedisp:
        return
    if Path(outdir, "datfiles.txt").is_file():
        frame_path = Path(outdir, "dedispersion_frame.json")
        frame = json.loads(frame_path.read_text()) if frame_path.exists() else {}
        integrated = frame.get("sp_scrunch")
        factors = [integrated["time_factor"], integrated["channel_factor"]] if integrated else None
        requested = getattr(args, "sp_scrunch", None)
        if requested and requested != factors:
            parser.error("Existing DAT integration differs from --sp-scrunch")
        if factors and not getattr(args, "sp_only", False):
            parser.error("Existing DAT used --sp-scrunch; reuse with --sp-only")
        if factors:
            args.sp_scrunch = factors
    if previous.is_file():
        config = json.loads(previous.read_text())
        if (parse_time_window(config.get("time_window", "0:1")) != args.time_window
                or config.get("sumNsamp", 1) != args.sumNsamp):
            parser.error("Existing DAT time window/downsampling differs; use a new --outdir")
    elif args.time_window != "0:1":
        parser.error("Cannot verify --T for existing DAT without run_config.json; rerun dedispersion")


def stokes_cache_metadata(path, gulp, num_gulps, downsample=1, time_window="0:1"):
    path = Path(path)
    if path.suffix.lower() in (".fits", ".fit", ".sf"):
        from astropy.io import fits
        with fits.open(path, memmap=True) as hdus:
            primary = hdus[0].header
            subint = psrfits_subint(hdus)
            header = subint.header
            n = int(header["NAXIS2"]) * int(header["NSBLK"])
            start = primary["STT_IMJD"] + (primary["STT_SMJD"] + primary["STT_OFFS"]) / 86400.
            if "OFFS_SUB" in subint.columns.names:
                start += (float(subint.data["OFFS_SUB"][0]) - header["NSBLK"] * header["TBIN"] / 2) / 86400.
            metadata = {"nchans": int(header["NCHAN"]), "tsamp": float(header["TBIN"]),
                        "fch1": float(subint.data["DAT_FREQ"][0][0]),
                        "foff": float(header["CHAN_BW"]), "tstart": float(start),
                        "source_name": primary.get("SRC_NAME", "Unknown")}
            for key, original in (("pisces_telescope", "TELESCOP"), ("pisces_ra", "RA"), ("pisces_dec", "DEC")):
                metadata[key] = primary.get(original, "Unknown")
            del subint.columns
    else:
        metadata = read_filterbank_metadata(path)
        spectrum_bits = metadata["nchans"] * metadata["nifs"] * metadata["nbits"]
        payload_bits = (path.stat().st_size - metadata["header_bytes"]) * 8
        n = int(metadata.get("pisces_nsamples", metadata.get("nsamples", payload_bits // spectrum_bits)))
        if payload_bits < n * spectrum_bits:
            raise ValueError("Truncated source filterbank")
    if n <= 0 or metadata["nchans"] <= 0 or metadata["tsamp"] <= 0:
        raise ValueError("Invalid source cache dimensions")
    first, last = map(float, parse_time_window(time_window).split(":"))
    start, stop = math.floor(n * first), min(n, math.ceil(n * last))
    metadata["tstart"] += start * metadata["tsamp"] / 86400.
    n = stop - start
    if num_gulps and gulp * num_gulps < n:
        raise ValueError("Limited prefix lacks dispersion lookahead; use original input for folding")
    metadata["nsamples"] = min(n, gulp * num_gulps) if num_gulps else n
    if metadata["nsamples"] <= 0:
        raise ValueError("No samples available to cache")
    # Payload is float32 Stokes I regardless of input bit depth or polarization count.
    string_bytes = sum(len(value.encode("utf-8")) for value in metadata.values() if isinstance(value, str))
    metadata["budget_bytes"] = metadata["nsamples"] * metadata["nchans"] * 4 + 65536 + string_bytes
    return metadata


def validate_stokes_cache(path, expected):
    metadata = read_filterbank_metadata(path)
    if metadata.get("rawdatafile") != "PISCES_STOKES_CACHE_V1" or metadata.get("nbits") != 32 or metadata.get("nifs") != 1:
        raise ValueError("Unmarked or incompatible Stokes cache")
    for key in ("nchans", "tsamp", "fch1", "foff", "tstart"):
        if not math.isclose(metadata[key], expected[key], rel_tol=1e-12, abs_tol=1e-12):
            raise ValueError(f"Stokes cache {key} disagrees with source")
    for key in ("pisces_telescope", "pisces_ra", "pisces_dec"):
        if key in expected and metadata.get(key) != expected[key]:
            raise ValueError(f"Stokes cache {key} disagrees with source")
    samples = expected["nsamples"]
    if int(metadata["pisces_nsamples"]) != samples or metadata.get("nsamples", samples) != samples or samples <= 0:
        raise ValueError("Stokes cache sample count disagrees with source")
    if Path(path).stat().st_size != metadata["header_bytes"] + samples * expected["nchans"] * 4:
        raise ValueError("Incomplete Stokes cache payload")
    return str(path)


def derive_t0_spin(cand, observation_sec):
    """PRESTO mean r,z,w -> observation start; preserve inverse-warp expansions."""
    if cand.fft_r is None or cand.fft_z is None:
        return cand.fold_freq, cand.fold_fdot, cand.fold_fdotdot
    T = cand.observation_sec or observation_sec
    if not math.isfinite(T) or T <= 0:
        raise ValueError("Positive search duration required for Fourier coordinates")
    w = cand.fft_w or 0.0
    z0 = cand.fft_z - 0.5 * w
    f0 = (cand.fft_r - 0.5 * z0 - w / 6.0) / T
    values = (f0, z0 / T**2, w / T**3)
    if f0 <= 0 or not all(math.isfinite(value) for value in values):
        raise ValueError("Invalid spin parameters at observation start")
    return values


def cap_dat_npart(cand, requested, min_cycles=1.):
    """Cap DAT parts using the least spin frequency and PRESTO read geometry."""
    duration = cand.observation_sec
    inf = Path(cand.source_inf) if cand.source_inf else None
    if inf is None and cand.source_dat:
        inf = Path(cand.source_dat).with_suffix(".inf")
    metadata = read_inf_metadata(inf) if inf is not None and inf.is_file() else None
    if metadata is not None:
        samples = metadata["N"]
        if cand.source_dat and Path(cand.source_dat).is_file():
            samples = min(samples, Path(cand.source_dat).stat().st_size // 4)
        duration = samples * metadata["dt"]
    if duration <= 0:
        return requested
    f0, fd, fdd = derive_t0_spin(cand, duration)
    min_freq = min(f0, f0 + duration * (fd + .5 * fdd * duration))
    if fdd > 0 and 0 < -fd / fdd < duration:
        t = -fd / fdd
        min_freq = min(min_freq, f0 + t * (fd + .5 * fdd * t))
    if min_freq <= 0:
        return 1
    if metadata is None:
        limit = math.floor(duration * min_freq / min_cycles)
    else:
        # prepfold.c reads SUBSBLOCKLEN=1024 float samples at a time
        # and truncates to an equal integer number of records in every part.
        record_sec = 1024 * metadata["dt"]
        records_per_part = math.ceil(min_cycles / (record_sec * min_freq))
        limit = (samples // 1024) // records_per_part
    return min(requested, max(1, limit))


def dat_fold_layout(cand, npart_override=None, nbin_override=None, crafts=False,
                    min_cycles=1., msp_nbin=32):
    """Resolve the DAT screening layout, independently of the final raw fold."""
    # Match the GULP layout frequency for FFT candidates (mean FFT frequency).
    layout_freq = cand.freq if cand.cand_type == "FFT" else derive_t0_spin(cand, cand.observation_sec)[0]
    if layout_freq < .5:
        npart, nbin = (2, 128) if crafts else (4, 512)
    elif layout_freq <= 1:
        npart, nbin = 4, 128 if crafts or layout_freq == 1 else 256
    elif layout_freq < 2.5 or (crafts and layout_freq == 2.5):
        npart, nbin = 8, 128
    elif layout_freq < 10:
        npart, nbin = 8, 64
    elif layout_freq < 33:
        npart, nbin = 16, 64
    else:
        # Keep legacy MSP resolution unless explicitly requested for DAT Multi.
        npart, nbin = 16, msp_nbin
    if npart_override is not None:
        npart = npart_override
    if nbin_override is not None:
        nbin = nbin_override
    if min_cycles is not None:
        npart = cap_dat_npart(cand, npart, min_cycles)
    return npart, nbin


class InvalidScreeningPeriod(ValueError):
    """A complete DAT fold with an invalid trial period or spin solution."""


class EmptyScreeningSubintegration(ValueError):
    """PRESTO emitted a subintegration with no usable folded samples."""


def prepfold_single_dat(cand, base_name, dat_pfd_dir, npart_override=None,
                       nbin_override=None, crafts=False, name_suffix="", narrow_period=False):
    """Fold the exact source DAT; never recover provenance from rounded DM labels."""
    dat = Path(cand.source_dat).resolve()
    if not cand.source_dat or not dat.is_file():
        raise FileNotFoundError(f"Missing source DAT for candidate {cand.cand_id}: {cand.source_dat}")
    f0, fd, fdd = derive_t0_spin(cand, cand.observation_sec)
    npart, nbin = dat_fold_layout(cand, npart_override, nbin_override, crafts)
    # Unique sifted ID, independent of the original ACCEL row and rounded DM.
    prefix = Path(dat_pfd_dir, f"{base_name}{name_suffix}_{cand.cand_type}_Cand_{cand.cand_id:06d}")
    log = Path(f"{prefix}.log")
    if log.exists():
        raise FileExistsError(f"Screening output already exists: {prefix}")
    pd = -fd / f0**2
    pdd = 2 * fd**2 / f0**3 - fdd / f0**2
    cmd = [os.environ.get("PISCES_PREPFOLD", str(Path(PISCES_HOME) / "bin/prepfold")),
           "-noxwin", "-noplot", "-nsub", "1", "-npart", str(npart), "-n", str(nbin),
           "-o", str(prefix)]
    if cand.cand_type == "FFT":
        cmd.extend(["-accelcand", str(cand.source_cand_id), "-accelfile", cand.source_binary])
    else:
        cmd.extend(["-nosearch", "-p", format(1 / f0, ".17g"),
                    "-pd", format(pd, ".17g"), "-pdd", format(pdd, ".17g")])
        if cand.search_frame == "topo":
            cmd.append("-topo")
    env = os.environ.copy()
    presto = env.get("PRESTO", DEFAULT_PRESTO)
    env["PRESTO"] = presto
    env["LD_LIBRARY_PATH"] = f"{PISCES_HOME}/lib:{presto}/lib:{env.get('LD_LIBRARY_PATH', '')}"
    env["OMP_NUM_THREADS"] = "1"
    # PRESTO's free period search spans +/- 4/T by default. Reduce the grid
    # only for folds whose actual trial periods or fitted spin are invalid.
    narrow_grid = ("-pstep", "1", "-npfact", "1")
    period_options = ((("-nopdsearch", *narrow_grid),) if narrow_period
                      else ((), ("-pstep", "1"), narrow_grid))
    for attempt, options in enumerate(period_options, 1):
        started = time.monotonic()
        result = subprocess.run([*cmd, *options, str(dat)], stdout=subprocess.PIPE,
                                stderr=subprocess.STDOUT, env=env, text=True)
        elapsed = time.monotonic() - started
        grid = f" period_options={shlex.join(options)}" if options else ""
        with log.open("a") as stream:
            stream.write(f"[PISCES] elapsed_sec={elapsed:.6f} npart={npart} nbin={nbin}{grid}\n" + result.stdout)
        # The exact name depends on whether PRESTO used ACCEL, JERK, or an input period.
        output = re.search(r"^Output data file is '(.+)'\.$", result.stdout, re.MULTILINE)
        if result.returncode or output is None:
            raise RuntimeError(f"DAT fold failed for {prefix}; see {log}")
        pfd = Path(output[1])
        try:
            validate_screening_pfd(pfd)
        except EmptyScreeningSubintegration as exc:
            rejected = pfd.with_suffix(".pfd.empty-subint")
            pfd.rename(rejected)
            message = f"[PIPELINE] DAT prepfold excluded {prefix.name}: {exc}; {rejected.name}"
            print(message, flush=True)
            with log.open("a") as stream:
                stream.write(message + "\n")
            return None
        except InvalidScreeningPeriod as exc:
            rejected = pfd.with_suffix(f".pfd.invalid-{attempt}")
            pfd.rename(rejected)
            message = (f"[PIPELINE] DAT prepfold {prefix.name} seed P={1 / f0:.9g} s DM={cand.dm:g}, "
                       f"attempt {attempt}: {exc}. Quarantined as {rejected.name}")
            print(message, flush=True)
            with log.open("a") as stream:
                stream.write(message + "\n")
            continue
        if attempt > 1:
            print(f"[PIPELINE] DAT prepfold recovered {prefix.name} with {shlex.join(options)}", flush=True)
        return cand, str(pfd.resolve())
    print(f"[PIPELINE] DAT prepfold excluded {prefix.name} after {len(period_options)} invalid grids or fits",
          flush=True)
    return None


def validate_screening_pfd(path):
    """Require a complete PRESTO fold and finite positive trial periods."""
    import numpy as np
    with Path(path).open("rb") as stream:
        dims = struct.unpack("12i", stream.read(48))
        if dims[0] < 0 or min(dims[1:6]) <= 0:
            raise ValueError(f"Invalid screening PFD dimensions: {path}")
        for _ in range(4):
            length = struct.unpack("i", stream.read(4))[0]
            if not 0 <= length <= 1048576:
                raise ValueError(f"Invalid screening PFD string: {path}")
            stream.seek(length, 1)
        stream.seek(32 + 72, 1)
        spin = np.fromfile(stream, dtype="=f8", count=12).reshape(3, 4)
        stream.seek(56 + dims[0] * 8, 1)
        periods = np.fromfile(stream, dtype="=f8", count=dims[1])
        stream.seek(dims[2] * 8, 1)
        profiles = np.fromfile(stream, dtype="=f8", count=dims[3] * dims[4] * dims[5])
        stats = np.fromfile(stream, dtype="=f8", count=dims[3] * dims[4] * 7)
        if (len(periods) != dims[1] or len(profiles) != dims[3] * dims[4] * dims[5] or
                len(stats) != dims[3] * dims[4] * 7 or
                not np.isfinite(profiles).all() or not np.isfinite(stats).all() or
                stats[::7].sum() <= 0):
            raise ValueError(f"Empty or non-finite screening PFD payload: {path}")
        # A candidate shorter than one observed turn (or a zero-filled DAT)
        # cannot provide a valid time-phase image, even at npart=1.
        if np.any(np.all(profiles.reshape(dims[4], dims[3], dims[5]) == 0,
                         axis=(1, 2))):
            raise EmptyScreeningSubintegration(f"All-zero DAT subintegration in {path}")
        topo, bary, fold_freq = spin[:, 1]
        bad_periods = np.count_nonzero(~np.isfinite(periods) | (periods <= 0))
        # PRESTO writes zero for the best period in an unused frame.
        if (bad_periods or not np.isfinite(spin[:, 1:]).all() or fold_freq <= 0
                or min(topo, bary) < 0 or max(topo, bary) == 0):
            raise InvalidScreeningPeriod(
                f"Invalid screening PFD period or spin in {path}: {bad_periods}/{len(periods)} invalid trials, "
                f"best topo P={topo:.9g} s, best bary P={bary:.9g} s, fold f={fold_freq:.9g} Hz")


def fold_dat_candidates(cands, base_name, outdir, dat_pfd_dir, pool_size=8, npart=None,
                        nbin=None, crafts=False, double_long_period=False, msp_refolds=(),
                        min_cycles=1., msp_nbin=32):
    from concurrent.futures import as_completed
    Path(dat_pfd_dir).mkdir(parents=True, exist_ok=False)
    jobs = []
    capped = duplicates = 0
    for cand in cands:
        requested, bins = dat_fold_layout(cand, npart, nbin, crafts, min_cycles=None, msp_nbin=msp_nbin)
        parts = cap_dat_npart(cand, requested, min_cycles)
        capped += parts != requested
        jobs.append((cand, parts, bins, "", {}))
        if not (double_long_period and cand.period >= .1):
            continue
        if crafts and cand.period > 1.:
            second_parts = 4 if requested == 2 else 2
        else:
            second_parts = requested * 2
        second_requested = second_parts
        second_parts = cap_dat_npart(cand, second_requested, min_cycles)
        capped += second_parts != second_requested
        if second_parts == parts:
            duplicates += 1
            continue
        jobs.append((cand, second_parts, bins, f"_npart{second_parts}", {}))
    for cand in msp_refolds:
        parts, bins = dat_fold_layout(cand, npart if npart is not None else 16,
                                     nbin, crafts, min_cycles, msp_nbin=msp_nbin)
        jobs.append((cand, parts, bins, f"_msp_npart{parts}", {"narrow_period": True}))
    print(f"[PIPELINE] DAT prepfold: {len(cands) + len(msp_refolds)} candidates, {len(jobs)} jobs; "
          f"maximum concurrent processes={pool_size}; duration-capped layouts={capped}, "
          f"duplicate variants skipped={duplicates}", flush=True)
    results = [None] * len(jobs)
    with ThreadPoolExecutor(max_workers=pool_size) as pool:
        futures = {pool.submit(prepfold_single_dat, cand, base_name, dat_pfd_dir, parts,
                               bins, crafts, suffix, **options): index
                   for index, (cand, parts, bins, suffix, options) in enumerate(jobs)}
        for completed, future in enumerate(as_completed(futures), 1):
            results[futures[future]] = future.result()
            print(f"[PIPELINE] DAT prepfold completed {completed}/{len(jobs)}", flush=True)
    return [result for result in results if result is not None]


def validate_screening_options(parser, args):
    if getattr(args, "iqrm_edge", False) and not args.iqrm:
        parser.error("--iqrm-edge requires --iqrm")
    validate_archive_options(parser, args)
    if getattr(args, "multi_chunk_size", DEFAULT_MULTI_CHUNK_SIZE) < 1:
        parser.error("--multi-chunk-size must be positive")
    if getattr(args, "final_physics_cuts", False) and not args.rm_multi:
        parser.error("--final-physics-cuts requires --rm-Multi")
    if getattr(args, "rm_multi", False):
        if not args.fold:
            parser.error("--rm-Multi requires folding")
        if args.skip_dedisp:
            parser.error("--rm-Multi cleans the entire run directory; use a fresh run without --skip-dedisp")
        if not Path(args.ml_ckpt).is_file():
            parser.error("--rm-Multi requires an available Multi checkpoint; use --ml-ckpt")
    if getattr(args, "fold_dspsr", False) and args.predict and not Path(args.ml_ckpt).is_file():
        parser.error("--dspsr-fold requires a checkpoint for DAT Multi; use --ml-ckpt or --no-predict")
    if not math.isfinite(args.clfd):
        parser.error("--clfd must be finite")
    dat_min_cycles = getattr(args, "dat_min_cycles", 1.)
    if not math.isfinite(dat_min_cycles) or dat_min_cycles < 1:
        parser.error("--dat-min-cycles must be finite and at least 1")
    for name in ("nsub", "nbin", "npart"):
        value = getattr(args, name)
        if value is not None and value < 1:
            parser.error("--" + name + " must be positive")
    if not math.isfinite(args.frac) or not .3 <= args.frac <= 1:
        parser.error("--frac must be finite and in [0.30,1]; candidates at or below 0.30 cannot be selected")
    if not math.isfinite(args.ml_prob) or not 0 <= args.ml_prob <= 1:
        parser.error("--ml-prob must be finite and in [0,1]")
    if args.pool_size <= 0 or args.max_cands < 0:
        parser.error("--pool-size must be positive; --max-cands must be non-negative")
    if getattr(args, "sp_ncpus", None) is not None and args.sp_ncpus < 1:
        parser.error("--sp-ncpus must be positive")
    if any(limit < 0 for limit in args.sp_plot_limits):
        parser.error("--sp-plot-limits must be non-negative")
    if getattr(args, "searchsinglepulse", False):
        model = Path(args.sp_model).expanduser().resolve()
        if not model.is_file():
            parser.error(f"Single-pulse ONNX model is missing: {model}. Provide --sp-model FILE")
        args.sp_model = str(model)
    if not args.fold:
        args.predict = False


def run_singlepulse_search(args, dat_files, outdir, base, timing_report):
    if not args.searchsinglepulse:
        return
    from singlepulse_candidates import run_analysis
    started = time.monotonic()
    workers = getattr(args, "sp_ncpus", None) or args.pool_size
    plot = run_presto_singlepulse_list(dat_files, outdir, base, 6.0, workers)
    timing_report["singlepulse_search_sec"] = time.monotonic() - started
    diagnostics_started = time.monotonic()
    raw_source = {"raw_source": args.mem_input} if getattr(args, "mem_input", None) else {}
    run_analysis(dat_files, Path(outdir, "singlepulse"), args.filename,
                 workers, args.sp_plot_limits, outdir, screen_model=args.sp_model, **raw_source)
    timing_report["singlepulse_diagnostics_sec"] = time.monotonic() - diagnostics_started
    timing_report["singlepulse_sec"] = time.monotonic() - started
    return plot


def singlepulse_parallel_workers(args):
    """Only overlap the standalone read-only CRAFTS coherent search by default."""
    if not (args.searchsinglepulse and getattr(args, "crafts", False)
            and args.engine == "coh" and args.sp_parallel):
        return 0
    budget = min(args.pool_size, len(os.sched_getaffinity(0))) if hasattr(os, "sched_getaffinity") else args.pool_size
    workers = args.sp_ncpus or max(1, budget-1)
    if workers >= budget:
        print("[SINGLEPULSE] Running sequentially: no CPU slot reserved for CoherentSearch")
        return 0
    return workers


def launch_singlepulse(args, manifest, outdir, workers):
    """Keep PRESTO imports, multiprocessing and environment changes in a separate process."""
    directory = Path(outdir, "singlepulse")
    directory.mkdir(exist_ok=True)
    timing_file = directory / "timing.json"
    timing_file.unlink(missing_ok=True)
    log = directory / "worker.log"
    command = [sys.executable, str(Path(PIPELINE_DIR, "singlepulse_candidates.py")),
               "--manifest", str(manifest), "--input", str(Path(args.filename).resolve()),
               "--outdir", str(directory), "--search", "--search-dir", outdir,
               "--pool-size", str(workers), "--plot-limits", *map(str, args.sp_plot_limits),
               "--screen-model", args.sp_model,
               "--timing-file", str(timing_file)]
    if getattr(args, "mem_input", None):
        command.extend(["--raw-source", args.mem_input])
    env = dict(os.environ, OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1",
               CUDA_VISIBLE_DEVICES="")
    with log.open("w") as stream:
        worker = subprocess.Popen(command, stdout=stream, stderr=subprocess.STDOUT, env=env,
                                  start_new_session=True, **cache_process_options(command))
    print(f"[SINGLEPULSE] Started CPU worker ({workers} processes), log: {log}", flush=True)
    return worker


def finish_singlepulse(worker, outdir, base, timing_report):
    waiting = time.monotonic()
    status = worker.wait()
    directory = Path(outdir, "singlepulse")
    if status:
        raise RuntimeError(f"Single-pulse worker failed with exit code {status}; see {directory/'worker.log'}")
    timings = json.loads((directory / "timing.json").read_text())
    started, finished = timings.pop("started"), timings.pop("finished")
    timing_report.update(timings)
    timing_report["singlepulse_overlap_sec"] = max(0., min(waiting, finished)-started)
    timing_report["singlepulse_wait_sec"] = time.monotonic()-waiting
    plot = str(Path(outdir, base+"_singlepulse.ps"))
    if not Path(plot).is_file():
        raise RuntimeError(f"Missing single-pulse summary: {plot}")
    print(f"[SINGLEPULSE] Finished in {timings['singlepulse_sec']:.2f} s; "
          f"overlap {timing_report['singlepulse_overlap_sec']:.2f} s; "
          f"wait {timing_report['singlepulse_wait_sec']:.2f} s", flush=True)
    return plot


def cleanup_intermediate_files(outdir, keep=False):
    if keep:
        print("[PIPELINE] Keeping intermediate files (--not-rm)")
        return
    directory = Path(outdir)
    suffixes = {".dat", ".inf", ".fft", ".profile", ".profiles", ".prof", ".stats", ".singlepulse"}
    removed = 0
    for path in directory.iterdir():
        accel_output = re.fullmatch(r".+_ACCEL_[0-9]+(?:_JERK_[0-9]+)?(?:\.(?:cand|txtcand))?", path.name)
        if (path.suffix in suffixes or accel_output) and path.is_file():
            path.unlink()
            removed += 1
    dat_pfds = directory / "dat_pfds"
    if dat_pfds.is_dir():
        shutil.rmtree(dat_pfds)
    print(f"[PIPELINE] Cleanup complete: removed {removed} intermediate files and DAT screening folds")


def add_cleanup_options(parser):
    options = parser.add_mutually_exclusive_group()
    options.add_argument("--not-rm", action="store_true", help="Keep intermediate files after successful completion")
    options.add_argument("--rm-Multi", dest="rm_multi", action="store_true",
                         help="Score final PFDs with Multi and keep only PNGs with probability > 0.8 and single-pulse products")


def add_rfi_policy_options(parser):
    parser.add_argument("--iqrm-edge", action="store_true", help="Experimental band-edge supplement to IQRM")
    parser.add_argument("--zerodm", action=argparse.BooleanOptionalAction, default=True,
                        help="Enable GULP-compatible mean Zero-DM")
    parser.add_argument("--clfd-upper", action="store_true", help="Reject only the high-AD tail of time CLFD")


def add_multi_checkpoint_option(parser):
    multi_dir = Path(os.environ.get("MULTI_DIR", DEFAULT_MULTI_DIR))
    parser.add_argument("--ml-ckpt", default=str(multi_dir / "trained_model/weight_0.9954_0.9830.pth"),
                        help="Path to Multi AI model weights")
    parser.add_argument("--multi-chunk-size", type=int, default=DEFAULT_MULTI_CHUNK_SIZE,
                        help="Maximum PFDs loaded per Multi chunk for both screening passes (default: %(default)s)")


def predict_pfd_directory(args, directory, output, mapping, cuda_device, description):
    if output.exists():
        raise FileExistsError(f"Classifier output already exists: {output}")
    launcher = Path(PIPELINE_DIR, "run_multi_predict.py")
    chunk_size = getattr(args, "multi_chunk_size", DEFAULT_MULTI_CHUNK_SIZE)
    command = [sys.executable, "-I", "-S", str(launcher), "--multi-dir",
               os.environ.get("MULTI_DIR", DEFAULT_MULTI_DIR), "--", "--ckpt",
               str(Path(args.ml_ckpt).resolve()), "--outfile", str(output),
               "--pfd_dir", str(directory), "--use_prob", "--chunk_size", str(chunk_size)]
    elapsed = run_command(command, description, {"CUDA_VISIBLE_DEVICES": cuda_device})
    return read_ml_scores(output, mapping), elapsed


def write_scored_png(source, destination, score):
    shutil.copyfile(source, destination)
    # Append a text chunk before IEND without re-encoding the image.
    end_chunk = bytes.fromhex("0000000049454e44ae426082")
    data = b"Multi_score\0" + score.encode("ascii")
    chunk = b"tEXt" + data
    with destination.open("r+b") as png:
        signature = png.read(8)
        end = png.seek(0, os.SEEK_END) - len(end_chunk)
        if signature != b"\x89PNG\r\n\x1a\n" or end < 8:
            raise ValueError(f"Invalid final PNG: {source}")
        png.seek(end)
        if png.read() != end_chunk:
            raise ValueError(f"Missing PNG IEND chunk: {source}")
        png.seek(end)
        png.write(struct.pack(">I", len(data)) + chunk + struct.pack(">I", zlib.crc32(chunk)) + end_chunk)


def keep_scored_pngs(args, directory, cuda_device):
    manifest = directory / "folding_manifest.json"
    if not manifest.is_file():
        return []
    observation = json.loads(manifest.read_text())
    deferred = observation.get("deferred_plots", False)
    crafts = getattr(args, "crafts", False)
    raw_forward = crafts and is_raw_forward_fold(observation)
    dm_floor = getattr(args, "periodic_dm_min", getattr(args, "dm_min", None))
    drop_dm_floor = raw_forward and dm_floor == 3.
    products = {}
    candidates = {}
    all_pfds = set()
    images = set()
    omitted = 0
    folded = ((candidate, product) for candidate in observation["candidates"]
              for product in [candidate, *candidate.get("derived_products", [])])
    for candidate, product in folded:
        pfd = (directory / product["pfd"]).resolve()
        png = (directory / product["pfd_png"]).resolve()
        if (pfd.parent != directory or pfd.suffix != ".pfd" or not pfd.is_file()
                or png.parent != directory or png.suffix != ".png"
                or not (deferred or png.is_file() or png.with_suffix(".ps").is_file())
                or pfd in all_pfds or png in images):
            raise ValueError(f"Missing or duplicate final PFD or plot: {pfd}, {png}")
        all_pfds.add(pfd)
        images.add(png)
        if drop_dm_floor and math.isclose(candidate["physical_dm"], 3., rel_tol=0., abs_tol=1e-10):
            omitted += 1
            continue
        products[str(pfd)] = png
        candidates[str(pfd)] = candidate

    if crafts:
        print(f"[CRAFTS] Final Multi excluded {omitted} PFDs at the physical DM=3 search boundary")
        report_period_counts("Final Multi input PFDs", (candidate["period"] for candidate in candidates.values()))
    if not products:
        return []

    with tempfile.TemporaryDirectory(prefix=".multi-final-", dir=directory) as temporary:
        staging = Path(temporary)
        for path in products:
            pfd = Path(path)
            (staging / pfd.name).symlink_to(pfd)
        scores, _ = predict_pfd_directory(args, staging, staging / "scores.txt", products,
                                          cuda_device, "Final raw PFD Multi screening")

        def prepare_diagnostics(result):
            pfd = Path(result["pfd"])
            candidate = candidates[str(pfd)]
            command = [f"{PISCES_HOME}/bin/prepfoldzz", "--render-pfd", str(pfd), "--ps-only",
                       "--subint-times", str(directory / candidate["subint_times"]),
                       "--dm-display-offset", str(candidate["dm_display_offset"])]
            if crafts:
                dm_plot_option = "--inverse-search-dm-plot" if observation["invDM"] else "--search-dm-plot"
                command.extend([dm_plot_option, str(candidate["dm"])])
            else:
                command.append("--relative-dm-plot" if observation["invDM"] else "--nonnegative-dm-plot")
            if candidate["prepfold_mode"] == "nosearch":
                command.append("--nosearch")
            if candidate.get("short_review", False):
                command.append("--short-review")
            if observation["screening_stats"]:
                command.append("--screening-stats")
            log_path = pfd.with_suffix(".pfd.log")
            with log_path.open("a") as log:
                process = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT)
            if process.returncode:
                raise RuntimeError(f"Deferred diagnostic plot failed for {pfd}; see {log_path}")

        def render_and_score(result):
            png = products[result["pfd"]]
            destination = staging / png.name
            source = png
            if not png.is_file():
                source = destination.with_suffix(".rendered.png")
                subprocess.run([
                    "gs", "-q", "-dSAFER", "-dBATCH", "-dNOPAUSE", "-sDEVICE=png16m",
                    "-r200", "-dTextAlphaBits=4", "-dGraphicsAlphaBits=4", f"-sOutputFile={source}",
                    "-c", "<</Orientation 3>> setpagedevice", "-f", str(png.with_suffix(".ps")),
                ], check=True)
            write_scored_png(source, destination, str(result["prob"]))
            return destination

        passing = [item for item in scores if item["prob"] > .8]
        if crafts:
            report_period_counts("Final Multi score > 0.8", (candidates[item["pfd"]]["period"] for item in passing))
        started = time.monotonic()
        with ThreadPoolExecutor(max_workers=getattr(args, "pool_size", 8)) as pool:
            if deferred:
                list(pool.map(prepare_diagnostics, passing))
                print(f"[PIPELINE] Prepared {len(passing)} deferred PostScript plots in {time.monotonic() - started:.2f} s")
            if raw_forward:
                passing = screen_final_profiles(passing, candidates, observation, getattr(args, "final_physics_cuts", False))
            elif crafts:
                print("[CRAFTS] Final physical cuts require forward folding from refdm=0")
            if crafts and getattr(args, "engine", None) == "coh":
                passing = keep_best_long_period_plots(passing, candidates)
            if crafts:
                report_period_counts("Retained PNGs", (candidates[item["pfd"]]["period"] for item in passing))
            started = time.monotonic()
            annotated = list(pool.map(render_and_score, passing))
        print(f"[PIPELINE] Prepared {len(annotated)} scored PNGs in {time.monotonic() - started:.2f} s")
        return [path.replace(directory / path.name) for path in annotated]


def finalize_multi_outputs(args, outdir, singlepulse_plot, cuda_device):
    directory = Path(outdir).resolve()
    keep = set(keep_scored_pngs(args, directory, cuda_device))
    print(f"[PIPELINE] Final Multi kept {len(keep)} PNGs after screening")
    if singlepulse_plot:
        keep.add(Path(singlepulse_plot).resolve())
        singlepulse_dir = directory / "singlepulse"
        if singlepulse_dir.is_dir():
            keep.add(singlepulse_dir)
    for path in directory.iterdir():
        if path in keep:
            continue
        if path.is_dir() and not path.is_symlink():
            shutil.rmtree(path)
        else:
            path.unlink()
    print(f"[PIPELINE] Final results saved in {directory}")


def process_candidates(args, candidates, fold_input, outdir, base, observation_sec,
                       cuda_device, timing_report, dm_decimals=2, coherent_dm_grid=None,
                       msp_refolds=()):
    """Shared DAT -> AI -> selected raw fold for every search backend."""
    record_candidate_frames(args, candidates)
    archive_fold = getattr(args, "fold_dspsr", False)
    selected = []
    scores = []
    msp_scores = []
    crafts = getattr(args, "crafts", False)
    coherent_dat_screen = crafts or coherent_dm_grid is not None or getattr(args, "rm_multi", False)
    direct_types = ()
    if not archive_fold:
        direct_types = ("FFA",) if coherent_dat_screen else ("FFA", "COHERENT")
    direct = [c for c in candidates if c.cand_type in direct_types]
    screen = [c for c in candidates if c.cand_type not in direct_types]
    if crafts:
        report_period_counts("Sifted candidates", (cand.period for cand in candidates))
    if args.fold and (screen or msp_refolds) and args.predict:
        directory = Path(outdir, "dat_pfds")
        started = time.monotonic()
        fold_options = {"nbin": args.nbin, "crafts": True} if crafts else {}
        if msp_refolds:
            fold_options["msp_refolds"] = msp_refolds
        results = fold_dat_candidates(screen, base, outdir, directory, args.pool_size, args.npart,
                                      double_long_period=getattr(args, "dou_fold", False),
                                      min_cycles=getattr(args, "dat_min_cycles", 1.),
                                      msp_nbin=getattr(args, "dat_msp_nbin", 32),
                                      **fold_options)
        timing_report["dat_folding_sec"] = time.monotonic() - started
        mapping = {pfd: cand for cand, pfd in results}
        if crafts:
            report_period_counts("DAT PFDs", (cand.period for cand, _ in results))
        Path(outdir, "dat_folding_manifest.json").write_text(json.dumps(
            [{"pfd": pfd, "candidate": cand.to_dict()} for cand, pfd in results], indent=2))
        output = Path(outdir, "dat_clf_result.txt")
        predictions = []
        if mapping:
            predictions, timing_report["ai_screening_sec"] = predict_pfd_directory(
                args, directory, output, mapping, cuda_device, "DAT PFD AI screening")
        # Scores are descending: either layout can rescue a candidate, while
        # its best PFD represents it once in the raw-fold budget and exports.
        best_scores = {}
        for item in predictions:
            best_scores.setdefault(id(mapping[item["pfd"]]), item)
        msp_ids = {id(cand) for cand in msp_refolds}
        for cand_id, item in best_scores.items():
            if item["prob"] > max(.3, args.frac):
                (msp_scores if cand_id in msp_ids else scores).append(item)
        selected = [mapping[item["pfd"]] for item in scores]
    elif args.fold and not args.predict:
        selected = screen if archive_fold else sorted(screen, key=lambda cand: cand.sigma, reverse=True)
    if args.fold:
        selected.extend(direct)
        if coherent_dm_grid is not None:
            selected = merge_search_candidates(selected, observation_sec, coherent_dm_grid,
                                               same_spin_only=True, keep_candidate_ids=True)
        eligible = len(selected)
        selected = candidate_budget(selected, args.max_cands)
        if len(selected) < eligible:
            print(f"[PIPELINE] Final raw-fold budget: {eligible} -> {len(selected)} candidates")
        if msp_scores:
            # Supplemental FFT periods are <10 ms, outside the long-period CoherentSearch band.
            # The raw-fold budget is applied to the original selection first.
            if args.max_cands:
                msp_scores = msp_scores[:args.max_cands - len(selected)]
            selected.extend(mapping[item["pfd"]] for item in msp_scores)
            scores.extend(msp_scores)
            print(f"[CRAFTS] MSP DAT refolds selected for raw folding: {len(msp_scores)}")
        if scores:
            selected_ids = {id(cand) for cand in selected}
            scores = [item for item in scores if id(mapping[item["pfd"]]) in selected_ids]
    Path(outdir, "selected_pfds.json").write_text(json.dumps(scores, indent=2))
    if archive_fold:
        save_candidates(selected, Path(outdir, "selected_fold_candidates.txt"),
                        Path(outdir, "selected_candidates.json"))
        if args.predict:
            print(f"[PIPELINE] DAT Multi selected {len(selected)} candidates for DSPSR")
        top, _ = fold_archive_candidates(args, selected, fold_input, outdir, observation_sec,
                                         timing_report, stokes_cache_metadata, derive_t0_spin,
                                         searched_count=len(candidates) + len(msp_refolds))
        return top, scores
    bary_epoch_mjd = None
    if getattr(args, "bary", False):
        metadata = json.loads(Path(outdir, "dedispersion_frame.json").read_text())
        bary_epoch_mjd = float(metadata["bary_epoch_mjd"])
    for cand in selected:
        f0, fd, fdd = raw_fold_spin(cand, observation_sec, bary_epoch_mjd)
        cand.fold_freq, cand.fold_period = f0, 1 / f0
        cand.fold_fdot, cand.fold_fdotdot = fd, fdd
    selected_path = Path(outdir, "selected_fold_candidates.txt")
    save_candidates(selected, selected_path, Path(outdir, "selected_candidates.json"))
    import numpy as np
    signals = np.asarray([[c.dm, c.fold_freq, c.fold_fdot, c.fold_fdotdot] for c in selected], dtype=float).reshape(-1, 4)
    np.savez(Path(outdir, base + ".npz"), detectedsignals=signals,
             cand_frame=np.asarray("bary" if getattr(args, "bary", False) else "topo"), invDM=np.asarray(args.invDM))
    if selected:
        bypassed = sum(c.cand_type in direct_types for c in selected)
        print(f"[PIPELINE] Raw folding {len(selected)} candidates; {bypassed} candidates bypass DAT/AI by search method")
        if getattr(args, "devices", None):
            timing_report["folding_sec"] = run_fold_shards(
                args, selected, fold_input, outdir, base, fold_command, save_candidates)
        else:
            timing_report["folding_sec"] = run_command(
                fold_command(args, fold_input, selected_path, outdir, plot=True, basename=base),
                "Selected raw multi-channel folding and diagnostics")
        read_fold_manifest(Path(outdir, "folding_manifest.json"), selected, count_periods=crafts)
    top = [mapping[item["pfd"]] for item in scores if item["prob"] > args.ml_prob] if scores else ([] if args.predict else selected)
    if args.predict:
        top.extend(c for c in selected if c.cand_type in direct_types)
    save_candidates(top, Path(outdir, "top_pulsars.txt"), dm_decimals=dm_decimals)
    return top, scores


def fold_command(args, input_path, cands_path, outdir, plot=False, basename=None):
    command = [f"{PISCES_HOME}/bin/pulsar_fold", input_path, "--cands", str(cands_path),
               "--gulp", str(args.gulp), "--sumNsamp", str(args.sumNsamp),
               "--device", str(args.device), "--outdir", str(outdir), "--prepfold",
               "--pool-size", str(getattr(args, "pool_size", 8))]
    for name in ("nsub", "nbin", "npart"):
        if getattr(args, name, None) is not None:
            command.extend(["--" + name, str(getattr(args, name))])
    source_path = Path(getattr(args, "filename", input_path))
    if source_path.suffix.lower() == ".fil" and source_path.is_file():
        refdm = read_filterbank_metadata(source_path).get("refdm", 0.0)
        command.extend(["--refdm", str(refdm)])
    # An original-format RAM copy retains the full observation's sample coordinates.
    original_paths = (source_path, Path(getattr(args, "mem_input", None) or source_path))
    if Path(input_path).resolve() in [path.resolve() for path in original_paths]:
        command.extend(["--T", getattr(args, "time_window", "0:1")])
    if getattr(args, "mem_cache", None):
        command.extend(["--mem-cache-in", args.mem_cache])
    if basename:
        command.extend(["--basename", basename])
    if args.zerodm:
        command.append("--zerodm")
    for enabled, flag in ((args.iqrm, "--iqrm"),
                          (args.runavg, "--runavg"), (plot, "--plot")):
        if enabled:
            command.append(flag)
    crafts = getattr(args, "crafts", False)
    if crafts and plot and args.zmax == args.wmax == 0 and not args.final_physics_cuts:
        command.append("--crafts-short-review")
    if plot:
        command.append("--search-dm-plot" if crafts else "--nonnegative-dm-plot")
    if plot and getattr(args, "rm_multi", False):
        command.append("--defer-plot")
        if crafts:
            command.append("--screening-stats")
    command.extend(["--clfd", str(args.clfd)])
    if getattr(args, "clfd_upper", False):
        command.append("--clfd-upper")
    if not args.runavg:
        command.append("--no-runavg")
    if getattr(args, "iqrm", False) and getattr(args, "iqrm_sigma", None) is not None:
        command.extend(["--iqrm-sigma", str(args.iqrm_sigma)])
    if getattr(args, "iqrm_edge", False):
        command.append("--iqrm-edge")
    if getattr(args, "invDM", False):
        command.append("--invDM")
    if getattr(args, "bary", False):
        command.extend(["--bary", "--cand-frame", "bary"])
    if getattr(args, "dm_precision", False):
        command.append("--dm-precision")
    replay_start_mask = getattr(args, "mem_cache", None) or getattr(args, "mem_native_fold", False)
    zap = getattr(args, "mem_original_zap", "") if replay_start_mask else args.zap
    if zap:
        command.extend(["--zap", str(Path(zap).resolve())])
    if args.rad is not None:
        command.extend(["--rad", str(args.rad)])
    if args.num_gulps:
        command.extend(["--num-gulps", str(args.num_gulps)])
    return command


def read_fold_manifest(path, candidates, count_periods=False):
    entries = json.loads(Path(path).read_text())["candidates"]
    if len(entries) != len(candidates):
        raise ValueError("Folding manifest does not cover all selected candidates")
    mapping = {}
    indices = set()
    for entry in entries:
        index = entry["candidate_index"]
        if not isinstance(index, int) or not 0 <= index < len(candidates) or index in indices:
            raise ValueError("Invalid or duplicate candidate index in folding manifest")
        indices.add(index)
        candidate = candidates[index]
        if not math.isclose(entry["dm"], candidate.dm, abs_tol=1e-10) or not math.isclose(entry["period"], candidate.fold_period, rel_tol=1e-12):
            raise ValueError("Folding manifest candidate parameters do not match input")
        for name in ("fdot", "fdotdot"):
            if name in entry and not math.isclose(entry[name], getattr(candidate, "fold_" + name), rel_tol=1e-12, abs_tol=1e-18):
                raise ValueError("Folding manifest spin derivatives do not match input")
        pfd = Path(entry["pfd"])
        if not pfd.is_absolute():
            pfd = Path(path).parent / pfd
        pfd = pfd.resolve()
        if not pfd.is_file() or pfd.stat().st_size == 0 or str(pfd) in mapping:
            raise ValueError(f"Missing, empty, or duplicate PFD: {pfd}")
        mapping[str(pfd)] = candidate
    if count_periods:
        report_period_counts("Raw folded candidates", (entry["period"] for entry in entries))
        report_period_counts("Raw PFDs", (entry["period"] for entry in entries
                                        for _ in range(1 + len(entry.get("derived_products", [])))))
    return mapping


def read_ml_scores(path, pfd_mapping):
    results = []
    seen = set()
    for number, line in enumerate(Path(path).read_text().splitlines(), 1):
        fields = line.split("\t")
        if len(fields) != 2:
            raise ValueError(f"Malformed classifier record at line {number}")
        pfd = str(Path(fields[0]).resolve())
        score = float(fields[1])
        if pfd not in pfd_mapping or pfd in seen or not math.isfinite(score) or not 0 <= score <= 1:
            raise ValueError(f"Unexpected classifier PFD/probability at line {number}")
        seen.add(pfd)
        results.append({"pfd": pfd, "prob": score})
    if seen != set(pfd_mapping):
        raise ValueError("Classifier did not score every current-run PFD")
    return sorted(results, key=lambda item: item["prob"], reverse=True)


def periodic_dat_files(dat_files, dm_max, metadata=None):
    if metadata is None:
        metadata = {path: read_inf_metadata(Path(path).with_suffix(".inf")) for path in dat_files}
    selected = [path for path in dat_files if metadata[path]["dm"] < dm_max]
    if not selected:
        raise ValueError(f"No periodic-search DM trials below {dm_max:g}")
    return selected


def parse_dm_merge_bins(value):
    if value == "auto":
        return None
    bins = float(value)
    if not math.isfinite(bins) or bins <= 0:
        raise argparse.ArgumentTypeError("Use auto or a positive finite Fourier-bin tolerance")
    return bins


def build_parser(crafts=False):
    parser = argparse.ArgumentParser(
        description="PISCES End-to-End GPU Pulsar Search Pipeline",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )

    # Input / Output
    parser.add_argument("filename", type=str, help="Input SEARCH PSRFITS (.fits, .sf) or SIGPROC Filterbank (.fil)")
    parser.add_argument("--outdir", type=str, default=None,
                        help="Output directory; omitted: ./pisces_CRAFTS_<basename>" if crafts
                        else "Output directory; omitted: ./pisces_search_<basename>")
    add_cleanup_options(parser)
    add_singlepulse_options(parser)

    # DM Planning & Dedispersion
    parser.add_argument("--dm-min", type=float, default=0.0, help="Minimum DM trial")
    parser.add_argument("--dm-max", type=float, default=100.0, help="Maximum DM trial")
    parser.add_argument("--ddm", type=float, default=-1.0, help="Fixed DM step (overrides adaptive dmlist)")
    parser.add_argument("--sparseness", type=float, default=0.8, help="Adaptive DM grid spacing factor passed to dedisp")
    parser.add_argument("--tpulse", type=float, default=0.5e-3, help="Intrinsic pulse width in seconds for the adaptive DM grid")
    parser.add_argument("--dmlist", type=str, default="", help="Path to precomputed DM list file")
    windows = parser.add_mutually_exclusive_group()
    windows.add_argument("--T", dest="time_window", type=parse_time_window, default="0:1", help="Fractional time window start:end, 0 <= start < end <= 1")
    windows.add_argument("--Sub", dest="sub_window", type=parse_sub_window,
                         help="PSRFITS row-aligned segments first:last/count (1-based, inclusive), e.g. 1:1/9")
    parser.add_argument("--sumNsamp", "--downsamp", dest="sumNsamp", type=int, default=1, help="Downsampling factor")
    parser.add_argument("--gulp", type=int, default=16384, help="Gulp size in samples for dedispersion")
    parser.add_argument("--num-gulps", type=int, default=0, help="Limit number of gulps to process (0 = all)")
    add_rfi_policy_options(parser)
    parser.add_argument("--iqrm", action=argparse.BooleanOptionalAction, default=True, help="Enable GPU IQRM RFI mitigation")
    parser.add_argument("--iqrm-sigma", type=float, default=7.0, help="Positive IQRM threshold")
    parser.add_argument("--invDM", action="store_true", default=False, help="Enable inverse (backward) dedispersion mode for coherent DM data")
    parser.add_argument("--bary", action="store_true", default=False, help="Resample search DAT to barycentric time and convert candidates for raw folding")
    parser.add_argument("--rad", type=int, default=None,
                        help="IQRM radius in channels; omitted: 10%% of channels")
    parser.add_argument("--dm-precision", action="store_true", default=False,
                        help="Enable 8-decimal high DM precision mode (otherwise 2 decimals). NOTE: 8-decimal output files are not compatible with PRESTO's default filename conventions.")
    parser.add_argument("--skip-dedisp", action="store_true", default=False,
                        help="Skip Stage 1 & 2 dedispersion if datfiles.txt already exists")
    parser.add_argument("--zap", type=str, default="", help="Channel zap list file")

    # FFT Acceleration Search
    if not crafts:
        parser.add_argument("--accel", action=argparse.BooleanOptionalAction, default=True, help="Enable FFT acceleration search")
    parser.add_argument("--zmax", type=int, default=0, help="Max acceleration drift in Fourier bins (accelsearch)")
    parser.add_argument("--wmax", type=int, default=0, help="Max jerk drift in Fourier bins (accelsearch)")
    parser.add_argument("--numharm", type=int, default=16, help="Harmonics to sum (1, 2, 4, 8, 16, 32)")
    parser.add_argument("--sigmacut", type=float, default=2.0, help="Sigma cutoff for accelsearch candidate detection")
    parser.add_argument("--batchsize", type=int, default=64, help="Batch size for accelsearch_cu_list")
    parser.add_argument("--dm-batch", type=int,
                        help="DM series per GPU wave (requires wmax=0); defaults to 1, or the GPU-tuned size for explicitly enabled zero-z mixed refinement")
    parser.add_argument("--gpu-refine", action=argparse.BooleanOptionalAction, default=False,
                        help="Fit 16/32 harmonic candidates on the search GPU (wmax=0). "
                             "Opt-in for all zmax values; CPU refinement is the default")
    parser.add_argument("--rednoise", action="store_true", default=False, help="Enable rednoise de-reddening")
    if crafts:
        parser.add_argument("--fft-sift-policy", choices=("crafts", "period-harmonic", "legacy"),
                            default="crafts",
                            help="crafts: tuned CRAFTS amplitude-SNR cuts (default); "
                                 "period-harmonic: original PMPS trial-scaled cuts; legacy: three Gaussian-sigma bands")
        parser.add_argument("--keep-harmonics", action="store_true",
                            help="Disable native accelsearch harmonic removal; CRAFTS has no additional Python harmonic-family filter, matching GULP")
        parser.add_argument("--dm-merge-bins", type=parse_dm_merge_bins, default=None,
                            help="auto: derive FFT merge tolerance from harmonic powers and search precision; a positive number uses the legacy fixed-bin policy")
        parser.add_argument("--single-dm-false-alarms", type=float, default=1.,
                            help="White-noise false-alarm budget used to estimate sigma thresholds for detections without adjacent DM support (0 rejects isolated detections)")

    # CoherentSearch
    add_coherent_accel_options(parser)
    parser.add_argument("--blocksize", type=int, default=None if crafts else 8192,
                        help="CoherentSearch trial fundamentals per GPU chunk" +
                             (" (default 16384 with --coh, otherwise 8192)" if crafts else ""))
    if not crafts:
        parser.add_argument("--coh", action="store_true", help="Enable GPU CoherentSearch")
    parser.add_argument("--hifreq", type=float, default=None if crafts else 125.0,
                        help="Maximum CoherentSearch trial fundamental in Hz" +
                             (" (standalone --coh only, default 85)" if crafts else ""))
    coherent_thresholds = parser.add_mutually_exclusive_group() if crafts else parser
    coherent_thresholds.add_argument(
        "--coh-sigma", type=float,
        help="Override CoherentSearch sifting with one S/N cut. Standalone --coh defaults to "
             "period/duty-cycle cuts with adjacent DM support. --coh-long defaults to 7 below "
             "100 ms and 6 otherwise."
        if crafts else "Override the default CoherentSearch period/duty-cycle cuts with one S/N cut")
    if crafts:
        coherent_thresholds.add_argument(
            "--coh-period-snr", type=float, nargs=3, metavar=("MSP", "MID", "LONG"),
            help="Sifting S/N for isolated CoherentSearch DM peaks in P < 10 ms, "
                 "10 <= P < 100 ms, and P >= 100 ms. Contiguous DM groups use the lowest of the three cuts.")
        parser.add_argument(
            "--coh-native-period-snr", type=float, nargs=4, metavar=("MSP", "MID", "NORMAL", "SLOW"),
            help="GPU nomination S/N floors for P < 10 ms, 10 <= P < 100 ms, "
                 "100 <= P < 1000 ms, and P >= 1000 ms. Each floor is at least --coh-snr.")
    parser.add_argument("--coh-snr", type=float, default=5.5, help="CoherentSearch detection S/N threshold")

    # FFA Search
    if not crafts:
        parser.add_argument("--ffa", action="store_true", default=False, help="Enable Fast Folding Algorithm (FFA) search")
    add_ffa_config_option(parser)

    # Sifting
    if not crafts:
        parser.add_argument("--sigma", type=float, default=5.0, help="Minimum original ACCEL search sigma for isolated DM detections")
    if not crafts:
        parser.add_argument("--fmin", type=float, default=.05, help="Minimum FFT candidate frequency in Hz")
    if not crafts:
        parser.add_argument("--fmax", type=float, default=1000., help="Maximum FFT candidate frequency in Hz")
    parser.add_argument("--max-cands", type=int, default=0, help="Total raw-fold candidate limit, including FFA (0 = unlimited)")
    parser.add_argument("--min-dm-hits", type=int, default=1, help="Minimum DM detections required for candidate")

    # Folding
    parser.add_argument("--fold", action=argparse.BooleanOptionalAction, default=True, help="Enable or disable candidate folding")
    parser.add_argument("--nsub", type=int, default=None, help="Folding subbands; omitted: select by candidate period")
    parser.add_argument("--npart", type=int, default=None, help="Folding subintegrations; omitted: select by period/duration")
    parser.add_argument("--dat-msp-nbin", type=int, choices=(32, 64), default=32,
                        help="Phase bins for DAT Multi screening at frequency >= 33 Hz; final raw fold unchanged")
    parser.add_argument("--dat-min-cycles", type=float, default=1.,
                        help="Minimum rotations per DAT subintegration when possible; final raw fold unchanged")
    double_fold_help = "Double fold DATs at P >= 100 ms with twice the primary npart. Keep the higher Multi score."
    if crafts:
        double_fold_help = ("Add a second DAT fold for P >= 100 ms. Use twice the primary npart up to 1 s; "
                            "above 1 s use npart=2 (4 if the primary uses 2). "
                            "Keep the higher Multi score.")
    parser.add_argument("--dou-fold", action=argparse.BooleanOptionalAction,
                        default=False, help=double_fold_help)
    parser.add_argument("--nbin", type=int, default=None, help="Folding bins; omitted: select by candidate period")
    parser.add_argument("--runavg", action=argparse.BooleanOptionalAction, default=True, help="Subtract gulp mean before phase folding")
    parser.add_argument("--clfd", type=float, default=2., help="Time CLFD IQR multiplier; <=0 disables")
    add_archive_options(parser)

    # Machine Learning Candidate Screening (Multi/predict.py)
    parser.add_argument("--predict", action=argparse.BooleanOptionalAction, default=True, help="Enable or disable DAT PFD AI screening")
    add_multi_checkpoint_option(parser)
    parser.add_argument("--ml-prob", type=float, default=0.70, help="Probability threshold for AI pulsar selection")
    parser.add_argument("--frac", type=float, default=0.30, help="Probability threshold for preliminary AI screening on .dat folds")
    parser.add_argument("--zaplist", default="", help="PRESTO birdie frequency/width list in the FFT time frame")
    parser.add_argument("--zaplist-frame", choices=("search", "topo"), default="search",
                        help="Input birdie frame: search (unchanged) or topo (convert when --bary)")
    parser.add_argument("--accel-ncpus", type=int, help="OpenMP CPU budget for FFT search, defaults to --pool-size")
    parser.add_argument("--pool-size", type=int, default=8, help="CPU workers for DAT folding, final prepfoldzz and PRESTO single-pulse search")

    add_memory_options(parser)

    # Hardware
    parser.add_argument("--device", type=int, default=0, help="CUDA Device ID")
    parser.add_argument("--devices", type=parse_devices, help="Physical GPU identifiers for one shared-DAT observation, e.g. 1,2")

    if crafts:
        parser.add_argument("--sp-scrunch", nargs=2, type=int, metavar=("TIME", "CHANNELS"),
                            help="Integrate packed 1-bit SIGPROC before --sp-only dedispersion. "
                                 "CHANNELS must be divisible by eight. Coarsens time and frequency resolution.")
        parser.add_argument("--sp-parallel", action=argparse.BooleanOptionalAction, default=True,
                            help="Overlap CPU single-pulse search/diagnostics with standalone --coh; "
                                 "other engines use the sequential path")
        parser.add_argument("--msp-dat-refold", action="store_true",
                            help="Give marginal 1–10 ms FFT candidates with two strong low harmonics "
                                 "a DAT Multi pass at npart=16 and +/-1/T around the ACCEL frequency")
        parser.add_argument("--final-physics-cuts", action="store_true",
                            help="Apply the empirical profile and DM-response cuts with --rm-Multi (default: report only)")
        engines = parser.add_mutually_exclusive_group()
        engines.add_argument("--sp-only", action="store_true",
                             help="Run dedispersion, PRESTO single-pulse search and diagnostics only")
        engines.add_argument("--accel", dest="engine", action="store_const", const="accel",
                             help="Primary search with accelsearch_cu_list")
        engines.add_argument("--coh", dest="engine", action="store_const", const="coh",
                             help="Search only with CoherentSearch when no engine is selected or --coh is given")
        engines.add_argument("--ffa", dest="engine", action="store_const", const="ffa",
                             help="Search only with FFA (automatic octave/bin planning by default)")
        parser.add_argument("--coh-long", action=argparse.BooleanOptionalAction, default=None,
                            help="Search P >= 80 ms with CoherentSearch and sift ACCEL at P < 100 ms; "
                                 "enabled by default for zmax=wmax=0 when --pmax > 0.08 s")
        parser.add_argument("--pmin", type=float, help="Minimum candidate spin period in seconds "
                                                      "(default 0.0013 with --coh, otherwise 0.001)")
        parser.add_argument("--pmax", type=float,
                            help="Maximum search and sifting period (s) when specified, capped at 6.44. "
                                 "By default, search up to 6.44 s and sift standalone --coh up to 6 s.")
        parser.set_defaults(engine="coh", dm_max=1200., periodic_dm_max=1200.,
                            crafts=True, numharm=32, sigma=3.)
        parser.description = "CRAFTS CoherentSearch (DM < 1200) and optional single-pulse search"
    return parser


def main(parser=None, args=None):
    banner()

    parser = build_parser() if parser is None else parser
    args = parser.parse_args() if args is None else args
    # Keep refinement opt-in: CPU2 can overlap the GPU coarse search.
    args.gpu_refine = bool(getattr(args, "gpu_refine", False) and
                           args.wmax == 0 and args.numharm >= 16)
    if not getattr(args, "crafts", False):
        configure_ffa(parser, args, "standard")
    resolve_coherent_accel_options(parser, args)
    sp_only = getattr(args, "sp_only", False)
    scrunch = getattr(args, "sp_scrunch", None)
    if scrunch and (not sp_only or min(scrunch) < 1 or scrunch[1] % 8):
        parser.error("--sp-scrunch requires --sp-only, positive factors, and CHANNELS divisible by eight")
    if sp_only:
        if args.rm_multi or args.fold_dspsr:
            parser.error("--sp-only cannot run periodic folding or --rm-Multi")
        args.searchsinglepulse = True
        args.fold = args.predict = args.accel = args.ffa = args.coh = False
    validate_screening_options(parser, args)
    if args.rad is not None and args.rad <= 0:
        parser.error("--rad must be a positive integer number of channels")
    finite_values = (args.dm_min, args.dm_max, args.ddm, args.sigmacut, args.sigma,
                     args.ml_prob, args.frac, args.iqrm_sigma)
    if not all(math.isfinite(value) for value in finite_values):
        parser.error("Numeric parameters must be finite")
    if not 0 < args.fmin <= args.fmax or not math.isfinite(args.fmax):
        parser.error("Require 0 < --fmin <= --fmax")
    if min(args.gulp, args.sumNsamp, args.batchsize, args.min_dm_hits, args.pool_size) <= 0:
        parser.error("Gulp, downsampling, fold sizes, batch size, pool size and DM hits must be positive")
    if args.gulp % args.sumNsamp or min(args.num_gulps, args.device, args.zmax, args.wmax, args.max_cands) < 0:
        parser.error("Gulp must be divisible by downsampling; limits and device must be non-negative")
    if not 0 <= args.dm_min <= args.dm_max or not 0 <= args.ml_prob <= 1 or not 0 <= args.frac <= 1 or args.iqrm_sigma <= 0:
        parser.error("Invalid DM range, probability threshold, frac, or iqrm-sigma")
    if args.numharm not in (1, 2, 4, 8, 16, 32):
        parser.error("Invalid harmonic count")
    if args.coh and (not math.isfinite(args.hifreq) or args.hifreq <= args.fmin
                     or (args.coh_sigma is not None
                         and (not math.isfinite(args.coh_sigma) or args.coh_sigma <= 0))
                     or not math.isfinite(args.coh_snr) or args.coh_snr <= 0):
        parser.error("Invalid CoherentSearch frequency or significance threshold")
    if not sp_only and not args.accel and not args.ffa and not args.coh:
        parser.error("Enable at least one search method")
    if args.ffa and not HAVE_WARP_GFFA:
        parser.error("--ffa requires the warp_gffa package")
    if not args.fold:
        args.predict = False
    if args.predict and not Path(args.ml_ckpt).is_file():
        parser.error("Requested AI checkpoint is missing; provide --ml-ckpt or use --no-predict")
    if args.accel_ncpus is not None and args.accel_ncpus < 1:
        parser.error("--accel-ncpus must be positive")
    if args.dm_batch is not None and args.dm_batch < 1:
        parser.error("--dm-batch must be positive")
    if args.accel and args.dm_batch is not None and args.dm_batch > 1 and args.wmax != 0:
        parser.error("--dm-batch > 1 requires --wmax 0")
    for path in (args.dmlist, args.zap, args.zaplist):
        if path and not Path(path).is_file():
            parser.error(f"Missing input file: {path}")
    if args.devices:
        if args.ffa or args.fold_dspsr or getattr(args, "crafts", False):
            parser.error("--devices currently supports the standard FFT/Coherent pipeline and native raw folding")
        if args.pool_size < len(args.devices) or (args.accel_ncpus or args.pool_size) < len(args.devices):
            parser.error("CPU budgets must cover every requested GPU")
        os.environ["CUDA_VISIBLE_DEVICES"] = ",".join(args.devices)
        args.device = 0
    cuda_device = selected_cuda_device(args.device)

    input_path = os.path.abspath(args.filename)
    if not os.path.exists(input_path):
        print(f"Error: Input file {input_path} does not exist.")
        sys.exit(1)

    sub_plan = prepare_sub_window(parser, args, input_path)
    base = Path(input_path).stem
    sub_suffix = "_sub" + args.sub_window.replace(":", "-").replace("/", "of") if args.sub_window else ""
    outdir = os.path.abspath(args.outdir if args.outdir else f"./pisces_search_{base}{sub_suffix}")
    if Path(outdir).exists() and any(Path(outdir).iterdir()) and not args.skip_dedisp:
        parser.error(f"Output directory must be empty to avoid mixing runs: {outdir}")
    os.makedirs(outdir, exist_ok=True)
    validate_reused_window(parser, args, outdir)
    Path(outdir, "run_config.json").write_text(json.dumps(vars(args), indent=2), encoding="utf-8")
    if sub_plan is not None:
        write_dspsr_command(args, input_path, outdir, base, sub_plan)

    timing_report = {}
    total_start = time.monotonic()

    print(f"Target Input:       {input_path}")
    print(f"Output Directory:   {outdir}")
    if getattr(args, "dm_precision", False):
        print("\n" + "=" * 72)
        print("[WARNING] High DM precision mode enabled (--dm-precision): 8 decimal places.")
        print("[WARNING] NOTE: Output filenames and format cannot be read by PRESTO default routines!")
        print("=" * 72 + "\n")
    dm_decimals = 8 if getattr(args, "dm_precision", False) else 2
    print(f"DM Range:           [{args.dm_min:.{dm_decimals}f}, {args.dm_max:.{dm_decimals}f}] cm^-3 pc")
    print(f"CUDA Device:        {args.device}")

    # ==================== Stage 1 & 2: Dedispersion ====================
    dedisp_bin = f"{PISCES_HOME}/bin/pulsar_dedisp"
    dedisp_cmd = [
        dedisp_bin, input_path,
        "--dm-min", str(args.dm_min),
        "--dm-max", str(args.dm_max),
        "--sparseness", str(args.sparseness),
        "--tpulse", str(args.tpulse),
        "--gulp", str(args.gulp),
        "--sumNsamp", str(args.sumNsamp),
        "--device", str(args.device),
        "--outdir", outdir
    ]
    dedisp_cmd.extend(dm_grid_options(args))
    if args.bary:
        dedisp_cmd.append("--bary")
    if args.zerodm:
        dedisp_cmd.append("--zerodm")
    if args.iqrm:
        dedisp_cmd.append("--iqrm")
        dedisp_cmd.extend(["--iqrm-sigma", str(args.iqrm_sigma)])
    if args.iqrm_edge:
        dedisp_cmd.append("--iqrm-edge")
    if getattr(args, "invDM", False):
        dedisp_cmd.append("--invDM")
    if args.rad is not None:
        dedisp_cmd.extend(["--rad", str(args.rad)])
    if args.zap:
        dedisp_cmd.extend(["--zap", str(args.zap)])
    dedisp_cmd.extend(["--T", args.time_window])
    if args.num_gulps > 0:
        dedisp_cmd.extend(["--num-gulps", str(args.num_gulps)])
    if getattr(args, "dm_precision", False):
        dedisp_cmd.append("--dm-precision")

    memory_cache = None
    sp_worker = None
    try:
        memory_cache = prepare_pipeline_cache(args, input_path, dedisp_cmd, outdir, timing_report)
        datlist_path = os.path.join(outdir, "datfiles.txt")
        if args.skip_dedisp and os.path.exists(datlist_path):
            print(f"[PIPELINE] >>> Skipping Stage 1 & 2: Reusing existing datfiles manifest: {datlist_path}")
            timing_report["dedispersion_sec"] = 0.0
        else:
            if scrunch:
                from singlepulse_scrunch import integrate_filterbank, expand_search_mask
                with tempfile.TemporaryDirectory(dir=outdir, prefix="sp-input-") as temporary:
                    reduced = Path(temporary) / Path(input_path).name
                    start = time.monotonic()
                    details = integrate_filterbank(args.mem_input or input_path, reduced, *scrunch, args.zap, args.device, args.time_window)
                    timing_report["sp_scrunch_sec"] = time.monotonic() - start
                    dedisp_cmd[1] = str(reduced)
                    dedisp_cmd[dedisp_cmd.index("--T")+1] = "0:1"
                    if args.zap:
                        position = dedisp_cmd.index("--zap")
                        del dedisp_cmd[position:position+2]
                    t_dedisp = run_command(dedisp_cmd, "GPU dedispersion of integrated filterbank")
                    expand_search_mask(outdir, base, args.zap, details)
            else:
                t_dedisp = run_command(dedisp_cmd, "Stage 1 & 2: GPU Dedispersion Pipeline")
            timing_report["dedispersion_sec"] = t_dedisp

            if not os.path.exists(datlist_path):
                print(f"Error: datfiles manifest {datlist_path} was not created.")
                sys.exit(1)

        publish_memory_cache(memory_cache, args, outdir)
        validate_dedispersion_mode(outdir, args.invDM, args.iqrm_edge)
        prepare_search_outputs(args, outdir, base)
        if sub_plan is not None:
            validate_sub_search(sub_plan, outdir)
        dat_files, observation_sec, dat_metadata = read_dat_manifest(datlist_path, include_metadata=True)
        if sp_only:
            run_singlepulse_search(args, dat_files, outdir, base, timing_report)
            cleanup_intermediate_files(outdir, args.not_rm)
            timing_report["total_pipeline_sec"] = time.monotonic() - total_start
            Path(outdir, "pipeline_summary.json").write_text(json.dumps({
                "input_file": input_path, "mode": "singlepulse-only", "dm_trials": len(dat_files),
                "observation_sec": observation_sec, "timing": timing_report, "config": vars(args)}, indent=2))
            return
        all_dat_files = dat_files
        all_datlist_path = datlist_path
        if getattr(args, "periodic_dm_max", None) is not None:
            dat_files = periodic_dat_files(dat_files, args.periodic_dm_max, dat_metadata)
            datlist_path = str(Path(outdir, "periodic_datfiles.txt"))
            Path(datlist_path).write_text("".join(f"{p}\n" for p in dat_files))
            print(f"[PIPELINE] Periodic search: {len(dat_files)}/{len(all_dat_files)} DMs below {args.periodic_dm_max:g}")
        dm_grid = [dat_metadata[path]["dm"] for path in dat_files]
        if getattr(args, "crafts", False):
            args.periodic_dm_min = min(dm_grid)
        sp_workers = singlepulse_parallel_workers(args)
        if sp_workers:
            sp_worker = launch_singlepulse(args, all_datlist_path, outdir, sp_workers)
        # The time-domain search engines consume the original DAT before ACCEL can overwrite it.
        raw_ffa = []
        if args.ffa:
            started = time.monotonic()
            records = run_gpu_ffa([str(p.with_suffix(".inf")) for p in dat_files],
                                  device_id=args.device, outdir=outdir,
                                  **ffa_search_options(args))
            raw_ffa = [candidate_from_ffa(item) for item in records]
            timing_report["ffa_search_sec"] = time.monotonic() - started
        raw_coherent = []
        if args.coh:
            from coherent_search import run_gpu_coherent_search
            started = time.monotonic()
            coh_period_min = getattr(args, "coh_period_min", 1 / args.hifreq)
            inf_metadata = {path.with_suffix(".inf"): dat_metadata[path] for path in dat_files}
            coherent_runner = run_gpu_coherent_search
            coherent_device = args.device
            if getattr(args, "devices", None):
                coherent_runner = lambda files, **options: run_coherent_shards(files, args.devices, **options)
                coherent_device = 0
            raw_coherent = coherent_runner(
                [str(path) for path in inf_metadata],
                period_min=coh_period_min, period_max=1 / args.fmin,
                **coherent_accel_options(args),
                fundamental_max=args.hifreq,
                snr_threshold=args.coh_snr, device_id=coherent_device,
                nharms=120, maxdecim=12,
                blocksize=args.blocksize,
                outdir=str(Path(outdir, "candidates", "coherent")),
                zaplist=args.zaplist, inf_metadata=inf_metadata,
                limit_spin_frequency=getattr(args, "crafts", False),
                cache_chunks=getattr(args, "engine", None) == "coh" and getattr(args, "crafts", False),
                duplicate_bins=CRAFTS_COH_DUPLICATE_BINS if getattr(args, "crafts", False) else None,
                period_snr_thresholds=getattr(args, "coh_native_period_snr", None),
                **({"cpu_threads": 1} if sp_workers else {}))
            timing_report["coherent_search_sec"] = time.monotonic() - started
        effective_z, effective_w = effective_search_limits(args.zmax, args.wmax)
        if args.accel:
            accel_cmd = [f"{PISCES_HOME}/bin/accelsearch_cu_list", "-zmax", str(args.zmax),
                         "-wmax", str(args.wmax), "-numharm", str(args.numharm),
                         "-sigma", str(args.sigmacut), "-batchsize", str(args.batchsize),
                         "-ncpus", str(args.accel_ncpus or args.pool_size), "-list", datlist_path]
            if args.dm_batch is not None:
                accel_cmd.extend(["-dmbatch", str(args.dm_batch)])
            if args.gpu_refine:
                accel_cmd.append("-gpu-refine")
            if args.zaplist:
                accel_cmd.extend(["-zaplist", os.path.abspath(args.zaplist)])
            if getattr(args, "keep_harmonics", False):
                accel_cmd.append("-noharmremove")
            if args.rednoise:
                accel_cmd.append("-rednoise-dat")
            if getattr(args, "devices", None):
                timing_report["accelsearch_sec"] = run_accel_shards(
                    accel_cmd, dat_files, args.devices, outdir, args.accel_ncpus or args.pool_size)
            else:
                timing_report["accelsearch_sec"] = run_command(accel_cmd, "FFT acceleration search",
                                                                {"CUDA_VISIBLE_DEVICES": cuda_device})
        started = time.monotonic()
        coh_long = getattr(args, "coh_long", False)
        fft_period_max = 1 / args.fmin
        if coh_long:
            # PRESTO's long-period limit is inclusive.
            fft_period_max = min(fft_period_max, math.nextafter(CRAFTS_ACCEL_MAX_PERIOD, 0.))
        msp_refolds = []
        raw_fft = parse_accel_directory(outdir, args.zmax, args.wmax, dat_files, allow_missing=True) if args.accel else []
        fft_sifted = sift_fft_candidates(raw_fft, sigma=args.sigma,
                                         period_min=1 / args.fmax, period_max=fft_period_max,
                                         min_dm_hits=args.min_dm_hits, observation_sec=observation_sec, dm_grid=dm_grid,
                                         keep_harmonics=True,
                                         **({"period_sigmas": args.fft_period_sigmas,
                                             "fft_sift_policy": args.fft_sift_policy,
                                             "dm_merge_bins": args.dm_merge_bins,
                                             "msp_refolds": msp_refolds if args.msp_dat_refold else None,
                                             "single_dm_false_alarms": args.single_dm_false_alarms,
                                             "search_trials": args.numharm.bit_length() *
                                                              (effective_z + 1) * (effective_w // 10 + 1)}
                                            if getattr(args, "crafts", False) else
                                            {"dm_component_admission": True,
                                             "search_trials": args.numharm.bit_length() *
                                                              (effective_z + 1) * (effective_w // 10 + 1)}))
        ffa_sift_floor = args.ffa_snr
        if ffa_sift_floor is None:
            ffa_sift_floor = 6.5 if args.ffa_auto_segments else min(row[-1] for row in args.ffa_segments)
        ffa_sifted = sift_candidates(raw_ffa, min_sigma=ffa_sift_floor,
                                     period_min=args.ffa_pmin, period_max=args.ffa_pmax,
                                     min_dm_hits=args.min_dm_hits, observation_sec=observation_sec, dm_grid=dm_grid,
                                     accel_step=args.ffa_da)
        coherent_sifted = []
        if args.coh:
            coherent_cuts = {"accel_step": None if args.adaptive_accel else args.da}
            if getattr(args, "crafts", False):
                coherent_cuts.update(period_sigmas=args.coh_period_sigmas, split_dm_gaps=True,
                                     cluster_bins=CRAFTS_COH_DUPLICATE_BINS)
                if args.coh_period_snr is not None:
                    coherent_cuts.update(single_dm_period_sigmas=args.coh_period_snr,
                                         period_sigma_edges=CRAFTS_COH_PERIOD_EDGES)
            coherent_sifted = sift_coherent_candidates(
                raw_coherent, search_snr=args.coh_snr, min_sigma=args.coh_sigma,
                profile_sift=getattr(args, "coh_profile_sift", False),
                period_min=coh_period_min, period_max=getattr(args, "coh_sift_period_max", 1 / args.fmin),
                min_dm_hits=args.min_dm_hits, observation_sec=observation_sec,
                dm_grid=dm_grid, **coherent_cuts)
        sifted = limit_ffa_candidates(fft_sifted + ffa_sifted + coherent_sifted, args.ffa_max_cands)
        record_candidate_frames(args, sifted)
        reconcile_after_dat = coh_long and args.fold
        if reconcile_after_dat:
            for index, cand in enumerate(sifted, 1):
                cand.cand_id = index
        else:
            sifted = merge_search_candidates(sifted, observation_sec, dm_grid, same_spin_only=coh_long)
        if msp_refolds:
            record_candidate_frames(args, msp_refolds)
            for index, cand in enumerate(msp_refolds, len(sifted) + 1):
                cand.cand_id = index
            report_period_counts("MSP DAT refold shortlist", (cand.period for cand in msp_refolds))
        for candidate in sifted:
            fold_bins = args.nbin or (32 if candidate.period < .03 else 64 if candidate.period < .4 else 512)
            if args.fold and candidate.fold_phase_error_bound > 0.25 / fold_bins:
                print(f"[PIPELINE] Warning: FFA a={candidate.accel:.9g} m/s^2, "
                      f"P={candidate.period:.9g}s has cubic-fold phase error bound "
                      f"{candidate.fold_phase_error_bound:.6g} cycles, above a quarter "
                      "of a phase bin. Shorter observations or an exact inverse-warp "
                      "fold are required to guarantee that phase budget.")
        cands_txt = Path(outdir, "candidates.txt")
        all_sifted = sifted + msp_refolds
        save_candidates(all_sifted, cands_txt, Path(outdir, "candidates.json"), dm_decimals=dm_decimals)
        fold_cands_txt = Path(outdir, "fold_candidates.txt")
        save_candidates(all_sifted, fold_cands_txt)
        timing_report["sifting_sec"] = time.monotonic() - started
        print(f"Retained {len(all_sifted)} candidates; FFT uncapped, FFA budget={args.ffa_max_cands} (0=unlimited)")

        # Join before CPU folding, final scoring or any cleanup touches the
        # observation products. A failed worker must not trigger DAT deletion.
        singlepulse_plot = None
        if sp_worker is not None:
            singlepulse_plot = finish_singlepulse(sp_worker, outdir, base, timing_report)
            sp_worker = None
        pfd_mapping = {}
        fold_input = args.mem_input or input_path
        screening_options = {"coherent_dm_grid": dm_grid} if reconcile_after_dat else {}
        if msp_refolds:
            screening_options["msp_refolds"] = msp_refolds
        top_candidates, top_scores = process_candidates(
            args, sifted, fold_input, outdir, base, observation_sec, cuda_device,
            timing_report, dm_decimals, **screening_options)
        release_native_cache(memory_cache)
        if singlepulse_plot is None:
            singlepulse_plot = run_singlepulse_search(args, all_dat_files, outdir, base, timing_report)
        if args.rm_multi:
            started = time.monotonic()
            finalize_multi_outputs(args, outdir, singlepulse_plot, cuda_device)
            timing_report["final_screening_sec"] = time.monotonic() - started
            timing_report["total_pipeline_sec"] = time.monotonic() - total_start
            print(f"[PIPELINE] Stage timings (s): {json.dumps(timing_report)}", flush=True)
            return
        cleanup_intermediate_files(outdir, args.not_rm)
        timing_report["total_pipeline_sec"] = time.monotonic() - total_start
        summary_path = Path(outdir, "pipeline_summary.json")
        summary_path.write_text(json.dumps({"input_file": input_path, "outdir": outdir,
                                "candidates_found": len(all_sifted),
                                "ai_selected": (len(top_scores) if args.fold_dspsr else
                                                sum(s["prob"] > args.ml_prob for s in top_scores)),
                       "ffa_direct": 0 if args.fold_dspsr else sum(c.cand_type == "FFA" for c in top_candidates),
                       **({"physical_selected": len(top_candidates)} if args.fold_dspsr else {}),
                                "timing": timing_report, "config": vars(args)}, indent=2), encoding="utf-8")
        selection = "passed physical screening" if args.fold_dspsr else "above AI threshold"
        print(f"PISCES complete: {len(all_sifted)} candidates, {len(top_candidates)} {selection}. {summary_path}")
    finally:
        try:
            if sp_worker is not None and sp_worker.poll() is None:
                # The worker owns a separate process group, including its CPU pool.
                # Stop it before releasing files when the main pipeline fails.
                try:
                    os.killpg(sp_worker.pid, signal.SIGTERM)
                    sp_worker.wait(timeout=10)
                except ProcessLookupError:
                    sp_worker.wait()
                except subprocess.TimeoutExpired:
                    os.killpg(sp_worker.pid, signal.SIGKILL)
                    sp_worker.wait()
        finally:
            if memory_cache is not None:
                memory_cache.close()


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, RuntimeError, subprocess.CalledProcessError) as exc:
        print(f"PISCES failed: {exc}", file=sys.stderr)
        sys.exit(1)
