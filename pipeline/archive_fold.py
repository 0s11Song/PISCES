"""DSPSR folding, CLFD archive cleaning and PDMP screening for PISCES."""

import json
import math
import re
import shutil
import subprocess
import time
from collections import defaultdict
from bisect import bisect_left
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import mkdtemp

from psrfits import psrfits_subint
from memory_cache import cache_process_options
from sift_sengar import (DEFAULT_SCREENING_CONFIG, load_screening_policy, screening_policy_details,
                         sift_sengar, write_candidate_tables)
from sifter import candidate_budget, read_inf_metadata, save_candidates


PDMP_MAX_AXIS_TRIALS = 61
PDMP_MIN_DM = 2.0


def add_archive_options(parser):
    parser.add_argument("--fold-dspsr", "--dspsr-fold", action="store_true",
                        help="Screen DAT folds with Multi, then run DSPSR, CLFD, PDMP and Sengar screening")
    parser.add_argument("--dspsr-cpu", action="store_true", help="Use CPU DSPSR folding")
    parser.add_argument("--dspsr-batch-size", type=int, default=16, help="Maximum candidates per DSPSR pass")
    parser.add_argument("--dspsr-layout", choices=("legacy", "adaptive"), default="legacy",
                        help="Archive phase/time layout; adaptive limits subints by the number of observed periods")
    parser.add_argument("--pdmp-mode", choices=("coarse", "full", "adaptive"), default="coarse",
                        help="Period/DM trial grid resolution")
    parser.add_argument("--pdmp-mc", type=int, default=None,
                        help="Maximum PDMP frequency channels (0 keeps all; adaptive mode selects automatically if omitted)")
    parser.add_argument("--pdmp-ms", type=int, default=0,
                        help="Maximum PDMP subintegrations (0 retains the archive layout)")
    parser.add_argument(
        "--min-fold-snr", type=float,
        help="Ordinary PDMP S/N override; the packaged YAML uses 7.8 and specialized floors of 9.5/9.2")
    parser.add_argument("--min-fold-dm", type=float, help="Minimum optimized DM (pc/cm^3) for physical screening")
    parser.add_argument("--screening-config", default=str(DEFAULT_SCREENING_CONFIG),
                        help="YAML post-fold thresholds; otherwise use the packaged CRAFTS Paper-pass policy")


def validate_archive_options(parser, args):
    if not getattr(args, "fold_dspsr", False):
        return
    if not args.fold or args.rm_multi or args.invDM:
        parser.error("--fold-dspsr requires folding, forward dedispersion, and physical screening in place of --rm-Multi")
    if args.dspsr_batch_size < 1:
        parser.error("Require --dspsr-batch-size >= 1")
    for name in ("pdmp_mc", "pdmp_ms"):
        value = getattr(args, name)
        if value is not None and (value < 0 or value == 1):
            parser.error(f"Require --{name.replace('_', '-')} either 0 or >= 2")
    try:
        args.screening_policy = load_screening_policy(
            args.screening_config, args.min_fold_snr, args.min_fold_dm)
        args.min_fold_snr = args.screening_policy["ordinary_min_fold_snr"]
        args.min_fold_dm = args.screening_policy["min_fold_dm"]
    except (OSError, ValueError, TypeError) as exc:
        parser.error(str(exc))
    missing = [tool for tool in ("dspsr", "clfd", "pdmp") if shutil.which(tool) is None]
    if missing:
        parser.error("--fold-dspsr needs the PISCES archive tools: " + ", ".join(missing))
    args.cache_stokes = False


def archive_observation(args, input_path, outdir, read_metadata):
    """Reproduce the search's raw sample range and use its pre-barycentric length."""
    from astropy.coordinates import Angle
    from astropy import units as u

    path = Path(input_path)
    metadata = read_metadata(path, args.gulp, 0, args.sumNsamp, "0:1")
    if metadata["nchans"] < 2:
        raise ValueError("PDMP dispersion searches require at least two raw frequency channels")
    fits_input = path.suffix.lower() in (".fits", ".fit", ".sf")
    telescope = None
    if fits_input:
        from astropy.io import fits

        ra, dec = metadata.get("pisces_ra"), metadata.get("pisces_dec")
        with fits.open(path, memmap=True) as hdus:
            refdm = psrfits_subint(hdus).header.get("CHAN_DM", hdus[0].header.get("CHAN_DM", 0))
        coords_present = ra not in (None, "", "Unknown") and dec not in (None, "", "Unknown")
    else:
        def sigproc_angle(value):
            magnitude = abs(value)
            major, remainder = divmod(magnitude, 10000)
            minutes, seconds = divmod(remainder, 100)
            return math.copysign(major + minutes / 60 + seconds / 3600, value)

        coords_present = "src_raj" in metadata and "src_dej" in metadata
        ra = sigproc_angle(metadata.get("src_raj", 0.0))
        dec = sigproc_angle(metadata.get("src_dej", 0.0))
        refdm = metadata.get("refdm", 0)
        # SIGPROC telescope IDs recognized by PISCES and absent in DSPSR's table.
        telescope = {9: "ATA", 20: "CHIME", 21: "FAST", 65: "KAT-7"}.get(metadata.get("telescope_id"))
        if metadata.get("barycentric") or metadata.get("pulsarcentric"):
            raise ValueError("DSPSR folding requires topocentric raw input")
    if refdm != 0:
        raise ValueError(f"DSPSR physical-DM search requires raw undedispersed data (reference DM={refdm})")
    if args.bary and not coords_present:
        raise ValueError("Barycentric DSPSR folding requires raw pointing coordinates")
    ra = Angle(ra if coords_present else 0, unit=u.hourangle).to_string(unit=u.hourangle, sep=":", pad=True, precision=8)
    dec = Angle(dec if coords_present else 0, unit=u.deg).to_string(unit=u.deg, sep=":", pad=True, alwayssign=True, precision=7)

    frame = json.loads(Path(outdir, "dedispersion_frame.json").read_text())
    total = metadata["nsamples"]
    first, last = map(float, args.time_window.split(":"))
    start, stop = math.floor(total * first), math.ceil(total * last)
    dt = metadata["tsamp"]
    raw_samples = frame["input_samples"] * args.sumNsamp
    epoch = metadata["tstart"] + start * dt / 86400.0
    if not 0 < raw_samples <= stop - start or abs(epoch - frame["topo_epoch_mjd"]) > 1e-9:
        raise ValueError("DSPSR window differs from the recorded search input span")

    fch1, foff, nchan = metadata["fch1"], metadata["foff"], metadata["nchans"]
    low, high = sorted((fch1, fch1 + (nchan - 1) * foff))
    band_low, band_high = low - abs(foff) / 2, high + abs(foff) / 2
    return {"start_s": start * dt, "duration_s": raw_samples * dt, "sample_time_s": dt, "epoch_mjd": epoch,
            "fits_epoch_mjd": metadata["tstart"] if fits_input else None, "telescope_override": telescope,
            "ra": ra, "dec": dec, "fch1": fch1, "foff": foff, "nchan": nchan,
            "band_low_mhz": band_low, "band_high_mhz": band_high,
            "delay_s_per_dm": 4148.808 * (low**-2 - high**-2),
            "pdmp_delay_s_per_dm": 4148.808 * (band_low**-2 - band_high**-2)}


def archive_command(command, directory, log_name):
    log = directory / log_name
    with log.open("w") as stream:
        stream.write("# " + json.dumps([str(arg) for arg in command]) + "\n")
        stream.flush()
        result = subprocess.run(command, cwd=directory, stdout=stream, stderr=subprocess.STDOUT,
                                **cache_process_options(command))
    if result.returncode:
        raise RuntimeError(f"{command[0]} exited with status {result.returncode}. See {log}")
    return log


def channel_dispersion_smear(dm, low_mhz, high_mhz, nchan):
    """Worst (lowest-frequency) channel dispersion delay in seconds."""
    channel_width = (high_mhz - low_mhz) / nchan
    return 4148.808 * dm * (low_mhz**-2 - (low_mhz + channel_width)**-2)


def effective_pulse_width(period_s, nbins, sample_time_s, dm, duty_cycle, low_mhz, high_mhz, nchan):
    """Estimate a resolvable pulse width, including native-channel smearing."""
    duty = duty_cycle if duty_cycle is not None and 0 < duty_cycle < 0.5 else 0.027
    native_smear = channel_dispersion_smear(dm, low_mhz, high_mhz, nchan)
    # Native dispersion smearing is irreversible; subsequent scrunch limits
    # depend on the *residual* DM, not this total DM.
    return min(0.5 * period_s, max(duty * period_s, period_s / nbins, sample_time_s, native_smear))


def adaptive_subints(period_s, duration_s, width_s, phase_error, override=None):
    """Resolve expected residual drift, without cutting subints below a spin."""
    required = max(16, math.ceil(2 * phase_error * period_s / width_s))
    # Quantize to a few layouts so candidates can still share DSPSR passes.
    target = 16 if required <= 16 else (32 if required <= 32 else 64)
    max_subints = max(1, min(64, math.floor(duration_s / period_s)))
    return min(override or target, max_subints)


def prepare_fold(args, candidate, rank, observation, observation_sec, directory, derive_spin):
    f0, f1, f2 = derive_spin(candidate, observation_sec)
    period_ms = 1000 / f0
    subints, bins = (64, 32) if period_ms < 33 else ((32, 64) if period_ms < 100 else (16, 128))
    nbins = args.nbin or bins
    nsub = args.npart or subints
    length = max(1.0, observation["duration_s"] / nsub)
    if args.dspsr_layout == "adaptive":
        period_s = period_ms / 1000
        duration_s = observation["duration_s"]
        width_s = effective_pulse_width(
            period_s, nbins, observation["sample_time_s"], candidate.dm,
            candidate.coherent_duty_cycle, observation["band_low_mhz"],
            observation["band_high_mhz"], observation["nchan"])
        frequency_error = candidate.frequency_error_bins
        if frequency_error is None or not math.isfinite(frequency_error) or frequency_error <= 0:
            frequency_error = 0.5
        phase_error_estimate = frequency_error * duration_s / (candidate.observation_sec or observation_sec)
        phase_error_estimate += candidate.fold_phase_error_bound
        nsub = adaptive_subints(period_s, duration_s, width_s, phase_error_estimate, args.npart)
        length = duration_s / nsub
    epoch = candidate.candidate_epoch_mjd
    if epoch is None or not math.isfinite(epoch):
        raise ValueError("missing search DAT spin epoch")
    ra, dec = observation["ra"], observation["dec"]
    source = f"J{ra[:2]}{ra[3:5]}_{rank:06d}" if args.bary else f"cand_{rank:06d}"
    if args.bary:
        model, option = directory / "fold.par", "-E"
        model.write_text(f"PSR {source}\nRAJ {ra}\nDECJ {dec}\nPEPOCH {epoch:.15f}\n"
                         f"F0 {f0:.17g}\nF1 {f1:.17g}\nF2 {f2:.17g}\nDM {candidate.dm:.12g}\n")
    else:
        acceleration = -299792458.0 * f1 / f0
        model, option = directory / "fold.predictor", "-P"
        text = (f"SOURCE: {source}\nRA: {ra}\nDEC: {dec}\nDM: {candidate.dm:.12g}\n"
                f"EPOCH: {epoch:.15f}\nPERIOD: {1 / f0:.17g}\nACC: {acceleration:.17g}\n")
        if f2:
            text += f"F2: {f2:.17g}\n"
        model.write_text(text)
    phase_error = candidate.fold_phase_error_bound
    if phase_error > 0.25 / nbins:
        raise ValueError(f"model phase error bound {phase_error:.4g} cycles exceeds 1/4 bin; shorten the window")
    return source, model, option, nbins, nsub, length, period_ms, phase_error


def pdmp_grid(period_s, duration_s, delay_s_per_dm, nbins, mode):
    """Preserve the legacy coarse/full warp_gffa lattice."""
    if mode not in ("coarse", "full"):
        raise ValueError(f"Unsupported legacy PDMP mode: {mode}")
    half_period_us = 1e6 * period_s**2 / duration_s
    period_ms = period_s * 1000
    if period_ms < 15:
        half_dm = min(35, max(8, 3.5 * period_ms))
    elif period_ms < 300:
        half_dm = 25
    else:
        half_dm = 30
    if period_ms >= 100:
        half_dm = max(half_dm, 0.15 * period_s / delay_s_per_dm)
    if mode == "coarse":
        return half_period_us, half_period_us / 15, half_dm * 1.05, half_dm / 5
    dm_step = half_dm / 25
    if period_ms >= 100:
        dm_step = min(dm_step, period_s / (2 * nbins * delay_s_per_dm))
    return half_period_us, min(half_period_us / 25, half_period_us / nbins), half_dm, dm_step


def seed_dm_half_range(dm, trials):
    """Half of the largest adjacent step at this exact search DM."""
    if len(trials) < 2:
        return 0.0
    index = bisect_left(trials, dm)
    if index < len(trials) and trials[index] == dm:
        neighbours = trials[max(0, index - 1):index + 2]
        return max(abs(dm - neighbour) for neighbour in neighbours) / 2
    if 0 < index < len(trials):
        return (trials[index] - trials[index - 1]) / 2
    return 0.0


def adaptive_pdmp_grid(period_s, duration_s, delay_s_per_dm, nbins, dm, seed_half_dm, width_s):
    """Build a centred PDMP lattice with at most 61 actual trials per axis.

    PDMP uses ceil(2*range/step) DM trials, but one extra period endpoint.
    Choose explicit counts rather than relying on floating point ceil at an
    integer boundary. The physical limits apply to the evaluated coordinates.
    """
    max_side = (PDMP_MAX_AXIS_TRIALS - 1) // 2
    smear_step = max(period_s / (2 * nbins), 0.25 * width_s)
    half_period = 0.9 * 1e6 * period_s**2 / duration_s
    desired_ps = 1e6 * period_s * smear_step / duration_s
    period_side = min(max_side, max(1, math.ceil(half_period / desired_ps)))
    ps = half_period / period_side
    pr = (period_side - 0.25) * ps

    # A 90% retained-S/N width scale is a local-search heuristic, not a
    # universal detection threshold. Cover at least the source DM cell.
    duty = width_s / period_s
    limit_width = period_s * duty / (0.9**2 * (1 - duty) + duty)
    width_half_dm = math.sqrt(max(0, limit_width**2 - width_s**2)) / delay_s_per_dm
    desired_ds = smear_step / delay_s_per_dm
    budget_half_dm = max_side * desired_ds
    half_dm = min(width_half_dm, budget_half_dm)
    if dm > PDMP_MIN_DM:
        half_dm = min(half_dm, dm - PDMP_MIN_DM)
    half_dm = max(seed_half_dm, half_dm)
    # Retain interior points even when the zero-DM guard narrows the window.
    dm_side = min(max_side, max(3, math.ceil(half_dm / desired_ds)))
    ds = half_dm / dm_side

    # Even when the seed cell crosses DM=0, never evaluate a negative DM.
    # Shift the lattice to retain the seed and the positive-DM coverage.
    dm_left = min(dm_side, math.floor(dm / ds + 1e-12))
    dm_trials = dm_left + dm_side + 1
    dm_offset = (dm_trials // 2 - dm_left) * ds
    dr = (dm_trials - 0.5) * ds / 2
    return {"pr": pr, "ps": ps, "dr": dr, "ds": ds, "do": dm_offset,
            "period_half_range_us": half_period, "dm_half_range": half_dm,
            "dm_left": dm_left, "dm_trials": dm_trials, "period_trials": 2 * period_side + 1,
            "dm_width_half_range": width_half_dm, "dm_seed_half_range": seed_half_dm,
            "dm_budget_half_range": budget_half_dm,
            "dm_step_limited": ds > desired_ds * (1 + 1e-12),
            "period_step_limited": ps > desired_ps * (1 + 1e-12)}


def adaptive_pdmp_channels(nchan, low_mhz, high_mhz, residual_dm, width_s, period_s, nbins):
    """Use an actual channel divisor that preserves residual-DM resolution."""
    smear_limit = min(0.5 * width_s, period_s / nbins)
    # PSRCHIVE fscrunch_to_nchan requires an exact divisor of the archive.
    for channels in range(min(32, nchan), nchan + 1):
        if nchan % channels:
            continue
        smear = channel_dispersion_smear(residual_dm, low_mhz, high_mhz, channels)
        if smear <= smear_limit or channels == nchan:
            return channels


def optimize_archive(args, observation, row, archive):
    directory = archive.parent
    started = time.monotonic()
    try:
        period_s = row["fold_period_ms"] / 1000
        centre_dm = row["search_dm"]
        dm_offset = 0.0
        max_channels = args.pdmp_mc
        max_subints = args.pdmp_ms
        adaptive = args.pdmp_mode == "adaptive"
        if adaptive or max_subints:
            import psrchive

            data = psrchive.Archive_load(str(archive))
            nsub, nchan, nbins = data.get_nsubint(), data.get_nchan(), data.get_nbin()
            if max_subints and max_subints >= nsub:
                max_subints = 0
            row.update(archive_nsub=nsub, archive_nchan=nchan, archive_nbin=nbins,
                       pdmp_period_searchable=nsub > 1)
        if adaptive:
            period_s = data.get_Integration(nsub // 2).get_folding_period()
            duration_s = data.integration_length()
            centre_dm = data.get_dispersion_measure()
            centre = data.get_centre_frequency()
            bandwidth = abs(data.get_bandwidth())
            low, high = centre - bandwidth / 2, centre + bandwidth / 2
            delay = 4148.808 * (low**-2 - high**-2)
            width = effective_pulse_width(period_s, nbins, observation["sample_time_s"],
                                          centre_dm, row.get("search_duty_cycle"), low, high, nchan)
            spec = adaptive_pdmp_grid(period_s, duration_s, delay, nbins, centre_dm,
                                      row.get("seed_dm_half_range", 0.0), width)
            grid = (spec["pr"], spec["ps"], spec["dr"], spec["ds"])
            dm_offset = spec["do"]
            recommended_channels = adaptive_pdmp_channels(nchan, low, high, spec["dm_half_range"],
                                                          width, period_s, nbins)
            if max_channels is None:
                max_channels = recommended_channels
            elif max_channels:
                # Explicit maximum overrides the automatic target, but must
                # still correspond to a valid PSRCHIVE scrunch factor.
                max_channels = max(ch for ch in range(1, min(max_channels, nchan) + 1) if nchan % ch == 0)
                if max_channels < 2:
                    raise ValueError("Requested PDMP channel limit has no valid divisor >= 2")
            used_channels = max_channels or nchan
            if used_channels == nchan:
                max_channels = 0
            channel_smear = channel_dispersion_smear(spec["dm_half_range"], low, high, used_channels)
            channel_smear_limit = min(0.5 * width, period_s / nbins)
            row.update(pdmp_width_estimate_s=width, pdmp_reference_dm=centre_dm,
                       pdmp_reference_period_s=period_s, pdmp_duration_s=duration_s,
                       pdmp_band_low_mhz=low, pdmp_band_high_mhz=high,
                       pdmp_target_period_half_range_us=spec["period_half_range_us"],
                       pdmp_target_dm_half_range=spec["dm_half_range"],
                       pdmp_dm_width_half_range=spec["dm_width_half_range"],
                       pdmp_dm_budget_half_range=spec["dm_budget_half_range"],
                       pdmp_dm_step_limited=spec["dm_step_limited"],
                       pdmp_period_step_limited=spec["period_step_limited"],
                       pdmp_nchan=used_channels, pdmp_recommended_nchan=recommended_channels,
                       pdmp_residual_channel_smear_s=channel_smear,
                       pdmp_residual_channel_smear_limit_s=channel_smear_limit,
                       pdmp_channel_resolution_limited=channel_smear > channel_smear_limit)
        else:
            grid = pdmp_grid(period_s, observation["duration_s"], observation["pdmp_delay_s_per_dm"],
                             row["nbins"], args.pdmp_mode)
        precision = ".17g" if adaptive else ".10g"
        pr, ps, dr, ds = (format(parameter, precision) for parameter in grid)
        command = ["pdmp", "-f", "-po", "0", "-do", f"{dm_offset:.17g}", "-pr", pr, "-ps", ps,
                   "-dr", dr, "-ds", ds, "-g", "pdmp.png/png"]
        if max_channels:
            command.extend(["-mc", str(max_channels)])
        if max_subints:
            command.extend(["-ms", str(max_subints)])
        if adaptive or args.pdmp_ms:
            row["pdmp_nsub"] = math.ceil(nsub / math.ceil(nsub / max_subints)) if max_subints else nsub
        stdout = archive_command([*command, archive.name], directory, "pdmp.log").read_text()
        plot = directory / "pdmp.png"
        if not plot.stat().st_size:
            raise ValueError("PDMP produced an empty diagnostic plot")
        epoch, bary_period, period_err, dm, dm_err, width_ms, snr = map(
            float, (directory / "pdmp.per").read_text().splitlines()[-1].split()[:7])
        topocentric_period = float(re.search(r"Best TC Period \(ms\)\s*=\s*(\S+)", stdout)[1])
        grid = re.search(r"\bDM:\s*(\d+)\s+P1:\s*\d+\s+P0:\s*(\d+)", stdout)
        dm_trials, period_trials = int(grid[1]), int(grid[2]) + 1
        pdot_match = re.search(r"Best Pdot\s*=\s*(\S+)", stdout)
        pdot = float(pdot_match[1]) if pdot_match else 0.0
        if not all(map(math.isfinite, (epoch, bary_period, topocentric_period, period_err,
                                       dm, dm_err, snr, width_ms, pdot))) or min(bary_period, topocentric_period) <= 0:
            raise ValueError("PDMP returned invalid fitted parameters")
        ds, ps = float(ds), float(ps)
        low_dm = centre_dm + dm_offset - ds * (dm_trials // 2)
        high_dm = low_dm + ds * (dm_trials - 1)
        # Use the reported corrections for boundary detection: pdmp.per
        # rounds DM to three decimals and can lose a narrow grid's position.
        dm_correction = re.search(r"Best DM\s*=\s*\S+\s+Correction\s*=\s*(\S+)", stdout)
        period_correction = re.search(r"Best TC Period \(ms\)\s*=\s*\S+\s+Correction \(ms\)\s*=\s*(\S+)", stdout)
        dm_delta = float(dm_correction[1]) if dm_correction else dm - centre_dm
        dm_index = round((dm_delta - dm_offset) / ds + dm_trials // 2)
        hit_dm_edge = dm_index in (0, dm_trials - 1)
        # Preserve the original screening policy's two outer bins.
        edge = dm_index in (0, 1, dm_trials - 2, dm_trials - 1)
        if not adaptive:
            edge = round((dm - low_dm) / ds) in (0, 1, dm_trials - 2, dm_trials - 1)
        p_edge = None
        if period_correction:
            p_delta_us = 1000 * float(period_correction[1])
            p_index = round(p_delta_us / ps + (period_trials - 1) // 2)
            ref_period_us = topocentric_period * 1000 - p_delta_us
            p_low = ref_period_us - ((period_trials - 1) // 2) * ps
            row.update(pdmp_period_grid_low_us=p_low,
                       pdmp_period_grid_high_us=p_low + (period_trials - 1) * ps)
            p_edge = period_trials > 2 and p_index in (0, period_trials - 1)
        if adaptive and (dm_trials != spec["dm_trials"] or period_trials > PDMP_MAX_AXIS_TRIALS
                         or (row["pdmp_nsub"] > 1 and period_trials != spec["period_trials"])):
            raise ValueError("PDMP actual lattice differs from the adaptive grid")
        row.update(status="success", pdmp_snr=snr, pdmp_dm=dm, pdmp_dm_error=dm_err,
                   pdmp_period_bary_ms=bary_period, pdmp_period_topo_ms=topocentric_period,
                   pdmp_period_error_ms=period_err, pdmp_epoch_bary_mjd=epoch,
                   pdmp_pdot=pdot,
                   pdmp_mode=args.pdmp_mode, pdmp_time_s=time.monotonic() - started,
                   pdmp_period_half_range_us=float(pr), pdmp_period_step_us=ps,
                   pdmp_dm_half_range=float(dr), pdmp_dm_step=ds,
                   pdmp_dm_offset=dm_offset, pdmp_hit_p_edge=p_edge, pdmp_hit_dm_edge=hit_dm_edge,
                   dm_grid_low=low_dm, dm_grid_high=high_dm, dm_trials=dm_trials,
                   period_trials=period_trials, dm_boundary=edge,
                   dm_unconstrained=edge or not 0 < dm_err < (high_dm - low_dm) / 2,
                   duty_cycle=width_ms / bary_period, archive=str(archive), plot=str(plot))
    except (OSError, RuntimeError, ValueError, IndexError, TypeError) as exc:
        row.update(status="pdmp_failed", reason=str(exc))


def read_zap_channels(path):
    channels = set()
    text = " ".join(line.split("#", 1)[0] for line in Path(path).read_text().splitlines())
    for token in text.replace(",", " ").split():
        first, separator, last = token.partition(":")
        lo = int(first)
        hi = int(last) if separator else lo
        if lo < 0 or hi < lo:
            raise ValueError(f"Invalid channel range {token!r} in {path}")
        channels.update(range(lo, hi + 1))
    return channels


def apply_channel_mask(raw, channels, observation):
    import numpy as np
    import psrchive

    archive = psrchive.Archive_load(str(raw))
    frequencies = archive.get_frequencies()
    nchan = observation["nchan"]
    expected = observation["fch1"] + observation["foff"] * np.arange(nchan)
    tolerance = abs(observation["foff"]) / 4
    if frequencies.size != nchan or max(channels) >= nchan:
        raise ValueError("Channel mask does not match the DSPSR archive channel count")
    if np.allclose(frequencies, expected[::-1], rtol=0, atol=tolerance):
        channels = [nchan - 1 - channel for channel in channels]
    elif not np.allclose(frequencies, expected, rtol=0, atol=tolerance):
        raise ValueError("DSPSR archive frequency grid differs from raw channels")
    for subint in range(archive.get_nsubint()):
        integration = archive.get_Integration(subint)
        for channel in channels:
            integration.set_weight(channel, 0.0)
    archive.unload(str(raw))


def verify_cleaned_archive(path):
    import numpy as np
    import psrchive

    archive = psrchive.Archive_load(str(path))
    weights = archive.get_weights()
    profiles = archive.get_data()
    if not np.isfinite(profiles).all() or not np.any((np.ptp(profiles, axis=-1) > 0) & (weights[:, None, :] > 0)):
        raise ValueError("cleaned archive has no finite, weighted pulse profiles")
    return archive.integration_length()


def fold_archive_candidates(args, candidates, input_path, outdir, observation_sec,
                            timing, read_metadata, derive_spin, *, searched_count=None):
    started = time.monotonic()
    directory = Path(outdir, "dspsr_candidates")
    directory.mkdir(exist_ok=True)
    run = Path(mkdtemp(prefix="run_", dir=directory))
    selected = candidate_budget(candidates, args.max_cands)
    rows = []
    if selected:
        observation = archive_observation(args, input_path, outdir, read_metadata)
        dm_trials = []
        if args.pdmp_mode == "adaptive":
            manifest_name = "periodic_datfiles.txt" if getattr(args, "periodic_dm_max", None) is not None else "datfiles.txt"
            manifest = Path(outdir, manifest_name)
            if manifest.is_file():
                dm_trials = sorted({read_inf_metadata(Path(line.strip()).with_suffix(".inf"))["dm"]
                                    for line in manifest.read_text().splitlines() if line.strip()})
        (run / "observation.json").write_text(json.dumps(observation, indent=2) + "\n")
        groups = defaultdict(list)
        for rank, candidate in enumerate(selected, 1):
            work = run / f"cand_{rank:06d}"
            work.mkdir()
            row = {"rank": rank, "candidate_id": candidate.cand_id, "candidate_type": candidate.cand_type,
                   "search_frame": candidate.search_frame, "search_epoch_mjd": candidate.candidate_epoch_mjd,
                   "search_metric": candidate.metric, "search_score": candidate.sigma, "search_dm": candidate.dm,
                   "search_period_ms": candidate.period * 1000, "source_inf": candidate.source_inf, "status": "pending"}
            if args.pdmp_mode == "adaptive":
                duty = candidate.coherent_duty_cycle
                row.update(seed_dm_half_range=seed_dm_half_range(candidate.dm, dm_trials),
                           search_duty_cycle=duty if duty is not None and math.isfinite(duty) else None)
            rows.append(row)
            try:
                source, model, option, bins, nsub, length, period_ms, phase_error = prepare_fold(
                    args, candidate, rank, observation, observation_sec, work, derive_spin)
                row.update(nbins=bins, nsub_target=nsub, subint_length_s=length, fold_period_ms=period_ms,
                           model=str(model), phase_error_bound_cycles=phase_error, dspsr_layout=args.dspsr_layout)
                groups[bins, length].append((row, source, model, option))
            except ValueError as exc:
                row.update(status="invalid_model", reason=str(exc))

        print(f"[PIPELINE] DSPSR folding {len(selected)} candidates from {input_path}. Outputs in {run}", flush=True)
        archives = []
        pass_number = 0
        # DSPSR truncates the end time to an integer sample. Add a fraction
        # of a sample so roundoff cannot put the end one sample early.
        dspsr_duration = observation["duration_s"] + observation["sample_time_s"] / 4
        for (bins, length), group in groups.items():
            for offset in range(0, len(group), args.dspsr_batch_size):
                batch = group[offset:offset + args.dspsr_batch_size]
                pass_number += 1
                work = run / f"batch_{pass_number:04d}"
                work.mkdir()
                command = ["dspsr", "-A", "-y", "-Lmin", "0", "-b", str(bins), "-L", f"{length:.12g}",
                           "-S", f"{observation['start_s']:.17g}", "-T", f"{dspsr_duration:.17g}"]
                if observation["fits_epoch_mjd"] is not None:
                    # DSPSR reads STT, while the native reader includes OFFS_SUB[0].
                    command.extend(["-m", f"{observation['fits_epoch_mjd']:.15f}"])
                    # DSPSR uses OBSFREQ/OBSBW. Match the centres in DAT_FREQ.
                    width, count = observation["foff"], observation["nchan"]
                    centre = observation["fch1"] + width * (count - 1) / 2
                    command.extend(["-f", f"{centre:.15g}", "-B", f"{width * count:.15g}"])
                if observation["telescope_override"]:
                    command.extend(["-k", observation["telescope_override"]])
                for row, source, model, option in batch:
                    command.extend([option, str(model)])
                if len(batch) == 1:
                    command.extend(["-O", "fold"])
                if not args.dspsr_cpu:
                    command.extend(["-cuda", str(args.device)])
                try:
                    archive_command([*command, input_path], work, "dspsr.log")
                except RuntimeError as exc:
                    for row, _, _, _ in batch:
                        row.update(status="dspsr_failed", reason=str(exc))
                    continue
                for row, source, model, _ in batch:
                    archive_dir = work if len(batch) == 1 else work / source
                    output = list(archive_dir.glob("*.ar"))
                    if len(output) != 1:
                        row.update(status="dspsr_failed", reason=f"Expected one archive in {archive_dir}")
                        continue
                    raw = model.parent / "fold.ar"
                    output[0].rename(raw)
                    archives.append((row, raw))
        timing["dspsr_sec"] = time.monotonic() - started

        started = time.monotonic()
        if args.zap:
            channels = read_zap_channels(args.zap)
            if channels:
                for row, raw in archives:
                    try:
                        apply_channel_mask(raw, channels, observation)
                    except (RuntimeError, ValueError) as exc:
                        row.update(status="zap_failed", reason=str(exc))
        pending = [(row, raw) for row, raw in archives if row["status"] == "pending"]
        for offset in range(0, len(pending), 128):
            batch = pending[offset:offset + 128]
            try:
                archive_command(["clfd", "-p", str(min(args.pool_size, len(batch))), *(str(raw) for _, raw in batch)],
                                run, f"clfd_{offset // 128:04d}.log")
            except RuntimeError as exc:
                print(f"[PIPELINE] {exc}", flush=True)
        cleaned = []
        for row, raw in pending:
            archive = raw.with_suffix(".ar.clfd")
            try:
                row["archive_duration_s"] = verify_cleaned_archive(archive)
                cleaned.append((row, archive))
            except (OSError, RuntimeError, ValueError) as exc:
                row.update(status="clfd_failed", reason=str(exc))
        timing["clfd_sec"] = time.monotonic() - started

        started = time.monotonic()
        with ThreadPoolExecutor(max_workers=args.pool_size) as pool:
            list(pool.map(lambda item: optimize_archive(args, observation, *item), cleaned))
        timing["pdmp_sec"] = time.monotonic() - started

    started = time.monotonic()
    policy = args.screening_policy
    passed = sift_sengar(rows, run, workers=args.pool_size,
                         delay_s_per_dm=observation["delay_s_per_dm"] if selected else None,
                         screening_policy=policy)
    timing["sengar_sec"] = time.monotonic() - started
    summary = {"input_file": input_path, "run_directory": str(run),
               "searched": len(candidates) if searched_count is None else searched_count,
               "submitted": len(selected),
               "folded": sum(row["status"] == "success" for row in rows), "selected": len(passed),
               "min_fold_snr": policy["ordinary_min_fold_snr"], "min_fold_dm": policy["min_fold_dm"],
               "screening_policy": screening_policy_details(policy),
               "candidates": rows}
    (run / "pdmp_summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    write_candidate_tables(run, rows, passed)
    if rows and not summary["folded"]:
        raise RuntimeError(f"All DSPSR/CLFD/PDMP candidates failed. See {run / 'pdmp_summary.csv'}")
    top = [selected[row["rank"] - 1] for row in passed]
    save_candidates(top, Path(outdir, "top_pulsars.txt"))
    Path(outdir, "archive_folding_summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    print(f"[PIPELINE] Post-fold screening passed {len(passed)}/{summary['folded']}. "
          f"See {run / 'physical_selected.csv'}")
    return top, []
