"""GULP FFT sifting policy, ported from its canonical presto_api.py.

The harmonic parser and wide-DM rescue below are copied from the reference.
PRESTO supplies candidate_sigma and Candlist rejection/frequency merging.
PISCES retains exact source metadata and, like GULP, independent harmonic-family
members by default for DAT folding.
"""
import copy
import math
import os
import re
from bisect import bisect_left, bisect_right
from pathlib import Path

TRIAL_DM_RE = re.compile(r"(?:^|_)DM_?([0-9]*\.?[0-9]+)(?!.*(?:^|_)DM_?(?:[0-9]*\.?[0-9]+))", re.IGNORECASE)
_SIFT_RATIO_WARN_HIGH = 10.0
_SIFT_RATIO_WARN_LOW = 0.1
SIFT_DM_RESCUE_MIN_HITS = 16
SIFT_DM_RESCUE_MIN_SPAN = 20.0
SIFT_DM_RESCUE_EDGE_FRACTION = .20
SIFT_DM_RESCUE_MAX_PER_GROUP = 2
SIFT_DM_RESCUE_MAX_TOTAL = 64

def _configure_sifting(sifting, sigma_threshold, min_period, max_period, dm_merge_bins=1.1):
    sifting.sigma_threshold = sigma_threshold
    sifting.c_pow_threshold = 5.0
    sifting.known_birds_p = []
    sifting.known_birds_f = []
    sifting.r_err = dm_merge_bins
    sifting.short_period = min_period
    sifting.long_period = max_period
    sifting.harm_pow_cutoff = 2.0


def _candidate_key(cand):
    return (cand.path, cand.filename, int(cand.candnum))


def _dm_at_fraction(sorted_dms, fraction):
    index = int(round((len(sorted_dms) - 1) * fraction))
    return sorted_dms[index]


def _add_wide_dm_rescue_candidates(sifting, cands, original_candidates):
    selected_keys = set(_candidate_key(cand) for cand in cands)
    added_total = 0

    for cand in list(cands):
        if added_total >= SIFT_DM_RESCUE_MAX_TOTAL:
            break
        if len(cand.hits) < SIFT_DM_RESCUE_MIN_HITS:
            continue

        hit_dms = sorted(hit[0] for hit in cand.hits)
        dm_min = hit_dms[0]
        dm_max = hit_dms[-1]
        dm_span = dm_max - dm_min
        if dm_span < SIFT_DM_RESCUE_MIN_SPAN:
            continue

        dm_position = (float(cand.DM) - dm_min) / dm_span
        if dm_position >= 1.0 - SIFT_DM_RESCUE_EDGE_FRACTION:
            target_fractions = (0.25, 0.50)
        elif dm_position <= SIFT_DM_RESCUE_EDGE_FRACTION:
            target_fractions = (0.50, 0.75)
        else:
            continue

        group_candidates = [
            oldcand for oldcand in original_candidates
            if abs(oldcand.r - cand.r) < sifting.r_err
        ]
        added_dms = []

        for fraction in target_fractions:
            if len(added_dms) >= SIFT_DM_RESCUE_MAX_PER_GROUP:
                break
            if added_total >= SIFT_DM_RESCUE_MAX_TOTAL:
                break

            target_dm = _dm_at_fraction(hit_dms, fraction)
            best_cand = None
            best_delta = None
            for oldcand in group_candidates:
                oldkey = _candidate_key(oldcand)
                if oldkey in selected_keys:
                    continue
                delta = abs(float(oldcand.DM) - target_dm)
                if best_cand is None or delta < best_delta:
                    best_cand = oldcand
                    best_delta = delta

            if best_cand is None:
                continue

            cands.cands.append(best_cand)
            selected_keys.add(_candidate_key(best_cand))
            added_dms.append(float(best_cand.DM))
            added_total += 1

        if added_dms:
            rescue_text = ",".join(f"{dm:.2f}" for dm in added_dms)
            print(
                "Added wide-DM rescue folds: "
                f"P={cand.p * 1000.0:.3f} ms "
                f"best_DM={float(cand.DM):.2f} "
                f"span={dm_span:.2f} hits={len(cand.hits)} "
                f"rescue_DM={rescue_text}"
            )

    if added_total:
        print(f"Added {added_total} wide-DM rescue candidates after duplicate sifting.")
    return cands


def extract_trial_dm(filename: str) -> str:
    match = TRIAL_DM_RE.search(os.path.basename(filename))
    if match is None:
        raise ValueError(f"Cannot extract trial DM from candidate filename: {filename}")
    return match.group(1)


def _sift_debug_harms_enabled():
    value = os.environ.get("PRESTO_SIFT_DEBUG_HARMS", "")
    return value.strip().lower() not in ("", "0", "false", "no")


def _drop_candidate(cands, candnums, candnum):
    if candnum not in candnums:
        return
    index = candnums.index(candnum)
    del cands[index]
    del candnums[index]


def _log_candidate_sigma_error(filename, cand, opt_ipow, exc, raw_harm_tokens):
    print(
        "candidate_sigma_error "
        f"file={os.path.basename(filename)} "
        f"cand={cand.candnum} "
        f"numharm={cand.numharm} "
        f"opt_ipow={opt_ipow:.2f} "
        f"header_power={cand.ipow_det:.2f} "
        f"header_sigma={cand.sigma:.2f} "
        f"error={exc}"
    )
    if _sift_debug_harms_enabled():
        print(f"  harm_pows={cand.harm_pows.tolist()}")
        print(f"  raw_harm_tokens={list(raw_harm_tokens)}")


def _warn_power_mismatch(filename, cand, opt_ipow, raw_harm_tokens):
    if cand.numharm <= 1 or cand.ipow_det <= 0.0 or opt_ipow <= 0.0:
        return
    ratio = cand.ipow_det / opt_ipow
    if _SIFT_RATIO_WARN_LOW <= ratio <= _SIFT_RATIO_WARN_HIGH:
        return
    print(
        "candidate_power_mismatch "
        f"file={os.path.basename(filename)} "
        f"cand={cand.candnum} "
        f"numharm={cand.numharm} "
        f"header_power={cand.ipow_det:.2f} "
        f"opt_ipow={opt_ipow:.2f} "
        f"ratio={ratio:.2f}"
    )
    if _sift_debug_harms_enabled():
        print(f"  harm_pows={cand.harm_pows.tolist()}")
        print(f"  raw_harm_tokens={list(raw_harm_tokens)}")


def _candlist_from_candfile_robust(sifting, candidate_sigma_fn, filename,
                                   trackbad=False, trackdupes=False):
    from sifter import presto_rounding_step
    with open(filename, "r") as candfile:
        numsamp = None
        dt = None
        for line in candfile:
            if line.startswith(" Number of bins in the time series"):
                numsamp = int(line.split()[-1])
            elif line.startswith(" Width of each time series bin (sec)"):
                dt = float(line.split()[-1])
        if numsamp is None or dt is None:
            raise ValueError(f"Missing observation metadata in candidate file: {filename}")
        tobs = numsamp * dt
        candfile.seek(0)

        cands = []
        candnums = []
        current_cand = None
        current_harmnum = 0
        current_harm_tokens = []
        last_candnum = 0
        last_goodcandnum = 0

        for line in candfile:
            if sifting.fund_re.match(line):
                split_line = line.split()
                candnum = int(split_line[0])
                if len(cands) and len(split_line[0]) == 4 and cands[-1].candnum >= 9999:
                    candnum = last_candnum + 1
                sigma = float(split_line[1])
                i_pow_det = float(split_line[2])
                c_pow = float(split_line[3])
                numharm = int(split_line[4])
                binv = float(split_line[7].split("(")[0])
                step_match = re.search(r"\(([\d.]+)", split_line[7])
                r_step = (float(step_match[1]) * presto_rounding_step(split_line[7])
                          if step_match else 0.)
                z = float(split_line[9].split("(")[0])
                f_table = float(split_line[6].split("(")[0]) if len(split_line) > 6 else 0.0
                if f_table > 0 and tobs > 0:
                    ratio = (binv / tobs) / f_table
                    if 1.95 < ratio < 2.05:
                        binv /= 2.0
                        r_step /= 2.0
                        z /= 4.0
                    elif 3.95 < ratio < 4.05:
                        binv /= 4.0
                        r_step /= 4.0
                        z /= 16.0
                DMstr = extract_trial_dm(filename)
                cands.append(
                    sifting.Candidate(
                        candnum, sigma, numharm, i_pow_det, c_pow, binv, z, DMstr, filename, tobs
                    )
                )
                cands[-1].r_step = r_step
                candnums.append(candnum)
                last_candnum = candnum
                continue

            if sifting.harms_re.match(line):
                split_line = line.split()
                candnum = int(split_line[0])
                if len(split_line[0]) == 4 and last_goodcandnum >= 9999:
                    candnum = last_goodcandnum + 1
                if candnum in candnums:
                    cand = cands[candnums.index(candnum)]
                    cand.harm_pows = sifting.np.zeros(cand.numharm, dtype=sifting.np.float64)
                    power_token = split_line[3]
                    power = sifting.parse_power(power_token)
                    # Validate the phase column. The rejection and S/N rules use power only.
                    float(split_line[9].split("(")[0])
                    cand.harm_pows[0] = power
                    current_harm_tokens = [power_token]
                    if cand.numharm > 1:
                        current_cand = cand
                        current_harmnum = 1
                    else:
                        current_cand = None
                        current_harmnum = 0
                        cand.harms_to_snr()
                        opt_ipow = float(cand.harm_pows[0])
                        try:
                            cand.sigma = candidate_sigma_fn(opt_ipow, 1, 1)
                        except Exception as exc:
                            _log_candidate_sigma_error(
                                filename, cand, opt_ipow, exc, current_harm_tokens
                            )
                            _drop_candidate(cands, candnums, cand.candnum)
                            current_harm_tokens = []
                            continue
                        cand.hits = [(cand.DM, cand.snr, cand.sigma)]
                        cand.ipow_det = opt_ipow
                        last_goodcandnum = candnum
                        current_harm_tokens = []
                continue

            if current_cand is None:
                continue

            cand = current_cand
            split_line = line.split()
            power_token = split_line[2]
            power = sifting.parse_power(power_token)
            float(split_line[8].split("(")[0])
            cand.harm_pows[current_harmnum] = power
            current_harm_tokens.append(power_token)
            current_harmnum += 1
            if current_harmnum != cand.numharm:
                continue

            cand.harms_to_snr()
            opt_ipow = float(sum(cand.harm_pows))
            _warn_power_mismatch(filename, cand, opt_ipow, current_harm_tokens)
            try:
                cand.sigma = candidate_sigma_fn(opt_ipow, cand.numharm, 1)
            except Exception as exc:
                _log_candidate_sigma_error(filename, cand, opt_ipow, exc, current_harm_tokens)
                _drop_candidate(cands, candnums, cand.candnum)
                current_cand = None
                current_harmnum = 0
                current_harm_tokens = []
                continue

            cand.hits = [(cand.DM, cand.snr, cand.sigma)]
            cand.ipow_det = opt_ipow
            last_goodcandnum = cand.candnum
            current_cand = None
            current_harmnum = 0
            current_harm_tokens = []

    return sifting.Candlist(cands, trackbad=trackbad, trackdupes=trackdupes)


def merge_fft_detections(sifting, parsed, native):
    """Match three-sigma frequency intervals, anchored at each strongest peak."""
    for cand in parsed:
        source = native[(str((Path(cand.path) / cand.filename).resolve()), cand.candnum)]
        if source.fft_r is not None:
            cand.r = source.fft_r
            cand.f = cand.r / cand.T
            cand.p = 1. / cand.f
        harmonics = sifting.np.arange(1, cand.numharm + 1)
        weights = sifting.np.maximum(cand.harm_pows - 1., 0.)
        information = float(sifting.np.sum(harmonics**2 * weights))
        # PRESTO's uniform-window frequency variance, summed over harmonics.
        # This binary reports the search grid step as rerr, not a fit error.
        cand.frequency_error_bins = math.sqrt(
            3. / (2. * math.pi**2 * information) + cand.r_step**2 / 12.)

    ordered = sorted(parsed, key=lambda cand: cand.f)
    frequencies = [cand.f for cand in ordered]
    one_bin_hz = max(1. / cand.T for cand in ordered)
    assigned = set()
    kept = []
    # A detection admitted by a relaxed cut can add DM hits without replacing
    # an existing representative at a nearby frequency and different DM.
    ranked = sorted(parsed, key=lambda cand: (not getattr(cand, "fft_relaxed", False), cand.sigma),
                    reverse=True)
    for parent in ranked:
        if _candidate_key(parent) in assigned:
            continue
        start = bisect_left(frequencies, parent.f - one_bin_hz)
        end = bisect_right(frequencies, parent.f + one_bin_hz)
        parent.dm_merge_tolerance_bins = 0.
        for other in ordered[start:end]:
            key = _candidate_key(other)
            if key in assigned:
                continue
            tolerance_hz = min(one_bin_hz, 3. * math.hypot(
                parent.frequency_error_bins / parent.T, other.frequency_error_bins / other.T))
            if abs(other.f - parent.f) > tolerance_hz:
                continue
            assigned.add(key)
            parent.dm_merge_tolerance_bins = max(parent.dm_merge_tolerance_bins, tolerance_hz * parent.T)
            if other is not parent:
                parent.add_as_hit(other)
        kept.append(parent)
    widths = sifting.np.quantile([cand.dm_merge_tolerance_bins for cand in kept], [.05, .5, .95])
    print(f"Automatic FFT merging: {len(parsed)} -> {len(kept)} candidates; "
          f"3-sigma pair tolerance [5%,50%,95%]={widths} bins")
    return sifting.Candlist(kept)


def single_dm_sigma_thresholds(duration, dm_trials, search_trials, period_min,
                               period_max, period_sigmas, false_alarms):
    """White-noise trial-count estimate; correlated trials make it conservative."""
    from scipy.special import ndtri

    thresholds = []
    for low, high, base in zip((0., .1, 1.), (.1, 1., math.inf), period_sigmas):
        start, end = max(period_min, low), min(period_max, high)
        bins = duration * (1. / start - 1. / end) if start < end else 0.
        trials = max(1., bins * dm_trials * search_trials)
        probability = min(.5, false_alarms / (3. * trials))
        thresholds.append(max(base, -float(ndtri(probability))))
    return thresholds


def fft_amplitude_snr(harmonic_powers):
    """Rayleigh-normalized amplitude sum, distinct from PRESTO Gaussian sigma."""
    count = len(harmonic_powers)
    return ((sum(math.sqrt(power) for power in harmonic_powers) - count * math.sqrt(math.pi) / 2.)
            / math.sqrt(count * (1. - math.pi / 4.)))


CRAFTS_PERIOD_EDGES = (.01, .1, .3, 1.)
CRAFTS_AMPLITUDE_SNR_OFFSETS = (.40, 0., -.20, -.35, -.45)


def period_harmonic_snr_threshold(period, harmonics):
    """Sengar et al. (2023), Table 1; half-open period intervals in seconds."""
    if period < .01:
        return 7. if harmonics >= 4 else 8.
    if period < .1:
        return 7. if harmonics > 1 else 8.
    if period < .3:
        return 5. if harmonics >= 8 else 6.
    if period < 1.:
        return 5. if harmonics >= 4 else 6.
    return 4.5 if harmonics >= 4 else 6.


def crafts_fft_snr_plan(duration, dm_trials, search_trials, period_min, period_max,
                       policy="period-harmonic"):
    """Rescale Table 1 tails by trial counts, relative to a zero-acceleration PMPS search.

    Reference: 2048 s, 390 DMs, six harmonic stages. Treating all current DM
    trials as independent is conservative. The amplitude-sum tail is approximated
    as Gaussian for H > 1; H = 1 uses its exact Rayleigh tail. Neither includes
    RFI or PRESTO's optimization bias, so this is a starting estimate.
    """
    from scipy.special import ndtr, ndtri

    plan = []
    mean, std = math.sqrt(math.pi) / 2., math.sqrt(1. - math.pi / 4.)
    bands = zip((.001, *CRAFTS_PERIOD_EDGES), (*CRAFTS_PERIOD_EDGES, math.inf))
    for index, (low, high) in enumerate(bands):
        start, end = max(low, period_min), min(high, period_max)
        if start >= end:
            continue
        trials = max(1., duration * (1. / start - 1. / end) * dm_trials * search_trials)
        reference_trials = 2048. * (1. / low - 1. / high) * 390 * 6
        ratio = reference_trials / trials
        trial_scaled_thresholds = {}
        for harmonics in (1, 2, 4, 8, 16, 32):
            reference = period_harmonic_snr_threshold(low, harmonics)
            if harmonics == 1:
                power = (mean + reference * std)**2 - math.log(ratio)
                threshold = (math.sqrt(max(mean**2, power)) - mean) / std
            else:
                threshold = -float(ndtri(min(.5, float(ndtr(-reference)) * ratio)))
            trial_scaled_thresholds[harmonics] = threshold
        offset = CRAFTS_AMPLITUDE_SNR_OFFSETS[index] if policy == "crafts" else 0.
        thresholds = {h: cut + offset for h, cut in trial_scaled_thresholds.items()}
        if policy == "crafts" and index == 0:
            thresholds[2] = 7.77
        plan.append(dict(period_min=start, period_max=end, trials=trials,
                         reference_trials=reference_trials, trial_ratio=ratio,
                         thresholds=thresholds, trial_scaled_thresholds=trial_scaled_thresholds))
    return plan


def _convert_fft_candidates(parsed, native, hit_sources, fft_sift_policy, dm_merge_bins, min_dm_hits):
    converted = []
    for cand in sorted(parsed, key=lambda c: c.sigma, reverse=True):
        path = str((Path(cand.path) / cand.filename).resolve())
        out = copy.copy(native[(path, cand.candnum)])
        out.sigma = cand.sigma
        out.harm_powers = cand.harm_pows.tolist()
        out.sum_power = cand.ipow_det
        out.freq, out.period = cand.f, cand.p
        if fft_sift_policy in ("crafts", "period-harmonic"):
            out.fft_amplitude_snr = cand.fft_amplitude_snr
            out.fft_sift_threshold = cand.fft_sift_threshold
            out.fft_reference_threshold = cand.fft_reference_threshold
            out.fft_trial_ratio = cand.fft_trial_ratio
            out.fft_sift_policy = fft_sift_policy
        if dm_merge_bins is None:
            out.frequency_error_bins = cand.frequency_error_bins
            out.dm_merge_tolerance_bins = cand.dm_merge_tolerance_bins
        out.hits = []
        for hit in cand.hits:
            out.hits.extend(dict(source.hits[0], score=hit[2]) for source in hit_sources[hit])
        if out.dm_hits >= min_dm_hits:
            converted.append(out)
    return converted


def sift_fft_dm_components(candidates, sigma, period_min, period_max, observation_sec,
                           dm_grid, min_dm_hits, search_trials, dm_merge_bins):
    """Ordinary FFT search: merge raw detections before applying significance cuts."""
    from presto import sifting
    from presto.presto import candidate_sigma
    from sifter import dm_trial_indices, split_dm_trial_groups

    if dm_grid is None:
        raise ValueError("DM-component screening requires the full trial grid")
    indices = dm_trial_indices(dm_grid, candidates)
    duration = observation_sec or max(c.observation_sec for c in candidates)
    plan = crafts_fft_snr_plan(duration, len(dm_grid), search_trials, period_min, period_max)
    _configure_sifting(sifting, sigma, period_min, period_max, dm_merge_bins)
    print(f"FFT DM-component screening: T={duration:g}s, DMs={len(dm_grid)}, "
          f"search stages={search_trials}, isolated search_sigma >= {sigma:g}, low DM >= 7")
    for band in plan:
        print(f"  P=[{band['period_min']:g},{band['period_max']:g})s, H/SNR={band['thresholds']}")

    paths = {source: str(Path(source).resolve()) for source in {c.source_file for c in candidates}}
    native = {(paths[c.source_file], c.source_cand_id): c for c in candidates}
    parsed = sifting.Candlist()
    hit_sources = {}
    for filename in dict.fromkeys(key[0] for key in native):
        current = _candlist_from_candfile_robust(sifting, candidate_sigma, filename)
        for cand in current:
            key = (filename, cand.candnum)
            if key not in native or not period_min <= cand.p <= period_max:
                continue
            # Keep even weak neighboring trials. Require a complete, physical
            # harmonic record, but defer all significance cuts until DM grouping.
            if (not cand.hits or not math.isfinite(cand.sigma)
                    or not all(math.isfinite(p) and p >= 0 for p in cand.harm_pows)
                    or cand.ipow_det <= 0):
                continue
            out = copy.copy(native[key])
            out.sigma = cand.sigma
            out.harm_powers = cand.harm_pows.tolist()
            out.sum_power = cand.ipow_det
            out.freq, out.period = cand.f, cand.p
            out.fft_amplitude_snr = fft_amplitude_snr(cand.harm_pows)
            band = next((b for b in plan if b["period_min"] <= cand.p < b["period_max"]
                         or cand.p == period_max == b["period_max"]), None)
            out.fft_sift_threshold = band["thresholds"][cand.numharm] if band else math.inf
            out.fft_reference_threshold = period_harmonic_snr_threshold(cand.p, cand.numharm)
            out.fft_trial_ratio = band["trial_ratio"] if band else None
            out.fft_sift_policy = "period-harmonic"
            hit_sources[key] = out
            # PRESTO's duplicate merger concatenates hits without interpreting
            # them. Use source keys rather than ambiguous (DM, SNR, sigma) tuples.
            cand.hits = [key]
            parsed.cands.append(cand)

    print(f"  Physical candidates: {len(candidates)} -> {len(parsed)}")
    if len(parsed):
        parsed.remove_duplicate_candidates()
    kept = []
    component_count = low_dm_rejects = 0
    for parent in parsed:
        sources = [hit_sources[key] for key in parent.hits]
        for group in split_dm_trial_groups(sources, indices):
            trials = {indices[c.dm] for c in group}
            component_count += 1
            if len(trials) < min_dm_hits:
                continue
            adjacent = len(trials) >= 2
            # The isolated-DM branch uses the trial-corrected ACCEL sigma,
            # not the single-trial sigma reconstructed from optimized powers.
            rep = max(group, key=lambda c: c.sigma if adjacent else c.search_sigma)
            if rep.dm < 2. and rep.search_sigma < 7.:
                low_dm_rejects += 1
                continue
            if adjacent:
                if rep.fft_amplitude_snr < rep.fft_sift_threshold:
                    continue
            elif rep.search_sigma < sigma:
                continue
            out = copy.copy(rep)
            out.has_adjacent_dm = adjacent
            out.is_dm_edge = min(trials) == 0 or max(trials) == len(indices) - 1
            out.hits = [
                dict(c.hits[0], score=c.sigma, sigma=c.sigma, search_sigma=c.search_sigma,
                     fft_amplitude_snr=c.fft_amplitude_snr, fft_sift_threshold=c.fft_sift_threshold,
                     dm_trial_index=indices[c.dm], num_harm=c.num_harm,
                     source_dat=c.source_dat, source_inf=c.source_inf,
                     fold_period=c.fold_period, fold_freq=c.fold_freq,
                     fold_fdot=c.fold_fdot, fold_fdotdot=c.fold_fdotdot)
                for c in group
            ]
            kept.append(out)
    kept.sort(key=lambda c: c.sigma, reverse=True)
    for index, cand in enumerate(kept, 1):
        cand.cand_id = index
    adjacent_count = sum(c.has_adjacent_dm for c in kept)
    print(f"  {len(parsed)} frequency groups -> {component_count} DM components -> "
          f"{len(kept)} candidates (adjacent={adjacent_count}, isolated={len(kept)-adjacent_count}, "
          f"low-DM rejected={low_dm_rejects}, edges={sum(c.is_dm_edge for c in kept)})")
    return kept


def sift_fft_candidates(candidates, sigma=5., period_min=.001, period_max=20.,
                        observation_sec=None, dm_grid=None, min_dm_hits=1,
                        period_sigmas=None, keep_harmonics=True, dm_merge_bins=1.1,
                        single_dm_false_alarms=None, search_trials=1,
                        period_harmonic_policy=False, fft_sift_policy=None, msp_refolds=None,
                        dm_component_admission=False):
    """Sift primary FFT candidates and optionally populate a separate DAT-refold shortlist."""
    if not candidates:
        return []
    if dm_component_admission:
        return sift_fft_dm_components(candidates, sigma, period_min, period_max, observation_sec,
                                      dm_grid, min_dm_hits, search_trials, dm_merge_bins)

    from presto import sifting
    from presto.presto import candidate_sigma
    from sifter import harmonic_matches, dm_trial_indices, period_sigma_threshold
    if fft_sift_policy is None:
        fft_sift_policy = "period-harmonic" if period_harmonic_policy else "legacy"
    use_amplitude_snr = fft_sift_policy in ("crafts", "period-harmonic")
    # The common rejection must not discard the lower-threshold period bands.
    base_sigma = 2. if use_amplitude_snr else (sigma if period_sigmas is None else min(period_sigmas))
    _configure_sifting(sifting, base_sigma, period_min, period_max,
                       1.1 if dm_merge_bins is None else dm_merge_bins)
    if use_amplitude_snr:
        duration = observation_sec or max(c.observation_sec for c in candidates)
        dm_trials = len(dm_grid) if dm_grid is not None else len({c.dm for c in candidates})
        plan = crafts_fft_snr_plan(duration, dm_trials, search_trials, period_min, period_max, fft_sift_policy)
        print(f"CRAFTS FFT amplitude S/N ({fft_sift_policy}): T={duration:g}s, "
              f"DMs={dm_trials}, harmonic/acceleration/jerk stages={search_trials}")
        for band in plan:
            print(f"  P=[{band['period_min']:g},{band['period_max']:g})s, "
                  f"PMPS/current trial ratio={band['trial_ratio']:.3f}, "
                  f"H/SNR={band['thresholds']}")
    source_files = dict.fromkeys(c.source_file for c in candidates)
    paths = {source: str(Path(source).resolve()) for source in source_files}
    native = {(paths[c.source_file], c.source_cand_id): c for c in candidates}
    parsed = sifting.Candlist()
    hit_sources = {}
    refold_rows = []
    refold_hits = {}
    refold_dm_min = min(dm_grid, default=0.) if msp_refolds is not None and dm_grid is not None else 0.
    for filename in dict.fromkeys(key[0] for key in native):
        current = _candlist_from_candfile_robust(sifting, candidate_sigma, filename)
        current.cands = [c for c in current
                         if (filename, c.candnum) in native and period_min <= c.p <= period_max]
        if period_sigmas is not None:
            # Apply recomputed Gaussian sigma before DM merging, including the
            # single-harmonic candidates that can pass PRESTO's coherent-power cut.
            current.cands = [c for c in current
                             if c.sigma >= period_sigma_threshold(c.p, period_sigmas)]
        if use_amplitude_snr:
            for cand in current:
                cand.fft_amplitude_snr = fft_amplitude_snr(cand.harm_pows)
                band = next((b for b in plan if b['period_min'] <= cand.p < b['period_max']), None)
                cand.fft_sift_threshold = band['thresholds'][cand.numharm] if band else math.inf
                cand.fft_reference_threshold = period_harmonic_snr_threshold(cand.p, cand.numharm)
                cand.fft_trial_ratio = band['trial_ratio'] if band else None
                cand.fft_relaxed = bool(band and cand.fft_amplitude_snr < band['trial_scaled_thresholds'][cand.numharm])
            if msp_refolds is not None:
                # Require power in both the fundamental and its second harmonic
                # before sending a below-threshold candidate to Multi.
                short = sifting.Candlist([
                    cand for cand in current
                    if .001 <= cand.p < .01 and cand.numharm >= 4
                    and 5.6 <= cand.fft_amplitude_snr < cand.fft_sift_threshold
                    and min(cand.harm_pows[:2]) >= 6.
                    and native[filename, cand.candnum].dm > refold_dm_min
                ])
                short.default_rejection()
                for cand in short:
                    refold_hits.setdefault(cand.hits[0], []).append(native[filename, cand.candnum])
                refold_rows.extend(short)
            current.cands = [c for c in current if c.fft_amplitude_snr >= c.fft_sift_threshold]
        for cand in current:
            key = (filename, cand.candnum)
            hit_sources.setdefault(cand.hits[0], []).append(native[key])
        current.default_rejection()
        parsed.extend(current)
    original = list(parsed)
    if len(parsed):
        if dm_merge_bins is None:
            parsed = merge_fft_detections(sifting, parsed, native)
        else:
            parsed.remove_duplicate_candidates()
            _add_wide_dm_rescue_candidates(sifting, parsed, original)
    converted = _convert_fft_candidates(parsed, native, hit_sources, fft_sift_policy, dm_merge_bins, min_dm_hits)
    # Evaluate DM support after the GULP initial rejection and frequency merging.
    indices = dm_trial_indices(dm_grid, converted)
    if single_dm_false_alarms is not None and converted:
        thresholds = single_dm_sigma_thresholds(
            observation_sec or max(cand.T for cand in parsed),
            len(dm_grid) if dm_grid is not None else len({c.dm for c in candidates}),
            search_trials, period_min, period_max,
            ([base_sigma] * 3 if use_amplitude_snr or period_sigmas is None else period_sigmas),
            single_dm_false_alarms)
        print(f"Isolated-DM sigma thresholds (<100ms,100-1000ms,>=1000ms): {thresholds}; "
              f"white-noise false-alarm budget={single_dm_false_alarms:g}")
    else:
        thresholds = None
    supported = []
    for cand in converted:
        trials = {indices[hit['dm']] for hit in cand.hits} if indices is not None else set()
        cand.has_adjacent_dm = any(index + 1 in trials for index in trials)
        if (dm_merge_bins is None and min_dm_hits > 1 and indices is not None
                and not cand.has_adjacent_dm):
            continue
        if (thresholds is not None and not cand.has_adjacent_dm
                and cand.sigma < period_sigma_threshold(cand.period, thresholds)):
            continue
        supported.append(cand)
    if thresholds is not None:
        print(f"DM-support screening: {len(converted)} -> {len(supported)} candidates; "
              f"strong isolated detections retained={sum(not c.has_adjacent_dm for c in supported)}")
    converted = supported
    # A stronger harmonic-family member need not represent the true spin period.
    # Keep independent detections for DAT folding, unless filtering is explicitly requested.
    kept = []
    for cand in converted:
        if keep_harmonics or not any(
                harmonic_matches(cand, parent, observation_sec, 1., None, indices, 1)
                for parent in kept):
            kept.append(cand)
    for index, cand in enumerate(kept, 1):
        cand.cand_id = index
    if refold_rows:
        grouped = merge_fft_detections(sifting, refold_rows, native)
        refolds = _convert_fft_candidates(grouped, native, refold_hits, fft_sift_policy, None, min_dm_hits)
        refold_indices = dm_trial_indices(dm_grid, refolds)
        for cand in refolds:
            trials = {refold_indices[hit["dm"]] for hit in cand.hits} if refold_indices is not None else set()
            cand.has_adjacent_dm = any(index + 1 in trials for index in trials)
            if min_dm_hits > 1 and not cand.has_adjacent_dm:
                continue
            if any(abs(cand.freq - parent.freq) * duration <= .25 and abs(cand.dm - parent.dm) <= 1.
                   for parent in kept):
                continue
            msp_refolds.append(cand)
    return kept
