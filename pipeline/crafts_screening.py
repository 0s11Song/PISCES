"""CoherentSearch cuts and physical checks for CRAFTS screening."""

from bisect import bisect_right
from collections import Counter
import math
from pathlib import Path
from time import monotonic

from gulp_fft_sifting import CRAFTS_PERIOD_EDGES
from sifter import sift_candidates


COHERENT_PROFILE_EDGES = (.01, .1, 1.)
# A full Fourier bin is wide in short DATs. Use half a bin for nearby peaks.
CRAFTS_COH_DUPLICATE_BINS = .5
# Each row gives the usual S/N cut and the (duty cycle, S/N) cuts for narrow
# and broad profiles. These are cuts on the peak of a contiguous DM group.
COHERENT_PROFILE_CUTS = (
    (7.01, (.15, 6.61), None),
    (6.50, (.10, 6.20), (.25, 7.30)),
    (6.29, (.03, 5.99), (.12, 7.29)),
    (6.03, (.015, 5.73), (.08, 7.13)),
)


def passes_coherent_profile(candidate):
    band = bisect_right(COHERENT_PROFILE_EDGES, candidate.period)
    if (candidate.sigma < 8 or band == 3) and candidate.dm_hits < 2:
        return False
    threshold, narrow, broad = COHERENT_PROFILE_CUTS[band]
    duty = candidate.coherent_duty_cycle
    if duty is not None:
        if duty <= narrow[0]:
            threshold = narrow[1]
        elif broad is not None and duty > broad[0]:
            threshold = broad[1]
    return candidate.sigma >= threshold


def sift_coherent_candidates(candidates, *, search_snr, min_sigma=None, profile_sift=False, **options):
    """Apply the CRAFTS period/duty-cycle cuts to contiguous DM groups by default."""
    if min_sigma is None or profile_sift:
        options.update(split_dm_gaps=True, cluster_bins=CRAFTS_COH_DUPLICATE_BINS, accel_step=None,
                       representative_filter=passes_coherent_profile)
    return sift_candidates(candidates, min_sigma=search_snr if min_sigma is None else min_sigma, **options)


def keep_best_long_period_plots(scores, candidates):
    """Keep the first view of each long-period candidate in Multi's score order."""
    seen = set()
    kept = []
    for score in scores:
        candidate = candidates[score["pfd"]]
        if candidate["period"] >= 1.:
            index = candidate["candidate_index"]
            if index in seen:
                continue
            seen.add(index)
        kept.append(score)
    return kept


def report_period_counts(stage, periods):
    counts = [0] * (len(CRAFTS_PERIOD_EDGES) + 1)
    for period in periods:
        counts[bisect_right(CRAFTS_PERIOD_EDGES, period)] += 1
    labels = ("<10", "10-100", "100-300", "300-1000", ">=1000")
    totals = " ".join(f"{label}={count}" for label, count in zip(labels, counts))
    print(f"[CRAFTS] {stage} by period (ms): {totals}; total={sum(counts)}")


def is_raw_forward_fold(observation):
    return observation.get("invDM") is False and observation.get("refdm") == 0


def read_profile_measurements(path):
    import numpy as np

    fields = {}
    values = []
    names = {"Profile StdDev", "P_topo (ms)", "DM Curve Peak", "DM Peak RedChi", "Zero DM RedChi"}
    with path.open() as stream:
        for line in stream:
            if line.startswith("#"):
                key, _, value = line[1:].partition("=")
                if key.strip() in names and value.strip() != "N/A":
                    fields[key.strip()] = float(value.split()[0])
            elif line.strip():
                values.append(float(line.split()[1]))

    nbin = len(values)
    if nbin < 8 or not np.isfinite(values).all():
        return None
    mid = nbin // 2
    profile = np.roll(values, mid - int(np.argmax(values)))
    baseline = np.median(profile)
    if profile[mid] <= baseline:
        return None
    above_half = profile > (profile[mid] + baseline) / 2
    left = np.flatnonzero(~above_half[:mid])
    right = np.flatnonzero(~above_half[mid:])
    start = int(left[-1]) + 1 if len(left) else 0
    end = mid + int(right[0]) if len(right) else nbin
    width = end - start
    guard = max(1, width // 2)
    off_pulse = np.concatenate((profile[:max(0, start - guard)], profile[end + guard:]))
    if len(off_pulse) < max(4, nbin // 4):
        return None
    noise = max(float(np.std(off_pulse, ddof=1)), fields.get("Profile StdDev", 0.))
    if not math.isfinite(noise) or noise <= 0:
        return None
    snr = float(np.sum(profile[start:end] - off_pulse.mean())) / (noise * math.sqrt(width))
    peak_chi, zero_chi = fields.get("DM Peak RedChi"), fields.get("Zero DM RedChi")
    eta_chi = None
    if peak_chi is not None and zero_chi is not None and peak_chi > 1 and math.isfinite(zero_chi):
        eta_chi = math.sqrt(max(0., zero_chi - 1.) / (peak_chi - 1.))
    return width / nbin, snr, fields.get("P_topo (ms)"), fields.get("DM Curve Peak"), eta_chi


def check_final_profile(measurements, candidate, observation):
    duty, snr, period_ms, peak_dm, eta_chi = measurements
    period = candidate["period"] if period_ms is None else period_ms / 1000
    dm = candidate["physical_dm"]
    lo, hi, width, sample = (observation.get(key, 0.) for key in
                             ("lowest_channel_mhz", "highest_channel_mhz",
                              "channel_width_mhz", "sample_time_s"))
    if dm <= 0 or lo <= 0 or hi <= lo or not 0 < width < hi or sample <= 0 or period <= 0:
        return None, None

    # The highest-frequency channel gives the smallest smearing in the band.
    dispersion = 4.148808e3 * dm
    channel_smear = dispersion * ((hi - width / 2)**-2 - (hi + width / 2)**-2)
    band_delay = dispersion * (lo**-2 - hi**-2)
    log_dm = math.log10(dm)
    scatter = 1e-3 * 10**(-6.46 + .154 * log_dm + 1.07 * log_dm**2 - 3.86 * math.log10(hi / 1000))
    broadening = math.hypot(sample, channel_smear, scatter) / period
    reason = None
    if period < .03 and broadening >= 20 and snr < 5:
        reason = "weak-short-extreme-smearing"
    elif peak_dm is not None and eta_chi is not None and eta_chi >= .9:
        if period < .03 and broadening >= 1 and snr < 10:
            reason = "weak-short-broadened"
        elif period >= .1 and duty > .15 and snr < 9.5 and band_delay > 2 * duty * period:
            reason = "weak-broad-profile"
    beta = abs(dm - peak_dm) / dm if peak_dm is not None else None
    return (duty, snr, beta, eta_chi, broadening), reason


def screen_final_profiles(scores, candidates, observation, apply_cuts):
    started = monotonic()
    counts = Counter()
    evaluations = []
    passing_candidates = set()
    for score in scores:
        path = Path(score["pfd"])
        candidate = candidates[score["pfd"]]
        metrics, reason = None, None
        bestprof = path.with_suffix(".pfd.bestprof")
        if bestprof.is_file():
            measurements = read_profile_measurements(bestprof)
            if measurements is not None:
                metrics, reason = check_final_profile(measurements, candidate, observation)
        if metrics is None or metrics[3] is None:
            counts["no_physics_measurement"] += 1
        if reason:
            counts[reason] += 1
            duty, snr, beta, eta_chi, broadening = metrics
            dm_response = f"beta={beta:.3f} eta_chi={eta_chi:.3f} " if beta is not None and eta_chi is not None else ""
            print(f"[CRAFTS] {reason} {path.name}: W50/P={duty:.3f} S/N50={snr:.2f} "
                  f"{dm_response}W_pred/P={broadening:.3g}")
        index = candidate["candidate_index"]
        if not reason:
            passing_candidates.add(index)
        evaluations.append((index, score))

    # Keep high-scoring views if at least one layout supports the candidate.
    retained = [score for index, score in evaluations if not apply_cuts or index in passing_candidates]
    print(f"[CRAFTS] Final profile checks ({'apply' if apply_cuts else 'report'}): "
          f"{dict(counts)}, rejected PFDs={len(scores) - len(retained)}, "
          f"elapsed={monotonic() - started:.2f} s")
    return retained
