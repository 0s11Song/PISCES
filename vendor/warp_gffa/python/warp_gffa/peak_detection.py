from math import ceil
import numpy as np
from warp_gffa.clustering import cluster1d


def segment_stats(f, s, T, segwidth=5.0):
    w = segwidth / T
    if len(f) == 0:
        return np.array([]), np.array([]), np.array([])

    f_min, f_max = float(np.min(f)), float(np.max(f))
    if (f_max - f_min) < w or len(f) < 10:
        s25, smed, s75 = np.percentile(s, (25, 50, 75))
        sstd = max((s75 - s25) / 1.349, 1.0)
        return np.array([np.median(f)]), np.array([smed]), np.array([sstd])

    edges = np.arange(f_min, f_max + w, w)
    bin_ids = np.digitize(f, edges) - 1
    fc_list, smed_list, sstd_list = [], [], []
    for b in range(len(edges) - 1):
        mask = (bin_ids == b)
        if np.sum(mask) >= 3:
            s_bin = s[mask]
            fc_list.append(np.median(f[mask]))
            s25, smed, s75 = np.percentile(s_bin, (25, 50, 75))
            sstd = max((s75 - s25) / 1.349, 1.0)
            smed_list.append(smed)
            sstd_list.append(sstd)

    if not fc_list:
        s25, smed, s75 = np.percentile(s, (25, 50, 75))
        sstd = max((s75 - s25) / 1.349, 1.0)
        return np.array([np.median(f)]), np.array([smed]), np.array([sstd])

    return np.array(fc_list), np.array(smed_list), np.array(sstd_list)


def fit_threshold(fc, tc, polydeg=2):
    if len(fc) < polydeg + 1:
        return np.poly1d([np.max(tc) if len(tc) else 6.0])
    try:
        coeffs = np.polyfit(np.log(fc), tc, polydeg)
        return np.poly1d(coeffs)
    except Exception:
        return np.poly1d([np.max(tc) if len(tc) else 6.0])


def filter_peaks_dynamic_threshold(
    peaks,
    tobs: float,
    smin: float = 6.0,
    segwidth: float = 5.0,
    nstd: float = 6.0,
    minseg: int = 10,
    polydeg: int = 2,
    clrad: float = 0.1,
):
    if not peaks:
        return []

    sorted_peaks = sorted(peaks, key=lambda p: p.frequency)
    f = np.array([p.frequency for p in sorted_peaks], dtype=np.float64)
    s = np.array([p.snr for p in sorted_peaks], dtype=np.float32)

    clusters = cluster1d(f, clrad / tobs, already_sorted=True)
    sel_peaks = []
    for cl in clusters:
        best_idx = cl[np.argmax(s[cl])]
        best_peak = sorted_peaks[best_idx]
        if best_peak.snr >= smin:
            sel_peaks.append(best_peak)

    return sel_peaks
