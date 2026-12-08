import json
from pathlib import Path
from fractions import Fraction
import numpy as np

from warp_gffa.clustering import cluster1d
from warp_gffa.harmonic_testing import htest


class PeakCluster(list):
    def __init__(self, peaks, rank=None, parent_fundamental=None, hfrac=None):
        super().__init__(peaks)
        self.rank = rank
        self.parent_fundamental = parent_fundamental
        self.hfrac = hfrac

    @property
    def is_harmonic(self):
        return self.parent_fundamental is not None

    @property
    def fundamental_rank(self):
        return self.parent_fundamental.rank if self.is_harmonic else self.rank

    @property
    def centre(self):
        return max(self, key=lambda p: p.snr)

    def summary_dict(self):
        c = self.centre
        return {
            "rank": self.rank,
            "period": float(c.period),
            "freq": float(c.frequency),
            "dm": float(c.dm),
            "accel": float(c.accel),
            "snr": float(c.snr),
            "width": int(c.width),
            "ducy": float(c.duty_cycle),
            "npeaks": len(self),
            "is_harmonic": self.is_harmonic,
            "fundamental_rank": self.fundamental_rank,
            "hfrac_num": self.hfrac.numerator if self.is_harmonic and self.hfrac else 0,
            "hfrac_denom": self.hfrac.denominator if self.is_harmonic and self.hfrac else 0,
        }

    def to_riptide_json_dict(self, tsmeta=None):
        c = self.centre
        data = {
            "params": {
                "period": float(c.period),
                "freq": float(c.frequency),
                "dm": float(c.dm),
                "accel": float(c.accel),
                "width": int(c.width),
                "ducy": float(c.duty_cycle),
                "snr": float(c.snr),
            },
            "cluster": {
                "rank": self.rank,
                "npeaks": len(self),
                "is_harmonic": self.is_harmonic,
                "fundamental_rank": self.fundamental_rank,
                "hfrac": str(self.hfrac) if self.hfrac else "",
                "peaks": [
                    {
                        "period": p.period,
                        "freq": p.frequency,
                        "dm": p.dm,
                        "accel": p.accel,
                        "snr": p.snr,
                        "width": p.width,
                    }
                    for p in self
                ],
            },
        }
        if tsmeta:
            data["tsmeta"] = tsmeta
        return data


def cluster_and_flag_peaks(
    peaks,
    tobs: float,
    fmin_obs: float = 1.1e9,
    fmax_obs: float = 1.5e9,
    clrad: float = 0.2,
    denom_max: int = 100,
    phase_distance_max: float = 1.0,
    dm_distance_max: float = 3.0,
    snr_distance_max: float = 5.0,
    remove_harmonics: bool = False,
    snr_min: float = 7.0,
) -> list[PeakCluster]:
    if not peaks:
        return []

    # Sort all peaks by frequency
    sorted_peaks = sorted(peaks, key=lambda p: p.frequency)
    freqs = np.array([p.frequency for p in sorted_peaks], dtype=np.float64)

    # 1D friends-of-friends on frequency
    cluster_ids = cluster1d(freqs, clrad / tobs, already_sorted=True)

    clusters = [
        PeakCluster([sorted_peaks[i] for i in ids])
        for ids in cluster_ids
    ]

    # Sort clusters by decreasing S/N
    clusters.sort(key=lambda c: c.centre.snr, reverse=True)

    # Assign ranks
    for rank, cl in enumerate(clusters):
        cl.rank = rank

    # Flag harmonics
    for i, c_test in enumerate(clusters):
        if c_test.is_harmonic:
            continue
        for j in range(i + 1, len(clusters)):
            c_cand = clusters[j]
            if c_cand.is_harmonic:
                continue
            related, fraction = htest(
                c_test.centre,
                c_cand.centre,
                tobs=tobs,
                fmin=fmin_obs,
                fmax=fmax_obs,
                denom_max=denom_max,
                phase_distance_max=phase_distance_max,
                dm_distance_max=dm_distance_max,
                snr_distance_max=snr_distance_max,
            )
            if related:
                c_cand.parent_fundamental = c_test
                c_cand.hfrac = fraction

    # Filter candidates
    results = []
    for cl in clusters:
        if cl.centre.snr < snr_min:
            continue
        if remove_harmonics and cl.is_harmonic:
            continue
        results.append(cl)

    return results
