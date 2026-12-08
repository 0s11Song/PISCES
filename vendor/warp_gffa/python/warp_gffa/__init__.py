"""
warp_gffa: GPU Acceleration Warping + GAFFA FFA Search + Riptide-style Clustering
"""

from warp_gffa.searcher import WarpFfaSearcher, WarpPeak
from warp_gffa.infodata import read_inf, InfoData
from warp_gffa.clustering import cluster1d
from warp_gffa.peak_detection import filter_peaks_dynamic_threshold, segment_stats, fit_threshold
from warp_gffa.harmonic_testing import htest, hdiag
from warp_gffa.candidate import PeakCluster, cluster_and_flag_peaks
from warp_gffa.pipeline import run_pipeline

__version__ = "0.1.0"
__all__ = [
    "WarpFfaSearcher",
    "WarpPeak",
    "read_inf",
    "InfoData",
    "cluster1d",
    "filter_peaks_dynamic_threshold",
    "segment_stats",
    "fit_threshold",
    "htest",
    "hdiag",
    "PeakCluster",
    "cluster_and_flag_peaks",
    "run_pipeline",
]
