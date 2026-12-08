import csv
import json
import logging
import os
import time
from pathlib import Path
import numpy as np

from warp_gffa.infodata import read_inf
from warp_gffa.searcher import WarpFfaSearcher
from warp_gffa.peak_detection import filter_peaks_dynamic_threshold
from warp_gffa.candidate import cluster_and_flag_peaks

log = logging.getLogger("warp_gffa.pipeline")


def accel_list(a_min: float, a_max: float, da: float) -> list[float]:
    if abs(a_max - a_min) < 1e-9:
        return [float(a_min)]
    if da <= 0:
        raise ValueError(f"da must be positive, got {da}")
    accels = []
    curr = a_min
    while curr <= a_max + 1e-9:
        accels.append(round(curr, 6))
        curr += da
    return accels


def load_dat_file(dat_path: str, nsamples: int) -> np.ndarray:
    data = np.fromfile(dat_path, dtype=np.float32)
    if data.size < nsamples:
        data = np.pad(data, (0, nsamples - data.size), "constant", constant_values=0.0)
    elif data.size > nsamples:
        data = data[:nsamples]
    return data


def run_pipeline(
    inf_files: list[str],
    a_min: float = 0.0,
    a_max: float = 0.0,
    da: float = 1.0,
    batch_size: int = 16,
    period_min: float = 0.1,
    period_max: float = 10.0,
    bins_min: int = 256,
    bins_max: int = 1024,
    min_periods: int = 2,
    duty_cycle_max: float = 0.20,
    width_trial_spacing: float = 1.5,
    snr_threshold: float = 6.0,
    snr_min: float = 7.0,
    device_id: int = 0,
    outdir: str = "./candidates",
    preprocess_on_gpu: bool = False,
    clrad: float = 0.2,
    remove_harmonics: bool = True,
    apply_dynamic_threshold: bool = True,
):
    if not inf_files:
        raise ValueError("No inf files provided to pipeline")

    outpath = Path(outdir)
    outpath.mkdir(parents=True, exist_ok=True)

    # 1. Inspect metadata from first inf file
    info_list = []
    for p in inf_files:
        try:
            info = read_inf(p)
            dat_p = str(Path(p).with_suffix(".dat"))
            if not os.path.exists(dat_p):
                print(f"[WARN] dat file missing for {p}, skipping")
                continue
            info_list.append((info, dat_p))
        except Exception as e:
            print(f"[WARN] Failed to read {p}: {e}")

    if not info_list:
        raise RuntimeError("No valid inf/dat pairs found")

    first_info = info_list[0][0]
    nsamples = first_info.N
    tsamp = first_info.dt
    tobs = nsamples * tsamp

    print(f"[INFO] Target: {first_info.object} | DM trials: {len(info_list)} | N={nsamples} | tsamp={tsamp:.6e}s | Tobs={tobs:.2f}s")

    # 2. Acceleration steps
    accels = accel_list(a_min, a_max, da)
    print(f"[INFO] Acceleration search: {len(accels)} trials | range [{a_min:+.2f}, {a_max:+.2f}] | da={da:.4f} m/s^2")

    # 3. Create GPU searcher ONCE
    print(f"[INFO] Initializing WarpFfaSearcher on GPU {device_id} (tile_size={batch_size})...")
    searcher = WarpFfaSearcher(
        nsamples=nsamples,
        tsamp=tsamp,
        period_min=period_min,
        period_max=period_max,
        bins_min=bins_min,
        bins_max=bins_max,
        min_periods=min_periods,
        duty_cycle_max=duty_cycle_max,
        width_trial_spacing=width_trial_spacing,
        series_tile_size=batch_size,
        enable_gpu_preprocess=preprocess_on_gpu,
        device_id=device_id,
    )

    all_peaks = []
    t_start = time.time()
    total_ffa_runs = 0

    # 4. Process DMs in batches of size batch_size
    n_batches = (len(info_list) + batch_size - 1) // batch_size
    for b_idx in range(n_batches):
        batch_items = info_list[b_idx * batch_size : (b_idx + 1) * batch_size]
        n_in_batch = len(batch_items)
        batch_dms = [item[0].DM for item in batch_items]

        print(f"\n[INFO] Batch {b_idx + 1}/{n_batches}: Loading {n_in_batch} DMs (DM range [{min(batch_dms):.2f}, {max(batch_dms):.2f}])...")
        t_b0 = time.time()

        # Load time series from disk
        batch_array = np.zeros((n_in_batch, nsamples), dtype=np.float32)
        for i, (info, dat_p) in enumerate(batch_items):
            batch_array[i] = load_dat_file(dat_p, nsamples)

        # H2D transfer once per batch
        searcher.load_dm_batch(batch_array, dms=batch_dms, preprocess_on_gpu=preprocess_on_gpu)
        t_load = time.time() - t_b0
        print(f"  -> Loaded {n_in_batch} DMs to GPU in {t_load:.2f} s")

        # Acceleration loop on GPU
        t_acc0 = time.time()
        batch_peaks_by_trial = {i: [] for i in range(n_in_batch)}

        for a in accels:
            peaks = searcher.search_acceleration(accel=a, snr_threshold=snr_threshold)
            total_ffa_runs += n_in_batch
            for p in peaks:
                batch_peaks_by_trial[p.series_index].append(p)

        t_acc = time.time() - t_acc0
        print(f"  -> Searched {len(accels)} accels on {n_in_batch} DMs in {t_acc:.2f} s ({t_acc / (len(accels) * n_in_batch) * 1e3:.2f} ms per (accel, DM))")

        # Filter peaks per (accel, DM) with dynamic threshold if requested
        for s_idx in range(n_in_batch):
            series_peaks = batch_peaks_by_trial[s_idx]
            if not series_peaks:
                continue
            if apply_dynamic_threshold:
                # Group by accel to evaluate local baseline
                accel_groups = {}
                for p in series_peaks:
                    accel_groups.setdefault(p.accel, []).append(p)
                for a_val, group in accel_groups.items():
                    filt = filter_peaks_dynamic_threshold(group, tobs=tobs, smin=snr_threshold)
                    all_peaks.extend(filt)
            else:
                all_peaks.extend(series_peaks)

    searcher.close()
    t_search_total = time.time() - t_start
    print(f"\n[INFO] FFA search complete in {t_search_total:.2f} s. Total raw peaks: {len(all_peaks)}")

    # 5. Cluster and flag harmonics across DMs and accelerations
    print(f"[INFO] Clustering peaks across DMs and accelerations (clrad={clrad}/Tobs, snr_min={snr_min})...")
    fmin_obs = first_info.fbot * 1e6 if first_info.fbot > 0 else 1.1e9
    fmax_obs = (first_info.fbot + first_info.bandwidth) * 1e6 if first_info.bandwidth > 0 else 1.5e9

    candidates = cluster_and_flag_peaks(
        all_peaks,
        tobs=tobs,
        fmin_obs=fmin_obs,
        fmax_obs=fmax_obs,
        clrad=clrad,
        remove_harmonics=remove_harmonics,
        snr_min=snr_min,
    )

    print(f"[INFO] Found {len(candidates)} candidate clusters exceeding SNR {snr_min}!")

    # 6. Save results
    csv_path = outpath / "candidates.csv"
    with open(csv_path, "w", newline="") as csv_f:
        writer = csv.writer(csv_f)
        writer.writerow([
            "rank", "period_s", "freq_hz", "dm", "accel_mps2",
            "snr", "width_bins", "ducy", "npeaks",
            "is_harmonic", "fundamental_rank", "hfrac"
        ])
        for c in candidates:
            s = c.summary_dict()
            hfrac_str = f"{s['hfrac_num']}/{s['hfrac_denom']}" if s["is_harmonic"] else ""
            writer.writerow([
                s["rank"], f"{s['period']:.9f}", f"{s['freq']:.6f}",
                f"{s['dm']:.2f}", f"{s['accel']:.4f}",
                f"{s['snr']:.2f}", s["width"], f"{s['ducy']:.4f}",
                s["npeaks"], s["is_harmonic"], s["fundamental_rank"], hfrac_str
            ])
    print(f"[INFO] Saved summary table to {csv_path}")

    # Save individual JSONs
    tsmeta = {
        "basename": first_info.basenm,
        "telescope": first_info.telescope,
        "instrument": first_info.instrument,
        "source_name": first_info.object,
        "raj": first_info.raj,
        "decj": first_info.decj,
        "mjd": first_info.mjd,
        "nsamp": nsamples,
        "tsamp": tsamp,
        "tobs": tobs,
        "fbot": first_info.fbot,
        "bandwidth": first_info.bandwidth,
    }

    for c in candidates:
        json_path = outpath / f"candidate_{c.rank:04d}.json"
        with open(json_path, "w") as jf:
            json.dump(c.to_riptide_json_dict(tsmeta), jf, indent=2)

    print(f"[INFO] Exported {len(candidates)} candidate JSON files to {outpath}")
    return candidates
