#!/usr/bin/env python3
"""PISCES CoherentSearch Pipeline: GPU-Accelerated Coherent Harmonic Summing with Time-Domain Resampling Acceleration Search."""

import argparse
import json
import math
import os
import struct
import subprocess
import sys
import time
from pathlib import Path

PISCES_HOME = os.environ.get("PISCES_HOME", str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from coherent_search import run_gpu_coherent_search, resolve_coherent_period_range
from coherent_acceleration import add_coherent_accel_options, resolve_coherent_accel_options, coherent_accel_options
from archive_fold import add_archive_options
from memory_cache import add_memory_options, publish_memory_cache, release_native_cache
from crafts_screening import sift_coherent_candidates
from sifter import read_inf_metadata, limit_candidates, save_candidates
from pisces_pipeline import (
    parse_time_window, prepare_pipeline_cache, validate_reused_window, run_command, read_dat_manifest, selected_cuda_device,
    fold_command,
    read_fold_manifest, read_ml_scores, process_candidates, validate_screening_options, validate_dedispersion_mode,
    prepare_search_outputs, record_candidate_frames,
    cleanup_intermediate_files, run_singlepulse_search, add_cleanup_options, add_rfi_policy_options,
    add_multi_checkpoint_option, finalize_multi_outputs, dm_grid_options, add_singlepulse_options
)


def banner():
    print(r"""
========================================================================
    ____  ____ _____  ______ ______ _____ 
   / __ \/  _// ___/ / ____// ____// ___/ 
  / /_/ // /  \__ \ / /    / __/   \__ \  
 / ____// /  ___/ // /___ / /___  ___/ /  
/_/   /___/ /____/ \____//_____/ /____/   
  Pulsar Integrated Search & Candidate Extraction System
  Module: CoherentSearch (GPU Phase-Coherent Summing & Time Warp)
========================================================================
""")


def build_parser():
    parser = argparse.ArgumentParser(
        description="PISCES CoherentSearch Pipeline: GPU Coherent Harmonic Summing with Time-Domain Resampling Acceleration Search",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )

    # Input / Output
    parser.add_argument("filename", type=str, help="Path to input PSRFITS or Filterbank file")
    parser.add_argument("--outdir", type=str, default=None, help="Output directory; omitted: ./pisces_coherent_<basename>")
    add_cleanup_options(parser)
    add_singlepulse_options(parser)

    # DM Planning & Dedispersion
    parser.add_argument("--dm-min", type=float, default=0.0, help="Minimum DM trial")
    parser.add_argument("--dm-max", type=float, default=100.0, help="Maximum DM trial")
    parser.add_argument("--ddm", type=float, default=-1.0, help="Fixed DM step (overrides adaptive dmlist)")
    parser.add_argument("--sparseness", type=float, default=0.8, help="Adaptive DM grid spacing factor passed to dedisp")
    parser.add_argument("--tpulse", type=float, default=0.5e-3, help="Intrinsic pulse width in seconds for the adaptive DM grid")
    parser.add_argument("--dmlist", type=str, default="", help="Path to precomputed DM list file")
    parser.add_argument("--T", dest="time_window", type=parse_time_window, default="0:1", help="Fractional time window start:end, 0 <= start < end <= 1")
    parser.add_argument("--sumNsamp", "--downsamp", dest="sumNsamp", type=int, default=1, help="Downsampling factor")
    parser.add_argument("--gulp", type=int, default=16384, help="Gulp size in samples for dedispersion")
    parser.add_argument("--num-gulps", type=int, default=0, help="Limit number of gulps to process (0 = all)")
    add_rfi_policy_options(parser)
    parser.add_argument("--iqrm", action=argparse.BooleanOptionalAction, default=True, help="Enable GPU IQRM RFI mitigation")
    parser.add_argument("--iqrm-sigma", type=float, default=7.0, help="Positive IQRM threshold")
    parser.add_argument("--rad", type=int, default=None, help="IQRM radius in channels; omitted: 10%% of channels")
    parser.add_argument("--zap", type=str, default="", help="Channel zap list file")
    parser.add_argument("--skip-dedisp", action="store_true", help="Skip dedispersion stage if datfiles already exist in outdir")

    # CoherentSearch & Warp Acceleration Parameters
    min_period = parser.add_mutually_exclusive_group()
    min_period.add_argument("--pmin", type=float, default=0.0005, help="Minimum search period in seconds")
    max_period = parser.add_mutually_exclusive_group()
    max_period.add_argument("--pmax", type=float, default=None,
                            help="Maximum search period in seconds; omitted: actual DAT duration (one rotation)")
    parser.add_argument("--snr", "--threshold", dest="snr", type=float, default=5.5, help="CoherentSearch detection S/N threshold")
    min_period.add_argument("--fmax", "--hifreq", "--hiqfreq", "-hifreq", "-hiqfreq", dest="hifreq", type=float, default=None,
                        help="Highest CoherentSearch fundamental frequency in Hz, alternative to --pmin")
    max_period.add_argument("--fmin", "--lofreq", "--lowfreq", "-lofreq", "-lowfreq", dest="lofreq", type=float, default=None,
                        help="Lowest CoherentSearch frequency in Hz; alternative to --pmax")
    parser.add_argument("--blocksize", type=int, default=8192, help="CoherentSearch trial fundamentals per GPU chunk")
    parser.add_argument("--nharms", type=int, default=120, help="Number of harmonics to sum (phase-coherent)")
    parser.add_argument("--maxdecim", type=int, default=12, help="Maximum harmonic decimation factor")
    add_coherent_accel_options(parser)
    parser.add_argument("--ncands", type=int, default=100, help="Maximum candidate trials per DM trial")
    parser.add_argument("--zaplist", type=str, default="", help="Birdie zap list file for CoherentSearch")
    parser.add_argument("--c-bin", type=str, default=None, help="Explicit path to coherent_search binary")

    # Sifting
    parser.add_argument("--sift-sigma", type=float,
                        help="Override the default period/duty-cycle cuts with one S/N cut")
    parser.add_argument("--max-cands", type=int, default=0, help="Total raw-fold candidate limit after DAT screening (0 = unlimited)")
    parser.add_argument("--min-dm-hits", type=int, default=1, help="Minimum DM detections required for candidate")

    # Folding
    parser.add_argument("--bary", action="store_true", help="Resample search DAT to barycentric time and convert candidates for raw folding")
    parser.add_argument("--fold", action=argparse.BooleanOptionalAction, default=True, help="Enable or disable candidate folding")
    parser.add_argument("--nsub", type=int, default=None, help="Folding subbands; omitted: select by candidate period")
    parser.add_argument("--npart", type=int, default=None, help="Folding subintegrations; omitted: select by period/duration")
    parser.add_argument("--dat-msp-nbin", type=int, choices=(32, 64), default=32,
                        help="Phase bins for DAT Multi screening at frequency >= 33 Hz; final raw fold unchanged")
    parser.add_argument("--dat-min-cycles", type=float, default=1.,
                        help="Minimum rotations per DAT subintegration when possible; final raw fold unchanged")
    parser.add_argument("--nbin", type=int, default=None, help="Folding bins; omitted: select by candidate period")
    parser.add_argument("--runavg", action=argparse.BooleanOptionalAction, default=True, help="Subtract gulp mean before phase folding")
    parser.add_argument("--clfd", type=float, default=2., help="Time CLFD IQR multiplier; <=0 disables")
    add_archive_options(parser)

    parser.add_argument("--invDM", action="store_true", help="Reverse dedispersion in DAT and raw folding")
    parser.add_argument("--frac", type=float, default=0.30, help="DAT AI threshold for raw folding (strict >)")
    parser.add_argument("--pool-size", type=int, default=8, help="CPU workers for DAT folding, final prepfoldzz and PRESTO single-pulse search")

    # Machine Learning Candidate Screening (Multi/predict.py)
    parser.add_argument("--predict", action=argparse.BooleanOptionalAction, default=True, help="Enable or disable DAT PFD AI screening")
    add_multi_checkpoint_option(parser)
    parser.add_argument("--ml-prob", type=float, default=0.70, help="Probability threshold for AI pulsar selection")

    # Memory & Hardware
    add_memory_options(parser)
    parser.add_argument("--device", type=int, default=0, help="CUDA Device ID")

    return parser


def main():
    banner()
    parser = build_parser()
    args = parser.parse_args()
    resolve_coherent_accel_options(parser, args)
    validate_screening_options(parser, args)
    for name, threshold in (("--snr", args.snr), ("--sift-sigma", args.sift_sigma)):
        if threshold is not None and (not math.isfinite(threshold) or threshold <= 0):
            parser.error(f"{name} must be finite and positive")
    try:
        coherent_pmin, coherent_pmax = resolve_coherent_period_range(
            args.pmin, args.pmax, args.lofreq, args.hifreq)
        args.pmin = coherent_pmin
        args.pmax = coherent_pmax
    except ValueError as error:
        parser.error(str(error))

    input_path = os.path.abspath(args.filename)
    if not os.path.exists(input_path):
        print(f"Error: Input file {input_path} does not exist.")
        sys.exit(1)

    base = Path(input_path).stem
    orig_filename = Path(input_path).name
    outdir = os.path.abspath(args.outdir if args.outdir else f"./pisces_coherent_{base}")
    if not args.skip_dedisp and Path(outdir).exists() and any(Path(outdir).iterdir()):
        parser.error(f"Output directory must be empty to avoid mixing runs: {outdir}")
    os.makedirs(outdir, exist_ok=True)
    validate_reused_window(parser, args, outdir)
    Path(outdir, "run_config.json").write_text(json.dumps(vars(args), indent=2), encoding="utf-8")

    cuda_device = selected_cuda_device(args.device)
    print(f"[PIPELINE] Target Input:       {input_path}")
    print(f"[PIPELINE] Output Directory:   {outdir}")
    print(f"[PIPELINE] Selected CUDA Device: {cuda_device} (physical device {args.device})")
    period_max = f"{args.pmax:.4f} s" if args.pmax is not None else "DAT duration (automatic)"
    print(f"[PIPELINE] Coherent Search Band: {args.pmin:.4f} s to {period_max} (SNR >= {args.snr})")
    if args.a_min != 0.0 or args.a_max != 0.0:
        spacing = "DM-adaptive" if args.adaptive_accel else f"step {args.da:g} m/s^2"
        print(f"[PIPELINE] Time Warp Accel:    [{args.a_min:.2f}, {args.a_max:.2f}] m/s^2 ({spacing})")

    timing_report = {}
    total_start = time.time()

    # Stage 1 & 2: Dedispersion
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
    if args.invDM:
        dedisp_cmd.append("--invDM")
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
    if args.rad is not None:
        dedisp_cmd.extend(["--rad", str(args.rad)])
    if args.zap:
        dedisp_cmd.extend(["--zap", str(args.zap)])
    dedisp_cmd.extend(["--T", args.time_window])
    if args.num_gulps > 0:
        dedisp_cmd.extend(["--num-gulps", str(args.num_gulps)])

    memory_cache = None
    try:
        memory_cache = prepare_pipeline_cache(args, input_path, dedisp_cmd, outdir, timing_report)
        if args.skip_dedisp:
            print(f"[PIPELINE] Skipping Stage 1 & 2: Dedispersion (--skip-dedisp enabled).")
            timing_report["dedispersion_sec"] = 0.0
            datlist_path = os.path.join(outdir, "datfiles.txt")
            if not os.path.exists(datlist_path):
                raise FileNotFoundError(f"--skip-dedisp was specified, but dat manifest not found at: {datlist_path}")
        else:
            t_dedisp = run_command(dedisp_cmd, "Stage 1 & 2: GPU Dedispersion Pipeline")
            timing_report["dedispersion_sec"] = t_dedisp

            datlist_path = os.path.join(outdir, "datfiles.txt")
            if not os.path.exists(datlist_path):
                raise FileNotFoundError(f"datfiles manifest {datlist_path} was not created.")

        publish_memory_cache(memory_cache, args, outdir)
        validate_dedispersion_mode(outdir, args.invDM, args.iqrm_edge)
        prepare_search_outputs(args, outdir, base)
        dat_files, observation_sec = read_dat_manifest(datlist_path)
        if args.pmax is None:
            args.pmin, args.pmax = resolve_coherent_period_range(
                args.pmin, args.pmax, observation_sec=observation_sec)
            print(f"[PIPELINE] Resolved maximum coherent period: {args.pmax:.9g} s (one observed rotation)")
            Path(outdir, "run_config.json").write_text(json.dumps(vars(args), indent=2), encoding="utf-8")
        dm_grid = [read_inf_metadata(Path(p).with_suffix(".inf"))["dm"] for p in dat_files]

        # Stage 3: CoherentSearch with Time-Domain Resampling Acceleration
        print("\n[PIPELINE] >>> Stage 3: CoherentSearch (Time-Domain Resampling Acceleration)...")
        t_coh_start = time.time()
        cands_dir = Path(outdir) / "candidates"
        cands_dir.mkdir(parents=True, exist_ok=True)

        inf_paths = [str(p.with_suffix(".inf")) for p in dat_files]
        raw_candidates = run_gpu_coherent_search(
            inf_paths,
            **coherent_accel_options(args),
            period_min=args.pmin,
            period_max=args.pmax,
            snr_threshold=args.snr,
            nharms=args.nharms,
            blocksize=args.blocksize,
            maxdecim=args.maxdecim,
            device_id=args.device,
            outdir=str(cands_dir / "coherent"),
            zaplist=args.zaplist,
            c_bin=args.c_bin,
            ncands=args.ncands,
        )
        timing_report["coherent_search_sec"] = time.time() - t_coh_start
        print(f"[PIPELINE] CoherentSearch finished in {timing_report['coherent_search_sec']:.2f} s; found {len(raw_candidates)} raw detections.")

        # Stage 4: Sifting
        print("\n[PIPELINE] >>> Stage 4: Sifting & Deduplication...")
        t_sift_start = time.time()
        sifted = sift_coherent_candidates(
            raw_candidates,
            search_snr=args.snr, min_sigma=args.sift_sigma,
            period_min=args.pmin,
            period_max=args.pmax,
            min_dm_hits=args.min_dm_hits,
            observation_sec=observation_sec, dm_grid=dm_grid,
            accel_step=None if args.adaptive_accel else args.da
        )
        final_candidates = limit_candidates(sifted, 0)
        timing_report["sifting_sec"] = time.time() - t_sift_start

        record_candidate_frames(args, sifted)
        cands_txt = os.path.join(outdir, "candidates.txt")
        cands_json = os.path.join(outdir, "candidates.json")
        fold_cands_txt = os.path.join(outdir, "fold_candidates.txt")
        save_candidates(final_candidates, cands_txt, cands_json, dm_decimals=2)
        save_candidates(final_candidates, fold_cands_txt)
        print(f"[PIPELINE] Sifting Complete: {len(final_candidates)} candidates selected (saved to {cands_txt})")

        # Stage 5 & 6: Folding & AI Screening
        pfd_mapping = {}
        fold_input = args.mem_input or input_path

        top_candidates, top_scores = process_candidates(
            args, final_candidates, fold_input, outdir, base, observation_sec,
            cuda_device, timing_report)
        release_native_cache(memory_cache)

        singlepulse_plot = run_singlepulse_search(args, dat_files, outdir, base, timing_report)
        if args.rm_multi:
            finalize_multi_outputs(args, outdir, singlepulse_plot, cuda_device)
            return
        cleanup_intermediate_files(outdir, args.not_rm)
        total_elapsed = time.time() - total_start
        timing_report["total_sec"] = total_elapsed
        with open(os.path.join(outdir, "pipeline_summary.json"), "w") as f:
            json.dump({"input_file": input_path, "outdir": outdir,
                       "candidates_found": len(final_candidates),
                       "ai_selected": (len(top_scores) if args.fold_dspsr else
                                       sum(s["prob"] > args.ml_prob for s in top_scores)),
                       "ffa_direct": sum(c.cand_type == "FFA" for c in top_candidates),
                       **({"physical_selected": len(top_candidates)} if args.fold_dspsr else {}),
                       "timing": timing_report, "config": vars(args)}, f, indent=2)

        print("\n=================== PISCES CoherentSearch Complete ===================")
        print(f"Total Processing Time: {total_elapsed:.2f} s")
        for stage, duration in timing_report.items():
            if stage != "total_sec":
                print(f"  - {stage:<20}: {duration:.2f} s")
        print("======================================================================\n")

    finally:
        if memory_cache is not None:
            memory_cache.close()


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, RuntimeError, subprocess.CalledProcessError) as exc:
        print(f"PISCES failed: {exc}", file=sys.stderr)
        sys.exit(1)
