#!/usr/bin/env python3
"""CRAFTS standalone CoherentSearch with DM < 1200 and optional single-pulse search."""

import math
import subprocess
import sys
from pathlib import Path

import pisces_pipeline as pipeline
from crafts_screening import COHERENT_PROFILE_CUTS
from ffa_config import configure_ffa


def build_parser():
    return pipeline.build_parser(crafts=True)


def main():
    parser = build_parser()
    args = parser.parse_args()
    if args.sp_only:
        args.engine = "singlepulse"
        print("[CRAFTS] Single-pulse search and diagnostics only")
    configure_ffa(parser, args, "crafts")
    if args.pmin is None:
        args.pmin = .0013 if args.engine == "coh" else .001
    default_pmax = args.pmax is None
    if default_pmax:
        args.pmax = 6.44
    if args.blocksize is None:
        args.blocksize = 16384 if args.engine == "coh" else 8192
    if args.hifreq is not None:
        if args.engine != "coh":
            parser.error("--hifreq applies to the standalone --coh search")
        if not math.isfinite(args.hifreq) or args.hifreq <= 0:
            parser.error("--hifreq requires a positive finite frequency")
    if (not all(math.isfinite(v) for v in (args.pmin, args.pmax))
            or not 0 < args.pmin < args.pmax):
        parser.error("Require finite 0 < --pmin < --pmax")
    if args.pmax > 6.44:
        print("[CRAFTS] Limiting --pmax to 6.44 s, matching the CRAFTS observation policy")
        args.pmax = 6.44
    if args.pmin >= args.pmax:
        parser.error("--pmin must be below the CRAFTS 6.44 s period cap")
    if not args.sp_only and args.dm_min >= args.periodic_dm_max:
        parser.error("Periodic search requires --dm-min < 1200")
    if not math.isfinite(args.single_dm_false_alarms) or args.single_dm_false_alarms < 0:
        parser.error("--single-dm-false-alarms must be finite and non-negative")
    args.accel = args.engine == "accel"
    zero_drift = args.zmax == args.wmax == 0
    if args.msp_dat_refold and not (args.accel and zero_drift and args.fold and args.predict
                                    and args.fft_sift_policy != "legacy"):
        parser.error("--msp-dat-refold requires zmax=wmax=0 ACCEL, amplitude S/N sifting, and DAT Multi")
    coh_min = pipeline.CRAFTS_COH_MIN_PERIOD
    if args.coh_long is None:
        args.coh_long = args.accel and zero_drift and args.pmax > coh_min
    elif args.coh_long and (not args.accel or args.pmax <= coh_min):
        parser.error(f"--coh-long requires ACCEL and --pmax > {coh_min:g} s")
    args.coh = args.engine == "coh" or args.coh_long
    if args.coh_native_period_snr is not None:
        if not args.coh:
            parser.error("--coh-native-period-snr requires CoherentSearch")
        if any(not math.isfinite(snr) or snr <= 0 for snr in args.coh_native_period_snr):
            parser.error("--coh-native-period-snr values must be finite and positive")
    args.ffa = args.engine == "ffa"
    args.fft_period_sigmas = None
    if args.fft_sift_policy == "legacy":
        args.fft_period_sigmas = [5., 4., 3.]
    args.coh_profile_sift = (args.engine == "coh" and args.coh_sigma is None
                             and args.coh_period_snr is None)
    if args.coh_profile_sift:
        args.coh_period_sigmas = None
        args.coh_sigma = args.coh_snr
    elif args.coh_period_snr is None:
        args.coh_period_sigmas = [7., 6., 6.] if args.coh_sigma is None else [args.coh_sigma] * 3
        args.coh_sigma = min(args.coh_period_sigmas)
    else:
        if not args.coh:
            parser.error("--coh-period-snr requires CoherentSearch")
        if any(not math.isfinite(snr) or snr <= 0 for snr in args.coh_period_snr):
            parser.error("--coh-period-snr values must be finite and positive")
        args.coh_period_sigmas = None
        args.coh_sigma = min(args.coh_period_snr)
    args.sigma = min(args.fft_period_sigmas) if args.fft_sift_policy == "legacy" else 2.
    if args.accel and args.fft_sift_policy != "legacy":
        print(f"[CRAFTS] ACCEL sifting policy {args.fft_sift_policy}. "
              "Amplitude S/N thresholds are calculated from period, harmonic count, "
              "DAT duration, DM trials and search templates. Gaussian sigma is recorded separately.")
    elif args.accel:
        short, mid, long = args.fft_period_sigmas
        print(f"[CRAFTS] ACCEL sigma: P < 100 ms: {short:g}; "
              f"100 <= P < 1000 ms: {mid:g}; P >= 1000 ms: {long:g}")
    if args.coh_long:
        print(f"[CRAFTS] ACCEL sifting retains P < {pipeline.CRAFTS_ACCEL_MAX_PERIOD:g} s. "
              f"CoherentSearch covers {max(coh_min, args.pmin):g} to {args.pmax:g} s.")
    if args.coh_profile_sift:
        print("[CRAFTS] CoherentSearch profile S/N cuts. Require adjacent DM support "
              "below S/N 8 and at all S/N for P >= 1 s.")
        for label, (usual, narrow, broad) in zip(
                ("P < 10 ms", "10 <= P < 100 ms", "100 <= P < 1000 ms", "P >= 1000 ms"),
                COHERENT_PROFILE_CUTS):
            duty, snr = narrow
            cuts = f"{label}: usual {usual:.2f}, duty <= {duty:.1%}: {snr:.2f}"
            if broad is not None:
                duty, snr = broad
                cuts += f", duty > {duty:.1%}: {snr:.2f}"
            print(f"[CRAFTS]   {cuts}")
    elif args.coh_period_snr is not None:
        short, mid, long = args.coh_period_snr
        print(f"[CRAFTS] CoherentSearch isolated-DM S/N: P < 10 ms: {short:g}; "
              f"10 <= P < 100 ms: {mid:g}; P >= 100 ms: {long:g}. "
              f"Contiguous DM groups: {args.coh_sigma:g}")
    elif args.coh:
        short, long, _ = args.coh_period_sigmas
        print(f"[CRAFTS] CoherentSearch S/N: P < 100 ms: {short:g}; P >= 100 ms: {long:g}")
    args.fmin, args.fmax = 1 / args.pmax, 1 / args.pmin
    args.coh_period_min = max(coh_min, args.pmin) if args.coh_long else args.pmin
    if args.engine == "coh":
        # Keep the low-frequency search grid for short-period harmonics.
        args.coh_sift_period_max = 6. if default_pmax else args.pmax
        if args.pmin >= args.coh_sift_period_max:
            parser.error("--pmin must be below the sifting limit. Set --pmax for a longer-period search.")
        args.hifreq = min(85. if args.hifreq is None else args.hifreq, args.fmax)
        print(f"[CRAFTS] CoherentSearch trial fundamentals up to {args.hifreq:g} Hz, "
              f"candidate spin periods {args.pmin:g} to {args.pmax:g} s. "
              f"Sifting retains P <= {args.coh_sift_period_max:g} s.")
    else:
        args.hifreq = 1 / args.coh_period_min
    args.ffa_pmin, args.ffa_pmax = args.pmin, args.pmax
    if args.outdir is None:
        args.outdir = f"./pisces_CRAFTS_{Path(args.filename).stem}"
    pipeline.main(parser, args)


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, RuntimeError, subprocess.CalledProcessError) as exc:
        print(f"PISCES CRAFTS failed: {exc}", file=sys.stderr)
        sys.exit(1)
