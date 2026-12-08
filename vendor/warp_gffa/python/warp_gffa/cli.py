import argparse
import glob
import sys
from pathlib import Path

from warp_gffa.pipeline import run_pipeline


def parse_args():
    parser = argparse.ArgumentParser(
        description="warp_gffa: GPU Peasoup-style Warp + GAFFA Batch FFA + Riptide-style Clustering"
    )
    parser.add_argument(
        "inputs",
        nargs="*",
        help="List of .inf files or .dat files, or glob pattern",
    )
    parser.add_argument(
        "--inf-list",
        help="Text file containing list of .inf paths (manifest)",
    )
    parser.add_argument(
        "--pattern",
        help="Glob pattern for .inf files (e.g. 'basename_DM*.inf')",
    )
    parser.add_argument(
        "--a_min",
        type=float,
        default=0.0,
        help="Minimum acceleration trial (m/s^2), default: 0.0",
    )
    parser.add_argument(
        "--a_max",
        type=float,
        default=0.0,
        help="Maximum acceleration trial (m/s^2), default: 0.0",
    )
    parser.add_argument(
        "--da",
        type=float,
        default=1.0,
        help="Acceleration trial step (m/s^2), default: 1.0",
    )
    parser.add_argument(
        "--batch_size",
        type=int,
        default=16,
        help="Number of DM trials in GPU batch tile, default: 16",
    )
    parser.add_argument(
        "--pmin",
        type=float,
        default=0.1,
        help="Minimum search period in seconds, default: 0.1",
    )
    parser.add_argument(
        "--pmax",
        type=float,
        default=10.0,
        help="Maximum search period in seconds, default: 10.0",
    )
    parser.add_argument(
        "--bmin",
        type=int,
        default=256,
        help="Minimum phase bins, default: 256",
    )
    parser.add_argument(
        "--bmax",
        type=int,
        default=1024,
        help="Maximum phase bins, default: 1024",
    )
    parser.add_argument(
        "--snr-threshold",
        type=float,
        default=5.5,
        help="Initial peak detection threshold (GAFFA search), default: 5.5",
    )
    parser.add_argument(
        "--snr-min",
        type=float,
        default=7.0,
        help="Final candidate cluster threshold, default: 7.0",
    )
    parser.add_argument(
        "--device",
        type=int,
        default=0,
        help="GPU Device ID, default: 0",
    )
    parser.add_argument(
        "--outdir",
        default="./candidates",
        help="Output directory for candidate JSONs and CSV table, default: ./candidates",
    )
    parser.add_argument(
        "--preprocess-on-gpu",
        action="store_true",
        help="Perform detrending and normalization on GPU in-place before warping",
    )
    parser.add_argument(
        "--keep-harmonics",
        action="store_true",
        help="Do not filter candidates flagged as harmonics",
    )
    parser.add_argument(
        "--clrad",
        type=float,
        default=0.2,
        help="Clustering radius in units of 1/Tobs, default: 0.2",
    )
    return parser.parse_args()


def main():
    args = parse_args()

    inf_files = []
    if args.inf_list:
        with open(args.inf_list, "r") as f:
            for line in f:
                p = line.strip()
                if p:
                    inf_files.append(p)
    elif args.pattern:
        inf_files = sorted(glob.glob(args.pattern))
    elif args.inputs:
        for inp in args.inputs:
            if "*" in inp:
                inf_files.extend(sorted(glob.glob(inp)))
            else:
                inf_files.append(inp)

    # Convert .dat to .inf if given
    clean_infs = []
    for p in inf_files:
        if p.endswith(".dat"):
            clean_infs.append(p[:-4] + ".inf")
        elif p.endswith(".inf"):
            clean_infs.append(p)
        else:
            clean_infs.append(p + ".inf")

    # Exclude red noise
    filtered_infs = [
        p for p in clean_infs
        if not ("_red.inf" in p or "_red_" in p)
    ]

    if not filtered_infs:
        print("[ERROR] No valid .inf files found!")
        sys.exit(1)

    print(f"[INFO] Found {len(filtered_infs)} DM trials to process.")

    run_pipeline(
        inf_files=filtered_infs,
        a_min=args.a_min,
        a_max=args.a_max,
        da=args.da,
        batch_size=args.batch_size,
        period_min=args.pmin,
        period_max=args.pmax,
        bins_min=args.bmin,
        bins_max=args.bmax,
        snr_threshold=args.snr_threshold,
        snr_min=args.snr_min,
        device_id=args.device,
        outdir=args.outdir,
        preprocess_on_gpu=args.preprocess_on_gpu,
        clrad=args.clrad,
        remove_harmonics=not args.keep_harmonics,
    )


if __name__ == "__main__":
    main()
