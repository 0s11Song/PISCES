import os
import shlex
import subprocess
import sys
from pathlib import Path

DEFAULT_LIMITS = (500, 100, 20)


def add_singlepulse_options(parser):
    from singlepulse_astroflow import ONNX_MODEL
    parser.add_argument('--s', dest='searchsinglepulse', action='store_true',
                        help='Run PRESTO single-pulse search, AstroFlow screening and candidate diagnostics')
    parser.add_argument('--sp-ncpus', type=int, help='CPU workers for single-pulse search and diagnostics; omitted: pool size, minus one during CRAFTS overlap')
    parser.add_argument('--sp-model', default=str(ONNX_MODEL), metavar='FILE',
                        help='AstroFlow ONNX detector for single-pulse screening. Uses the bundled model when omitted')
    parser.add_argument('--sp-plot-limits', type=int, nargs=3, metavar=('PRIORITY', 'REVIEW', 'RFI'), default=(0, 0, 0),
                        help='Maximum diagnostic plots per class after screening. Zero is unlimited. All selected candidates are plotted by default')


def run_presto_singlepulse_list(dat_files, working_path, base, sigma_min,
                                ncpus):
    manifest = os.path.abspath(
        os.path.join(working_path, base + ".singlepulse.dat.list")
    )
    outbase = os.path.abspath(os.path.join(working_path, base))
    with open(manifest, "w") as outfile:
        for dat_file in dat_files:
            outfile.write(os.path.abspath(dat_file) + "\n")

    command = [
        sys.executable,
        str(Path(__file__).resolve().parents[1] / "bin" / "single_pulse_search.py"),
        "--list", manifest,
        "--ncpus", str(ncpus),
        "--outbase", base,
        "-m", "100",
        "-t", str(sigma_min),
        "-b",
        "-f",
    ]
    print("Executing PRESTO singlepulse list command:")
    print(" ".join(shlex.quote(part) for part in command))
    # PGPLOT truncates long device filenames. Search inputs stay absolute,
    # while the plot is opened by its short basename inside the output folder.
    subprocess.run(command, check=True, cwd=os.path.abspath(working_path))

    summary_plot = outbase + "_singlepulse.ps"
    if not os.path.isfile(summary_plot):
        raise RuntimeError(
            "PRESTO singlepulse list search did not create %s" % summary_plot
        )
    return summary_plot
