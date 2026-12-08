"""Launch Multi with its own packages, excluding system/user binary packages.

Usage: python3 -I -S run_multi_predict.py --multi-dir /path/to/Multi --
       --ckpt /path/to/weights --outfile /path/to/results --pfd_dir /path/to/pfds
"""
import argparse
import json
import os
from pathlib import Path
import runpy
import sys


def main():
    # Also isolate direct invocations; callers should pass -I -S at startup so
    # that sitecustomize and .pth files cannot run before this script.
    if not sys.flags.no_site or not sys.flags.isolated:
        os.execv(sys.executable, [sys.executable, "-I", "-S", str(Path(__file__).resolve()), *sys.argv[1:]])
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--multi-dir", required=True, type=Path)
    parser.add_argument("--check-imports", action="store_true")
    parser.add_argument("predict_args", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    multi = args.multi_dir.resolve()
    packages = multi / ".venv" / "lib" / f"python{sys.version_info.major}.{sys.version_info.minor}" / "site-packages"
    predictor = multi / "predict.py"
    if not packages.is_dir() or not predictor.is_file():
        parser.error(f"Multi requires predict.py and matching Python package directory: {packages}")

    # -I -S starts with only the interpreter's stdlib/extension paths. Do not
    # call site.addsitedir: that would execute environment-specific .pth files.
    standard_library = [path for path in sys.path if path and "site-packages" not in path and "dist-packages" not in path]
    sys.path[:] = [str(multi), str(packages), *standard_library]
    os.environ.pop("PYTHONPATH", None)
    os.environ.pop("PYTHONHOME", None)
    os.environ["PYTHONNOUSERSITE"] = "1"
    os.environ["DEBUG"] = "0"  # tinygrad requires an integer, unlike build DEBUG=release.
    os.chdir(multi)
    fixed_batch = int(os.environ.get("PISCES_MULTI_FIXED_BATCH", "0"))
    if fixed_batch:
        from dataset import fixed_inference_batch
        print(f"Multi fixed inference batch: {fixed_inference_batch}", file=sys.stderr)
    if args.check_imports:
        from classifier import Multi_AI
        import numpy
        import sklearn
        print(json.dumps({"classifier": Multi_AI.__module__, "numpy": numpy.__file__,
                          "sklearn": sklearn.__file__, "sys_path": sys.path}))
        return
    forwarded = args.predict_args
    if forwarded[:1] == ["--"]:
        forwarded = forwarded[1:]
    sys.argv[:] = [str(predictor), *forwarded]
    runpy.run_path(str(predictor), run_name="__main__")


if __name__ == "__main__":
    main()
