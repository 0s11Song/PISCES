"""Keep FFTW after PRESTO objects so --as-needed retains its dependency."""
import argparse
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("presto", type=Path)
    args = parser.parse_args()
    makefile = args.presto / "src/Makefile"
    source = makefile.read_text()
    before = "$(PRESTOOBJS) $(ERFALINK) $(GSLLINK)"
    after = "$(PRESTOOBJS) $(FFTLINK) $(ERFALINK) $(GSLLINK)"
    if before not in source and after not in source:
        raise ValueError("PRESTO shared-library link rule was not found")
    updated = source.replace(before, after).replace(
        "libpresto$(LIBSUFFIX): $(PRESTOOBJS)\n",
        "libpresto$(LIBSUFFIX): $(PRESTOOBJS) Makefile\n")
    if updated != source:
        makefile.write_text(updated)
    print(f"FFTW link order verified: {makefile}")


if __name__ == "__main__":
    main()
