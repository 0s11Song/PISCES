"""Experimental DAT folding reference, independent of PRESTO's turn buffer.

All times are relative to the spin epoch, in seconds. The input contains
sample-averaged intensities; drizzle assigns each finite sample by its time
overlap with phase bins, including wraparound. No interpolation of missing
phase coverage is performed.
"""
import argparse
from pathlib import Path
import struct

import numpy as np


def fold_samples(data, counts, dt, nbin, f0, fdot=0., fddot=0., phase0=0.,
                 method="drizzle"):
    """Return sum, exposure and squared weights in [subint, phase] order."""
    if method not in ("drizzle", "midpoint"):
        raise ValueError(f"Unknown DAT folding method: {method}")
    if dt <= 0 or nbin < 2 or min(counts) <= 0 or sum(counts) != len(data):
        raise ValueError("Invalid sample geometry")
    sums = np.zeros((len(counts), nbin))
    exposure = np.zeros_like(sums)
    weights2 = np.zeros_like(sums)

    def phase(t):
        return nbin * (phase0 + t * (f0 + t * (.5 * fdot + t * fddot / 6)))

    offset = 0
    for j, count in enumerate(counts):
        block = data[offset:offset + count].astype(np.float64)
        t = np.arange(offset, offset + count, dtype=np.float64) * dt
        if method == "midpoint":
            index = np.floor(phase(t + .5 * dt)).astype(np.int64) % nbin
            sums[j] = np.bincount(index, weights=block, minlength=nbin)
            exposure[j] = np.bincount(index, minlength=nbin)
            weights2[j] = exposure[j]
        else:
            lo = phase(t)
            # Evaluate each sample's local phase polynomial rather than
            # subtracting two large absolute phases to obtain its duration.
            linear = nbin * dt * (f0 + t * (fdot + .5 * fddot * t))
            quadratic = nbin * .5 * dt**2 * (fdot + fddot * t)
            cubic = nbin * dt**3 * fddot / 6
            width = linear + quadratic + cubic
            # DAT search periods exceed the sample time. Keep variance
            # accounting valid by disallowing repeated bin visits by one
            # sample (the normal Nyquist-limited search satisfies this).
            if np.any(linear <= 0) or np.any(width <= 0) or np.any(width > nbin - 1):
                raise ValueError("Sample phase is non-monotonic or spans a full profile")
            first = np.floor(lo).astype(np.int64)
            fractional = lo - first

            def sample_fraction(delta):
                u = np.clip(delta / width, 0, 1)
                if fdot or fddot:
                    # Invert the monotonic local cubic at each bin edge.
                    for _ in range(4):
                        error = u * (linear + u * (quadratic + u * cubic)) - delta
                        slope = linear + u * (2 * quadratic + 3 * u * cubic)
                        u = np.clip(u - error / slope, 0, 1)
                return u

            for k in range(int(np.ceil(width.max())) + 1):
                left = sample_fraction(np.clip(k - fractional, 0, width))
                right = sample_fraction(np.clip(k + 1 - fractional, 0, width))
                w = right - left
                index = (first + k) % nbin
                sums[j] += np.bincount(index, weights=w * block, minlength=nbin)
                exposure[j] += np.bincount(index, weights=w, minlength=nbin)
                weights2[j] += np.bincount(index, weights=w * w, minlength=nbin)
        offset += count
    return sums, exposure, weights2


def equal_exposure_profiles(sums, exposure, counts):
    """Convert fully covered rows to PRESTO's equal-exposure sum scale.

    Unobserved bins cannot be represented faithfully by a standard PFD and
    must not be filled with apparent signal. The caller must reduce npart or
    keep the original folding path if any bin has zero exposure.
    """
    if np.any(exposure <= 0):
        raise ValueError("Incomplete phase coverage; reduce npart")
    return sums / exposure * (np.asarray(counts)[:, None] / sums.shape[1])


def write_fixed_spin_pfd(dat, output, f0, fdot, fddot, npart, nbin, method):
    """Write a one-channel, fixed-spin DAT PFD without a PRESTO/archive pass.

    Preserve the .inf timing frame and DM; no period/DM refinement is done.
    Return the measured exposure and actual sample counts for validation.
    """
    dat = Path(dat)
    output = Path(output)
    fields = dict(line.rsplit("=", 1) for line in dat.with_suffix(".inf").read_text().splitlines()
                  if "=" in line)
    fields = {" ".join(key.split()): value.strip() for key, value in fields.items()}
    n = int(fields["Number of bins in the time series"])
    dt = float(fields["Width of each time series bin (sec)"])
    dm = float(fields["Dispersion measure (cm-3 pc)"])
    epoch = float(fields["Epoch of observation (MJD)"])
    bary = int(fields["Barycentered? (1=yes, 0=no)"])
    ra = fields["J2000 Right Ascension (hh:mm:ss.ssss)"]
    dec = fields["J2000 Declination (dd:mm:ss.ssss)"]
    # A real position is required by Multi's PFD header reader.
    if ":" not in ra or ":" not in dec:
        raise ValueError("A DAT PFD requires the original RA and Dec strings")
    data = np.memmap(dat, mode="r", dtype="<f4")
    if len(data) != n:
        raise ValueError("DAT size does not match .inf sample count")
    if (n < 2 or dt <= 0 or f0 <= 0 or npart < 1 or nbin < 2 or
            not np.isfinite([dt, dm, epoch, f0, fdot, fddot]).all()):
        raise ValueError("Invalid fixed-spin DAT geometry")
    if output.exists():
        raise FileExistsError(output)
    duration = n * dt
    min_freq = min(f0, f0 + duration * (fdot + .5 * fddot * duration))
    if fddot > 0 and 0 < -fdot / fddot < duration:
        t = -fdot / fddot
        min_freq = min(min_freq, f0 + t * (fdot + .5 * fddot * t))
    if min_freq <= 0:
        raise ValueError("Non-positive spin frequency")
    parts = min(npart, max(1, int(duration * min_freq)), n // 2)
    for parts in range(parts, 0, -1):
        # Unlike prepfold, retain all samples, including the final remainder.
        counts = np.diff(np.arange(parts + 1, dtype=np.int64) * n // parts)
        sums, exposure, weights2 = fold_samples(data, counts, dt, nbin, f0, fdot, fddot,
                                                method=method)
        if np.all(exposure > 0):
            break
    profiles = equal_exposure_profiles(sums, exposure, counts)
    stats = np.empty((parts, 7))
    for j, block in enumerate(np.split(data, np.cumsum(counts)[:-1])):
        var = block.var(dtype=np.float64, ddof=1)
        prof_var = var * (counts[j] / nbin)**2 * np.mean(weights2[j] / exposure[j]**2)
        # Scalar profile variance is an independent-sample approximation;
        # drizzle correlations and real DAT red noise are not calibrated here.
        redchi = profiles[j].var(ddof=1) / prof_var if prof_var else 0.
        stats[j] = (counts[j], block.mean(dtype=np.float64), var, nbin,
                    profiles[j].mean(), prof_var, redchi)
    p = 1 / f0
    pd = -fdot / f0**2
    pdd = 2 * fdot**2 / f0**3 - fddot / f0**2
    with output.open("xb") as stream:
        stream.write(struct.pack("<12i", 0, 1, 1, 1, parts, nbin, 1, 1, 1, 1, 1, 1))
        for value in (str(dat.resolve()), f"{p * 1000:.2f}ms_Cand", fields["Telescope used"],
                      str(output) + ".ps/CPS"):
            raw = value.encode()
            stream.write(struct.pack("<i", len(raw)) + raw)
        stream.write(struct.pack("<16s16s", ra.encode(), dec.encode()))
        stream.write(struct.pack("<9d", dt, 0., 1., 0. if bary else epoch, epoch if bary else 0.,
                                 0., float(fields["Central freq of low channel (Mhz)"]),
                                 float(fields["Channel bandwidth (Mhz)"]), dm))
        period_spin = (p, pd, pdd)
        zero_spin = (0., 0., 0.)
        for spin in (zero_spin if bary else period_spin, period_spin if bary else zero_spin,
                     (f0, fdot, fddot)):
            stream.write(struct.pack("<f4x3d", 0., *spin))
        stream.write(struct.pack("<7d", *([0.] * 7)))
        stream.write(struct.pack("<2d", p, pd))
        stream.write(profiles.astype("<f8").tobytes())
        stream.write(stats.astype("<f8").tobytes())
    return exposure, counts


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dat", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--period", type=float, required=True)
    parser.add_argument("--fdot", type=float, default=0.)
    parser.add_argument("--fddot", type=float, default=0.)
    parser.add_argument("--npart", type=int, required=True)
    parser.add_argument("--nbin", type=int, required=True)
    parser.add_argument("--method", choices=("drizzle", "midpoint"), default="drizzle")
    args = parser.parse_args()
    exposure, counts = write_fixed_spin_pfd(args.dat, args.output, 1 / args.period, args.fdot,
                                            args.fddot, args.npart, args.nbin, args.method)
    print(f"{args.output}: npart={len(counts)} nbin={args.nbin}, samples={counts.sum()}, "
          f"min_exposure={exposure.min():.6g}")
