"""Peasoup-style acceleration spacing for CoherentSearch (SI units)."""

import argparse
import math

C = 299792458.0


def add_coherent_accel_options(parser, *, shared_ffa=False):
    if not shared_ffa:
        parser.add_argument("--a-min", type=float, default=0.0, help="Minimum CoherentSearch acceleration (m/s^2)")
        parser.add_argument("--a-max", type=float, default=0.0, help="Maximum CoherentSearch acceleration (m/s^2)")
        parser.add_argument("--da", type=float, default=None, help="Fixed CoherentSearch step (m/s^2); omitted: adaptive")
    parser.add_argument("--adaptive-accel", action=argparse.BooleanOptionalAction, default=None,
                        help="DM-dependent CoherentSearch spacing (default unless --da is supplied)")
    parser.add_argument("--acc-tol", type=float, default=1.10, help="Acceleration pulse-broadening tolerance (>1)")
    parser.add_argument("--acc-pulse-width-us", type=float, default=64.0,
                        help="Minimum intrinsic pulse width for adaptive acceleration (microseconds)")


def resolve_coherent_accel_options(parser, args):
    if args.adaptive_accel is None:
        args.adaptive_accel = args.da is None
    if args.da is None:
        args.da = 1.0
    if not all(math.isfinite(v) for v in (args.a_min, args.a_max, args.da, args.acc_tol, args.acc_pulse_width_us)):
        parser.error("CoherentSearch acceleration options must be finite")
    if args.a_min > args.a_max or args.da <= 0 or args.acc_tol <= 1 or args.acc_pulse_width_us <= 0:
        parser.error("Require ordered acceleration bounds, --da > 0, --acc-tol > 1 and positive pulse width")


def coherent_accel_options(args):
    return dict(a_min=args.a_min, a_max=args.a_max, da=args.da,
                adaptive_accel=args.adaptive_accel, acc_tol=args.acc_tol,
                acc_pulse_width_us=args.acc_pulse_width_us)


def adaptive_acceleration_step(meta, acc_tol=1.10, pulse_width_us=64.0):
    """Use the actual DAT cadence and duration, with residual DM in the input channels."""
    try:
        low = meta["fmin_mhz"]
        channel_width = abs(meta["channel_width_mhz"])
        nchans = meta["nchans"]
    except KeyError as error:
        raise ValueError("Adaptive acceleration requires low-channel frequency, channel width and channel count in INF; use --no-adaptive-accel for legacy DATs") from error
    centre = low + (nchans - 1) * channel_width / 2
    bottom, top = (centre - channel_width / 2) / 1000, (centre + channel_width / 2) / 1000
    if not (nchans >= 1 and 0 < bottom < top and acc_tol > 1 and pulse_width_us > 0):
        raise ValueError("Invalid frequency metadata or adaptive acceleration parameters")
    # DM in PISCES INF is the magnitude of the trial residual DM, including invDM.
    smear = 4.15e-3 * abs(meta["dm"]) * (bottom**-2 - top**-2)
    width = math.sqrt(smear**2 + meta["dt"]**2 + (pulse_width_us * 1e-6)**2)
    duration = meta["N"] * meta["dt"]
    return 48 * C * width / duration**2 * math.sqrt(acc_tol**2 - 1)


def adaptive_acceleration_trials(a_min, a_max, step):
    """Cover the full range with gaps <= step; anchor at zero when included."""
    if a_min == a_max:
        return [float(a_min)]
    if not math.isfinite(step) or step <= 0 or a_min > a_max:
        raise ValueError("Invalid adaptive acceleration grid")
    bounds = [a_min, 0., a_max] if a_min < 0 < a_max else [a_min, a_max]
    trials = [float(a_min)]
    for low, high in zip(bounds, bounds[1:]):
        intervals = math.ceil((high - low) / step)
        # Equal intervals avoid a tiny leftover step next to either endpoint.
        trials.extend(low + (high - low) * i / intervals for i in range(1, intervals))
        trials.append(float(high))
    return trials


def acceleration_cell(trials, index):
    """Nearest-template interval, clipped to the requested search endpoints."""
    value = trials[index]
    low = (trials[index - 1] + value) / 2 if index else value
    high = (value + trials[index + 1]) / 2 if index + 1 < len(trials) else value
    return (low, high)
