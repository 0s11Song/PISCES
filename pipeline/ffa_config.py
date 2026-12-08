"""Shared YAML settings for the FFA-capable pipeline entry points."""

import math
from pathlib import Path

import yaml

DEFAULT_FFA_CONFIG = Path(__file__).resolve().with_name("ffa_config.yaml")


def add_ffa_config_option(parser):
    parser.add_argument("--ffa-config", default=str(DEFAULT_FFA_CONFIG),
                        help="FFA search and candidate budget YAML file")


def read_ffa_yaml(path):
    with Path(path).open() as stream:
        document = yaml.safe_load(stream)
    if not isinstance(document, dict):
        raise ValueError("expected a YAML mapping")
    return document


def validate_ffa_segments(segments):
    if not isinstance(segments, list) or not segments:
        raise ValueError("segments must contain at least one period band")
    names = set()
    previous = None
    for row in segments:
        if not isinstance(row, list) or len(row) != 7:
            raise ValueError("each FFA segment requires seven fields")
        name, low, high, bmin, bmax, duty, snr = row
        if not isinstance(name, str) or not name or name in names:
            raise ValueError("FFA segment names must be unique nonempty strings")
        names.add(name)
        if (not all(type(v) in (int, float) and math.isfinite(v) for v in (low, high, duty, snr))
                or not 0 < low < high or not 0 < duty <= 1 or snr <= 0
                or (previous is not None and low != previous)):
            raise ValueError(f"Invalid FFA segment {name}: require contiguous ordered periods, positive S/N and duty in (0, 1]")
        if type(bmin) is not int or type(bmax) is not int or not 0 < bmin <= bmax:
            raise ValueError(f"Invalid FFA bins for segment {name}")
        previous = high


def load_ffa_config(path):
    config = read_ffa_yaml(DEFAULT_FFA_CONFIG)
    path = Path(path).expanduser().resolve()
    if path != DEFAULT_FFA_CONFIG:
        override = read_ffa_yaml(path)
        unknown = override.keys() - config.keys()
        if unknown:
            raise ValueError(f"Unknown FFA settings: {', '.join(sorted(map(str, unknown)))}")
        config.update(override)
    for key in ("period_min", "period_max", "snr_threshold", "a_min", "a_max", "da"):
        value = config[key]
        if value is None and key in ("period_min", "period_max", "snr_threshold"):
            continue
        if type(value) not in (int, float) or not math.isfinite(value):
            raise ValueError(f"FFA {key} must be a finite number")
        if key not in ("a_min", "a_max") and value <= 0:
            raise ValueError(f"FFA {key} must be positive")
    for key in ("bins_min", "bins_max", "batch_size", "max_cands"):
        value = config[key]
        if value is None and key in ("bins_min", "bins_max"):
            continue
        if type(value) is not int or value < (0 if key == "max_cands" else 1):
            raise ValueError(f"Invalid FFA integer setting: {key}")
    if config["a_min"] > config["a_max"]:
        raise ValueError("FFA a_min must not exceed a_max")
    if config["auto_segments"] is not None and type(config["auto_segments"]) is not bool:
        raise ValueError("FFA auto_segments must be true, false or null")
    validate_ffa_segments(config["segments"])
    return config


def configure_ffa(parser, args, mode):
    """Resolve YAML settings, preserving shared period/acceleration CLI bounds."""
    try:
        args.ffa_config = str(Path(args.ffa_config).expanduser().resolve())
        cfg = load_ffa_config(args.ffa_config)
        lower, upper = {"standard": (.1, 10.), "standalone": (.5, 20.),
                        "hybrid": (.5, 20.), "crafts": (.001, 6.44)}[mode]
        low = lower if cfg["period_min"] is None else cfg["period_min"]
        high = upper if cfg["period_max"] is None else cfg["period_max"]
        if mode == "hybrid":
            # The FFA band starts at the resolved CoherentSearch boundary.
            args.split_period = low if args.split_period is None else args.split_period
            args.pmax = high if args.pmax is None else args.pmax
            low, high = args.split_period, args.pmax
            for key in ("a_min", "a_max", "da"):
                value = getattr(args, key)
                if value is not None:
                    cfg[key] = value
                setattr(args, key, cfg[key])
        elif mode == "crafts" and args.engine == "ffa":
            args.pmin = low if args.pmin is None else args.pmin
            args.pmax = high if args.pmax is None else args.pmax
            low, high = args.pmin, min(args.pmax, 6.44)
        auto = (mode == "crafts") if cfg["auto_segments"] is None else cfg["auto_segments"]
        if auto and (cfg["bins_min"] is not None or cfg["bins_max"] is not None):
            raise ValueError("Automatic FFA segments do not accept bins_min/bins_max; set auto_segments: false")
        # Hybrid's low-frequency CLI can lower the effective split later.
        if not all(math.isfinite(v) and v > 0 for v in (low, high)) or (mode != "hybrid" and low >= high):
            raise ValueError("FFA requires finite 0 < period_min < period_max")
        if (not all(math.isfinite(cfg[k]) for k in ("a_min", "a_max", "da"))
                or cfg["a_min"] > cfg["a_max"] or cfg["da"] <= 0):
            raise ValueError("Invalid FFA acceleration grid")
        bmin, bmax = cfg["bins_min"], cfg["bins_max"]
        if bmin is not None and bmax is not None and bmin > bmax:
            raise ValueError("FFA bins_min must not exceed bins_max")
        args.ffa_pmin, args.ffa_pmax = low, high
        args.ffa_snr = cfg["snr_threshold"]
        args.ffa_a_min, args.ffa_a_max, args.ffa_da = cfg["a_min"], cfg["a_max"], cfg["da"]
        args.ffa_bins_min, args.ffa_bins_max = bmin, bmax
        args.ffa_batchsize, args.ffa_max_cands = cfg["batch_size"], cfg["max_cands"]
        args.ffa_auto_segments, args.ffa_segments = auto, cfg["segments"]
    except (OSError, ValueError, yaml.YAMLError, KeyError) as error:
        parser.error(f"Invalid --ffa-config {args.ffa_config}: {error}")


def ffa_search_options(args):
    """Used by all FFA engine calls; args also records settings in run_config.json."""
    return dict(period_min=args.ffa_pmin, period_max=args.ffa_pmax,
                snr_threshold=args.ffa_snr, a_min=args.ffa_a_min,
                a_max=args.ffa_a_max, da=args.ffa_da, bins_min=args.ffa_bins_min,
                bins_max=args.ffa_bins_max, batch_size=args.ffa_batchsize,
                auto_segments=args.ffa_auto_segments, segment_definitions=args.ffa_segments)
