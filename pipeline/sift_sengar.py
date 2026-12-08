"""Screen PDMP candidates with matched S/N measurements on CLFD archives."""

import argparse
import csv
import hashlib
import json
import math
import re
import subprocess
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import yaml


DEFAULT_SCREENING_CONFIG = Path(__file__).with_name("CRAFTS_postfold_screening.yaml")


def load_screening_policy(config_path=None, min_fold_snr=None, min_fold_dm=None):
    """Load and validate one effective post-fold screening policy."""
    path = Path(config_path or DEFAULT_SCREENING_CONFIG).expanduser().resolve()
    text = path.read_text()
    document = yaml.safe_load(text)
    if not isinstance(document, dict):
        raise ValueError(f"Screening config must contain a mapping: {path}")

    top_keys = {"version", "name", "ordinary", "msp", "slow_broad", "physical"}
    if set(document) != top_keys:
        missing = sorted(top_keys - set(document))
        unknown = sorted(set(document) - top_keys)
        raise ValueError(f"Invalid screening config keys; missing={missing}, unknown={unknown}")
    if document["version"] != 1:
        raise ValueError("Screening config version must be 1")
    if not isinstance(document["name"], str) or not document["name"].strip():
        raise ValueError("Screening config name must be a non-empty string")

    expected = {
        "ordinary": {"min_fold_snr"},
        "msp": {"period_min_ms_inclusive", "period_max_ms_exclusive", "min_fold_snr"},
        "slow_broad": {"period_min_ms_exclusive", "duty_cycle_min_exclusive", "min_fold_snr"},
        "physical": {"min_fold_dm", "max_beta_exclusive", "max_gamma_exclusive", "max_eta_exclusive"},
    }
    for section, keys in expected.items():
        values = document[section]
        if not isinstance(values, dict) or set(values) != keys:
            actual = set(values) if isinstance(values, dict) else set()
            raise ValueError(
                f"Invalid {section} keys; missing={sorted(keys - actual)}, unknown={sorted(actual - keys)}")
        for key, value in values.items():
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise ValueError(f"{section}.{key} must be numeric")
            if not math.isfinite(value) or value < 0:
                raise ValueError(f"{section}.{key} must be finite and nonnegative")

    ordinary_snr = document["ordinary"]["min_fold_snr"]
    fold_dm = document["physical"]["min_fold_dm"]
    if min_fold_snr is not None:
        ordinary_snr = min_fold_snr
    if min_fold_dm is not None:
        fold_dm = min_fold_dm
    screening_thresholds(ordinary_snr, fold_dm)

    msp = document["msp"]
    slow = document["slow_broad"]
    physical = document["physical"]
    if msp["period_min_ms_inclusive"] >= msp["period_max_ms_exclusive"]:
        raise ValueError("MSP period minimum must be below its maximum")
    if slow["duty_cycle_min_exclusive"] > 1:
        raise ValueError("Slow/broad duty-cycle threshold cannot exceed 1")
    for key in ("max_beta_exclusive", "max_gamma_exclusive", "max_eta_exclusive"):
        if physical[key] <= 0:
            raise ValueError(f"physical.{key} must be positive")

    return {
        "name": document["name"].strip(),
        "version": 1,
        "config_path": str(path),
        "config_sha256": hashlib.sha256(text.encode()).hexdigest(),
        "ordinary_min_fold_snr": ordinary_snr,
        "msp_period_ms": {
            "low_inclusive": msp["period_min_ms_inclusive"],
            "high_exclusive": msp["period_max_ms_exclusive"],
        },
        "msp_min_fold_snr": max(ordinary_snr, msp["min_fold_snr"]),
        "slow_broad_period_ms": {"above": slow["period_min_ms_exclusive"]},
        "slow_broad_duty_cycle": {"above": slow["duty_cycle_min_exclusive"]},
        "slow_broad_min_fold_snr": max(ordinary_snr, slow["min_fold_snr"]),
        "min_fold_dm": fold_dm,
        "max_beta_exclusive": physical["max_beta_exclusive"],
        "max_gamma_exclusive": physical["max_gamma_exclusive"],
        "max_eta_exclusive": physical["max_eta_exclusive"],
    }


def screening_thresholds(min_fold_snr, min_fold_dm):
    if not all(math.isfinite(value) and value >= 0 for value in (min_fold_snr, min_fold_dm)):
        raise ValueError("S/N and DM thresholds must be finite and nonnegative")
    return min_fold_snr, min_fold_dm


def screening_policy_details(policy):
    """Describe the exact binary screening policy stored with each run."""
    return dict(policy)


def candidate_snr_policy(period_ms, duty_cycle, min_fold_snr=None, policy=None):
    """Return the mutually exclusive CRAFTS candidate class and S/N floor."""
    if policy is None:
        policy = load_screening_policy(min_fold_snr=min_fold_snr)
    msp_period = policy["msp_period_ms"]
    slow_period = policy["slow_broad_period_ms"]["above"]
    broad_duty = policy["slow_broad_duty_cycle"]["above"]
    # Short MSP candidates and slow, broad profiles occupy the two empirical
    # false-positive regions for which CRAFTS uses a higher folded-S/N floor.
    if msp_period["low_inclusive"] <= period_ms < msp_period["high_exclusive"]:
        # Keep the historical label stable for downstream CSV consumers even
        # when an observation changes the configured MSP period interval.
        return "msp_1_10ms", policy["msp_min_fold_snr"]
    if period_ms > slow_period:
        if duty_cycle is None or not math.isfinite(duty_cycle) or not 0 <= duty_cycle <= 1:
            raise ValueError(f"Missing or invalid duty cycle for candidate with P > {slow_period:g} ms")
        if duty_cycle > broad_duty:
            return "slow_broad", policy["slow_broad_min_fold_snr"]
    return "ordinary", policy["ordinary_min_fold_snr"]


def measure_dm0(row, directory):
    """Measure both S/Ns at matched spin parameters on the same CLFD archive."""
    import psrchive

    archive_path = Path(row["archive"]).resolve()
    archive = psrchive.Archive_load(str(archive_path))
    centre_period = archive.get_Integration(archive.get_nsubint() // 2).get_folding_period()
    centre_dm = archive.get_dispersion_measure()
    period_ms = row["pdmp_period_topo_ms"]
    period_offset_us = 1000 * (period_ms - 1000 * centre_period)
    pdot = row.get("pdmp_pdot") or 0.0
    acceleration = 3e8 * pdot / centre_period
    # Leave PDMP's acceleration range disabled. Its period loop evaluates
    # an extra endpoint for plotting, so read the first trial at the requested
    # period from verbose output instead of taking the maximum from pdmp.per.
    command = ["pdmp", "-v", "-po", f"{period_offset_us:.15g}", "-pr", ".0005", "-ps", ".001",
               "-ao", f"{acceleration:.15g}",
               "-dr", ".00005", "-ds", ".0001", "-g", "/null"]
    scores = []
    for label, dm in (("optimized", row["pdmp_dm"]), ("zero", 0.0)):
        work = directory / label
        work.mkdir(parents=True, exist_ok=True)
        trial = [*command, "-do", f"{dm - centre_dm:.15g}", str(archive_path)]
        (work / "pdmp.per").unlink(missing_ok=True)
        log = work / "pdmp.log"
        tail = deque(maxlen=30)
        with log.open("w") as stream, subprocess.Popen(
                trial, cwd=work, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True) as process:
            stream.write("# " + json.dumps(trial) + "\n")
            for line in process.stdout:
                tail.append(line)
                if line.lstrip().startswith(("DM:", "refP topo", "refDM ", "Best Pdot")):
                    stream.write(line)
            if process.wait():
                stream.writelines(tail)
                raise RuntimeError(f"DM measurement failed. See {log}")
        output = log.read_text()
        if not re.search(r"DM:\s+1\s+P1:\s+0\s+P0:\s+1\b", output):
            raise ValueError(f"Unexpected PDMP grid for matched DM measurement. See {log}")
        period_trial = re.search(r"refP topo = [^,]+, Set P =\s*(\S+)", output)
        measurement = re.search(r"refDM = [^,]+, Set DM =\s*(\S+)\s+dDM = [^,]+, S/N =\s*(\S+)", output)
        pdot_trial = re.search(r"Best Pdot\s*=\s*(\S+)", output)
        if not (period_trial and measurement and pdot_trial):
            raise ValueError(f"Missing PDMP trial coordinates or S/N. See {log}")
        measured_period = float(period_trial[1]) / 1000
        actual_dm, snr = float(measurement[1]), float(measurement[2])
        measured_pdot = float(pdot_trial[1])
        if (abs(actual_dm - dm) > 1e-6 or abs(measured_period - period_ms) > 1e-8
                or not math.isclose(measured_pdot, pdot, rel_tol=1e-5, abs_tol=5e-13)):
            raise ValueError(f"DM measurement missed requested coordinates. See {log}")
        if not math.isfinite(snr) or snr < 0:
            raise ValueError(f"Invalid measured S/N. See {log}")
        scores.append(snr)
    optimized, zero = scores
    if optimized <= 0:
        raise ValueError("Non-positive matched S/N at optimized DM")
    return optimized, zero


def evaluate_candidate(row, policy, delay_s_per_dm, dm0_dir):
    row.update(selected=False, selected_rank=0, disposition="failed", failure_reasons=[],
               screening_policy=policy["name"],
               candidate_class=None, snr_threshold=None, beta=None, gamma=None, eta=None,
               eta_snr_zero=None, eta_snr_opt=None)
    row.pop("review", None)
    row.pop("eta_error", None)
    if row["status"] != "success":
        reason = row.get("reason") or row["status"]
        row.update(reason=reason, failure_reasons=[reason])
        return

    snr, dm, seed_dm = (row.get(key) for key in ("pdmp_snr", "pdmp_dm", "search_dm"))
    period = row.get("pdmp_period_topo_ms") or row.get("pdmp_period_bary_ms")
    if not all(value is not None and math.isfinite(value) for value in (snr, dm, period)) or period <= 0:
        reason = "Missing or invalid PDMP S/N, DM or period"
        row.update(reason=reason, failure_reasons=[reason])
        return
    duty = row.get("duty_cycle")
    try:
        candidate_class, snr_threshold = candidate_snr_policy(period, duty, policy=policy)
    except ValueError as exc:
        reason = str(exc)
        row.update(reason=reason, failure_reasons=[reason])
        return
    row.update(candidate_class=candidate_class, snr_threshold=snr_threshold)

    dm_error = row.get("pdmp_dm_error")
    beta = (abs(dm - seed_dm) / seed_dm
            if seed_dm is not None and math.isfinite(seed_dm) and seed_dm > 0 else None)
    gamma = (dm_error / dm
             if dm > 0 and dm_error is not None and math.isfinite(dm_error) and dm_error > 0 else None)
    row.update(beta=beta, gamma=gamma, dm_shift_fraction=beta, dm_error_fraction=gamma)
    if delay_s_per_dm is not None:
        row["band_delay_ms"] = 1000 * dm * delay_s_per_dm

    failures = []
    if snr <= 0 or snr < snr_threshold:
        failures.append(f"PDMP S/N {snr:g} below {candidate_class} threshold {snr_threshold:g}")
    if dm < policy["min_fold_dm"]:
        failures.append(f"PDMP DM {dm:g} below threshold {policy['min_fold_dm']:g}")

    unconstrained = row.get("dm_unconstrained") or row.get("dm_boundary")
    if unconstrained:
        failures.append("DM fit at grid boundary or poorly constrained")
    if beta is None:
        failures.append("DM shift fraction beta is unavailable")
    elif beta >= policy["max_beta_exclusive"]:
        failures.append(
            f"DM shift fraction beta {beta:g} is not below {policy['max_beta_exclusive']:g}")
    if gamma is None:
        failures.append("DM uncertainty fraction gamma is unavailable")
    elif gamma >= policy["max_gamma_exclusive"]:
        failures.append(
            f"DM uncertainty fraction gamma {gamma:g} is not below {policy['max_gamma_exclusive']:g}")
    if not row.get("archive") or (row.get("pdmp_period_topo_ms") or 0) <= 0:
        failures.append("CLFD archive or topocentric period unavailable")
    if failures:
        row.update(reason="; ".join(failures), failure_reasons=failures)
        return

    try:
        optimized, zero = measure_dm0(row, dm0_dir)
    except (ImportError, OSError, RuntimeError, ValueError, IndexError, TypeError) as exc:
        reason = "Matched DM=0 S/N unavailable"
        row.update(reason=reason, failure_reasons=[reason], eta_error=str(exc))
        return
    eta = zero / optimized
    row.update(eta=eta, eta_snr_opt=optimized, eta_snr_zero=zero)
    if not math.isfinite(eta) or eta >= policy["max_eta_exclusive"]:
        reason = f"DM S/N ratio eta {eta:g} is not below {policy['max_eta_exclusive']:g}"
        row.update(reason=reason, failure_reasons=[reason])
        return
    row.update(selected=True, disposition="passed", reason="Passed CRAFTS post-fold screening")


def sift_sengar(rows, output, min_fold_snr=None, min_fold_dm=None, workers=1, delay_s_per_dm=None,
                screening_policy=None):
    """Annotate all rows and return the retained rows in folded-S/N order."""
    policy = screening_policy or load_screening_policy(
        min_fold_snr=min_fold_snr, min_fold_dm=min_fold_dm)

    def evaluate(item):
        index, row = item
        evaluate_candidate(row, policy, delay_s_per_dm,
                           output / "dm0" / f"cand_{index:06d}")

    if workers > 1 and len(rows) > 1:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            list(pool.map(evaluate, enumerate(rows, 1)))
    else:
        for item in enumerate(rows, 1):
            evaluate(item)
    selected = sorted((row for row in rows if row["selected"]), key=lambda row: -row["pdmp_snr"])
    for rank, row in enumerate(selected, 1):
        row["selected_rank"] = rank
    return selected


def write_candidate_tables(output, rows, selected):
    fields = list(dict.fromkeys(key for row in rows for key in row)) or ["rank", "status", "selected"]
    for name, records in (("pdmp_summary.csv", rows), ("physical_selected.csv", selected)):
        with (output / name).open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            writer.writerows(records)


def read_summary(path):
    """Read PISCES summaries and the equivalent warp_gffa PDMP columns."""
    if path.suffix == ".csv":
        with path.open(newline="") as stream:
            rows = list(csv.DictReader(stream))
    else:
        rows = json.loads(path.read_text())
        if isinstance(rows, dict):
            rows = rows["candidates"]
    aliases = {"pdmp_p_tc_ms": "pdmp_period_topo_ms", "pdmp_p_bc_ms": "pdmp_period_bary_ms",
               "pdmp_dm_err": "pdmp_dm_error", "pdmp_dm_boundary": "dm_boundary",
               "pdmp_dm_unconstrained": "dm_unconstrained", "combined_ar": "archive", "png_plot": "plot"}
    for row in rows:
        for source, destination in aliases.items():
            if source in row and destination not in row:
                row[destination] = row[source]
        for key in ("pdmp_snr", "pdmp_dm", "search_dm", "pdmp_period_topo_ms", "pdmp_period_bary_ms",
                    "pdmp_dm_error", "duty_cycle", "band_delay_ms", "pdmp_pdot", "eta_snr_zero", "eta_snr_opt"):
            if key in row:
                value = row[key]
                value = float(value) if value not in (None, "") else None
                row[key] = value if value is not None and math.isfinite(value) else None
        for key in ("dm_unconstrained", "dm_boundary"):
            if key in row:
                row[key] = str(row[key]).lower() in ("1", "true", "yes")
        for key in ("archive", "plot"):
            if row.get(key):
                row[key] = str((path.parent / row[key]).resolve())
        if row.get("duty_cycle") is None and row.get("pdmp_width_bins") and int(row.get("nbins") or 0) > 0:
            row["duty_cycle"] = int(row["pdmp_width_bins"]) / int(row["nbins"])
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("summary", type=Path, help="PISCES or warp_gffa PDMP summary (.json or .csv)")
    parser.add_argument("--outdir", "--out-dir", type=Path)
    parser.add_argument(
        "--min-fold-snr", type=float,
        help="Ordinary PDMP S/N override; the packaged YAML uses 7.8 and specialized floors of 9.5/9.2")
    parser.add_argument("--min-fold-dm", type=float)
    parser.add_argument("--screening-config", type=Path, default=DEFAULT_SCREENING_CONFIG,
                        help="YAML post-fold thresholds; otherwise use the packaged CRAFTS Paper-pass policy")
    parser.add_argument("--pool-size", type=int, default=4, help="Concurrent matched DM measurements")
    args = parser.parse_args()
    source = args.summary.resolve()
    output = (args.outdir or source.parent / "sengar_postfold").resolve()
    if args.pool_size < 1 or output == source.parent:
        parser.error("Require --pool-size >= 1 and a separate output directory")
    try:
        policy = load_screening_policy(args.screening_config, args.min_fold_snr, args.min_fold_dm)
        rows = read_summary(source)
        output.mkdir(parents=True, exist_ok=True)
        selected = sift_sengar(rows, output, workers=args.pool_size, screening_policy=policy)
        write_candidate_tables(output, rows, selected)
        (output / "sengar_summary.json").write_text(json.dumps(rows, indent=2, allow_nan=False) + "\n")
        (output / "screening_policy.json").write_text(
            json.dumps(screening_policy_details(policy), indent=2, allow_nan=False) + "\n")
    except (OSError, ValueError, KeyError, TypeError) as exc:
        parser.exit(2, f"{exc}\n")
    print(f"Post-fold screening passed {len(selected)}/{len(rows)}. "
          f"See {output / 'physical_selected.csv'}")


if __name__ == "__main__":
    main()
