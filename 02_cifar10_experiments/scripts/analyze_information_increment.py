#!/usr/bin/env python3
from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path
import sys

import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from controlcore.information_increment import build_jobs, job_name
from controlcore.information_io import read_csv, sha256, write_csv, write_json
from controlcore.information_selectors import select_with_bundle
from controlcore.natural_information import INFORMATION_SETS, InformationObservation, decoder_measurement, instantaneous_regret


def paired_statistics(values: list[float], draws: int = 100000) -> dict:
    x = np.asarray(values, dtype=float)
    if not len(x) or not np.isfinite(x).all():
        raise ValueError("Paired statistics require finite, nonempty seed effects")
    mean = float(x.mean())
    result = {"n": len(x), "mean": mean, "median": float(np.median(x)), "positive_seeds": int(np.sum(x > 0)), "ci95": None, "p_two_sided_sign_flip": None}
    if len(x) < 2:
        return result
    half = float(stats.t.ppf(0.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x)))
    result["ci95"] = [mean - half, mean + half]
    extreme = 0
    if len(x) <= 16:
        total = 2**len(x)
        for start in range(0, total, 4096):
            labels = np.arange(start, min(start + 4096, total), dtype=np.uint64)
            signs = 2 * ((labels[:, None] >> np.arange(len(x), dtype=np.uint64)) & 1).astype(float) - 1
            extreme += int(np.sum(np.abs(signs @ x / len(x)) >= abs(mean) - 1e-12))
        p = extreme / total
        method = "exact"
    else:
        if draws < 1:
            raise ValueError("Positive Monte Carlo draw count required")
        rng = np.random.default_rng(20260912)
        for start in range(0, draws, 4096):
            signs = 2 * rng.integers(0, 2, size=(min(4096, draws - start), len(x))) - 1
            extreme += int(np.sum(np.abs(signs @ x / len(x)) >= abs(mean) - 1e-12))
        p = (extreme + 1) / (draws + 1)
        method = "monte_carlo_plus_one"
    result.update(p_two_sided_sign_flip=float(p), randomization_method=method, randomization_draws=(2**len(x) if len(x) <= 16 else draws))
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description="Separate reconstruction, immediate regret, and fixed-endpoint evidence")
    parser.add_argument("--result", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--models")
    parser.add_argument("--allow-partial", action="store_true")
    parser.add_argument("--randomization-draws", type=int, default=100000)
    args = parser.parse_args()
    result, output = Path(args.result).resolve(), Path(args.out).resolve()
    metadata = json.loads((result / "metadata.json").read_text())
    config = metadata["config"]
    models_path = args.models or metadata["models_path"]
    bundle = None if models_path is None else json.loads(Path(models_path).read_text())
    if models_path and metadata["models_sha256"] is not None and sha256(Path(models_path)) != metadata["models_sha256"]:
        parser.error("Analysis models differ from the executed policy bundle")
    missing, summaries, decision_rows, pair_rows = [], [], [], []
    for job in build_jobs(config):
        directory = result / "jobs" / job_name(job)
        summary_path = directory / "summary.json"
        if not summary_path.exists():
            missing.append(job_name(job))
            continue
        summary = json.loads(summary_path.read_text())
        if summary["status"] != "complete":
            missing.append(job_name(job))
            continue
        if summary["signature"] != metadata["signature"] or summary["completed_rounds"] != job["rounds"]:
            parser.error("Job signature or completion count is inconsistent")
        rows = read_csv(directory / "candidate_decisions.csv")
        if [row["round"] for row in rows] != list(range(1, job["rounds"] + 1)):
            parser.error("Missing or repeated decision rounds")
        for row in rows:
            if any(row[key] != job[key] for key in ("seed", "operator", "scenario", "arm")):
                parser.error("Decision identity does not match its job")
        summaries.append(summary)
        decision_rows.extend(rows)
        pair_rows.extend(read_csv(directory / "natural_pairs.csv"))
    if missing and not args.allow_partial:
        parser.error(f"{len(missing)} incomplete jobs; use --allow-partial only for explicitly exploratory summaries")
    output.mkdir(parents=True, exist_ok=True)
    formal = config["protocol"]["stage"] == "formal_holdout" and not missing
    report = {"status": "formal_complete" if formal else "exploratory", "missing_jobs": missing, "completed_jobs": len(summaries), "endpoints": {}, "immediate": {}, "reconstruction": {}, "policy_summaries": {}}
    if bundle is not None:
        history = defaultdict(lambda: {name: 0.0 for name in INFORMATION_SETS})
        for row in sorted(decision_rows, key=lambda r: (r["operator"], r["seed"], r["scenario"], r["arm"], r["round"])):
            if row["arm"] != "natural" or row["audit_loss_zero"] is None:
                continue
            key = (row["operator"], row["seed"], row["scenario"])
            for name in INFORMATION_SETS:
                theta, _ = select_with_bundle(bundle["operators"][row["operator"]]["selectors"], name, InformationObservation.from_record(row), history[key][name])
                if row.get(f"shadow_theta_{name}") is not None and theta != row[f"shadow_theta_{name}"]:
                    parser.error("Offline policy replay disagrees with recorded shadow decisions")
                history[key][name] = theta
                row[f"shadow_regret_{name}"] = instantaneous_regret(row["audit_loss_zero"], row["audit_loss_static"], theta)
    write_csv(output / "seed_trajectory_summaries.csv", summaries)
    effects = []
    for operator in config["experiment"]["operators"]:
        for arm in sorted({s["arm"] for s in summaries if s["operator"] == operator}):
            selected = [s for s in summaries if s["operator"] == operator and s["arm"] == arm]
            report["policy_summaries"][f"{operator}_{arm}"] = {
                "n_trajectories": len(selected), "mean_validation_accuracy": float(np.mean([s["validation_accuracy"] for s in selected])),
                "mean_theta": float(np.mean([s["mean_theta"] for s in selected])), "mean_switches": float(np.mean([s["switches"] for s in selected])),
            }
        groups = defaultdict(dict)
        for row in summaries:
            if row["operator"] == operator:
                groups[(row["seed"], row["scenario"])][row["arm"]] = row
        for reference in ("gm", "g", "natural", "static"):
            by_seed = defaultdict(list)
            for (seed, scenario), group in groups.items():
                if not {"gmr", reference} <= set(group):
                    continue
                left, right = group["gmr"], group[reference]
                if left["partition_hash"] != right["partition_hash"] or left["initial_model_hash"] != right["initial_model_hash"]:
                    parser.error("Matched endpoint arms do not share initial conditions")
                if left["test_accuracy"] is None or right["test_accuracy"] is None:
                    continue
                value = 100 * (left["test_accuracy"] - right["test_accuracy"])
                by_seed[seed].append(value)
                effects.append({"operator": operator, "seed": seed, "scenario": scenario, "comparison": f"gmr_minus_{reference}", "accuracy_gain_pp": value, "gmr_accuracy": left["test_accuracy"], "reference_accuracy": right["test_accuracy"]})
            if by_seed:
                measured = paired_statistics([float(np.mean(v)) for v in by_seed.values()], args.randomization_draws)
                measured["primary"] = reference == "gm"
                if reference == "gm":
                    measured["positive_confirmation"] = bool(formal and measured["ci95"] is not None and measured["ci95"][0] > 0 and measured["p_two_sided_sign_flip"] <= 0.05)
                report["endpoints"][f"{operator}_gmr_minus_{reference}"] = measured
        by_seed = defaultdict(list)
        for row in decision_rows:
            if row["operator"] == operator and row["arm"] == "natural" and row["scenario"] != "zero_delay" and row.get("shadow_regret_gm") is not None:
                by_seed[row["seed"]].append(row["shadow_regret_gm"] - row["shadow_regret_gmr"])
        if by_seed:
            report["immediate"][operator] = paired_statistics([float(np.mean(v)) for v in by_seed.values()], args.randomization_draws)
        natural = [r for r in pair_rows if r["operator"] == operator and r["audit_m_u"] is not None]
        if bundle is not None and natural:
            sensitivity = {}
            strata = {"all": natural, "actual_stale": [r for r in natural if r.get("has_actual_stale_offset", int(r["common_norm"] + r["transverse_norm"] > 1e-12))]}
            for phase in range(3):
                strata[f"training_third_{phase + 1}"] = [r for r in natural if min(2, 3 * (r["round"] - 1) // config["experiment"]["rounds"]) == phase]
            for key, model in bundle["operators"][operator]["decoders"]["models"].items():
                sensitivity[key] = {}
                for stratum, members in strata.items():
                    if not members:
                        continue
                    by_seed = defaultdict(list)
                    for row in members:
                        measured = decoder_measurement(model, row)
                        tolerance = config["protocol"].get("integrity_atol", 2e-6) * (1 + abs(row["audit_m_u"]) + abs(row["audit_m_r"]))
                        if measured["error"] + tolerance < measured["bound"]:
                            parser.error("Reconstruction lower-bound integrity violation")
                        by_seed[row["seed"]].append(measured)
                    floor = float(config["protocol"].get("integrity_atol", 2e-6))
                    bounds = [r["bound"] for v in by_seed.values() for r in v]
                    sensitivity[key][stratum] = {"n_seeds": len(by_seed), "n_rounds": len(members), "mean_bound": float(np.mean([np.mean([r["bound"] for r in v]) for v in by_seed.values()])), "mean_error": float(np.mean([np.mean([r["error"] for r in v]) for v in by_seed.values()])), "positive_fraction": float(np.mean([np.mean([r["bound"] > floor for r in v]) for v in by_seed.values()])), "positive_threshold_loss_units": floor, "descriptive_pooled_bound_quantiles_25_50_75": np.quantile(bounds, [0.25, 0.5, 0.75]).tolist(), "seed_means": {str(seed): {"bound": float(np.mean([r["bound"] for r in v])), "error": float(np.mean([r["error"] for r in v]))} for seed, v in by_seed.items()}}
            report["reconstruction"][operator] = {"selected_cap": bundle["operators"][operator]["decoders"]["selected"], "sensitivity": sensitivity, "interpretation": "Numerical reconstruction bound; not a sign-regret theorem"}
    secondary = [(k, v) for k, v in report["endpoints"].items() if not v["primary"] and v["p_two_sided_sign_flip"] is not None]
    running = 0.0
    for rank, (_, value) in enumerate(sorted(secondary, key=lambda kv: kv[1]["p_two_sided_sign_flip"])):
        running = max(running, min(1.0, (len(secondary) - rank) * value["p_two_sided_sign_flip"]))
        value["p_holm_secondary_family"] = running
    write_csv(output / "paired_endpoint_effects.csv", effects)
    write_json(output / "analysis.json", report)
    text = ["# Information-increment analysis", "", f"Status: {report['status']}", f"Completed jobs: {len(summaries)}; missing: {len(missing)}", "", "## Fixed-endpoint paired effects", ""]
    for name, values in report["endpoints"].items():
        text.append(f"- {name}: {values['mean']:+.4f} pp, n={values['n']}, CI={values['ci95']}, p={values['p_two_sided_sign_flip']}")
    if not report["endpoints"]:
        text.append("No official-test endpoint comparison is available. Development results are not formal confirmation.")
    text += ["", "## Evidence boundaries", "", "Reconstruction, shared-checkpoint immediate selection, and propagated endpoints are separate outcomes. See analysis.json for seed-level statistics and decoder sensitivity.", ""]
    (output / "summary.md").write_text("\n".join(text), encoding="utf-8")
    print(json.dumps(report, indent=2, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
