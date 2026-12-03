#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import math

import numpy as np
import pandas as pd


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def bootstrap_interval(values: np.ndarray, *, seed: int, replicates: int = 20000) -> tuple[float, float]:
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    if len(values) == 0:
        return float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    draws = values[rng.integers(0, len(values), size=(replicates, len(values)))].mean(axis=1)
    return tuple(float(x) for x in np.quantile(draws, [0.025, 0.975]))


def exact_sign_p(values: np.ndarray) -> float:
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    n = len(values)
    if n == 0:
        return float("nan")
    positive = int(np.sum(values > 0.0))
    negative = int(np.sum(values < 0.0))
    nonzero = positive + negative
    if nonzero == 0:
        return 1.0
    tail = max(positive, negative)
    probability = sum(math.comb(nonzero, k) for k in range(tail, nonzero + 1)) / (2 ** nonzero)
    return float(min(1.0, 2.0 * probability))


def exact_positive_sign_p(values: np.ndarray) -> float:
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    positive = int(np.sum(values > 0.0))
    negative = int(np.sum(values < 0.0))
    nonzero = positive + negative
    if nonzero == 0:
        return 1.0
    probability = sum(
        math.comb(nonzero, k) for k in range(positive, nonzero + 1)
    ) / (2 ** nonzero)
    return float(probability)


def verify_analysis_freeze(metadata: dict, config: dict, script_path: Path) -> dict:
    if not bool(config.get("protocol", {}).get("requires_frozen_manifest", False)) or bool(
        config.get("protocol", {}).get("portable", False)
    ):
        return {"required": False, "passed": True}
    manifest_name = metadata.get("frozen_manifest_path")
    manifest_hash = metadata.get("frozen_manifest_sha256")
    if manifest_name is None or manifest_hash is None:
        return {"required": True, "passed": False, "reason": "missing manifest metadata"}
    manifest_path = Path(manifest_name)
    if not manifest_path.exists() or sha256_file(manifest_path) != manifest_hash:
        return {"required": True, "passed": False, "reason": "manifest missing or changed"}
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    authenticated = {
        str(Path(name).resolve()): digest
        for name, digest in manifest.get("files", {}).items()
    }
    expected = authenticated.get(str(script_path.resolve()))
    if expected is None or sha256_file(script_path) != expected:
        return {"required": True, "passed": False, "reason": "analysis code not authenticated"}
    return {"required": True, "passed": True, "manifest_sha256": manifest_hash}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--result", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    metadata = json.loads((args.result / "metadata.json").read_text(encoding="utf-8"))
    config = metadata["config"]
    freeze = verify_analysis_freeze(metadata, config, Path(__file__))
    summary = pd.read_csv(args.result / "summary.csv")
    event_paths = sorted((args.result / "events").glob("*.csv"))
    events = pd.concat([pd.read_csv(path) for path in event_paths], ignore_index=True) if event_paths else pd.DataFrame()
    expected_jobs = int(config["protocol"]["expected_jobs"])
    horizons = {str(x) for x in config["natural_crossing_propagation"]["horizons"]}
    if bool(config["natural_crossing_propagation"].get("include_endpoint", True)):
        horizons.add("endpoint")
    event_key = ["seed", "operator", "scenario", "event_id"]
    integrity = {
        "expected_jobs": expected_jobs,
        "observed_jobs": int(len(summary)),
        "job_count": bool(len(summary) == expected_jobs),
        "unique_jobs": bool(not summary.duplicated(["seed", "operator", "scenario"]).any()),
        "event_files": int(len(event_paths)),
        "event_file_count": bool(len(event_paths) == expected_jobs),
        "events_present": bool(not events.empty),
        "analysis_freeze": freeze,
        "summary_schedule_match": bool((summary["schedule_match"].astype(int) == 1).all()),
        "finite_events": bool(
            not events.empty and np.isfinite(events[[
                "selected_audit_loss", "alternative_audit_loss",
                "selected_validation_loss", "alternative_validation_loss",
                "selected_minus_alternative_loss_gain",
                "selected_minus_alternative_validation_gain",
            ]].to_numpy(dtype=float)).all()
        ) if not events.empty else False,
    }
    duplicate_rows = int(events.duplicated(event_key + ["horizon"]).sum()) if not events.empty else 0
    horizon_complete = False
    if not events.empty:
        horizon_sets = events.groupby(event_key)["horizon"].agg(lambda x: {str(v) for v in x})
        horizon_complete = bool(all(values == horizons for values in horizon_sets))
    integrity["duplicate_event_horizon_rows"] = duplicate_rows
    integrity["horizon_complete"] = horizon_complete
    integrity["event_schedule_match"] = bool(not events.empty and (events["event_schedule_match"].astype(int) == 1).all())
    endpoint_rows = events[events["horizon"].astype(str) == "endpoint"] if not events.empty else pd.DataFrame()
    integrity["endpoint_test_finite"] = bool(
        not endpoint_rows.empty
        and np.isfinite(endpoint_rows[[
            "selected_test_loss", "alternative_test_loss",
            "selected_test_accuracy", "alternative_test_accuracy",
            "selected_minus_alternative_test_gain",
            "selected_minus_alternative_test_accuracy_gain",
        ]].to_numpy(dtype=float)).all()
    )
    integrity["passed"] = bool(
        integrity["job_count"] and integrity["unique_jobs"] and integrity["event_file_count"]
        and integrity["events_present"] and integrity["summary_schedule_match"]
        and bool(freeze["passed"])
        and integrity["finite_events"] and duplicate_rows == 0
        and horizon_complete and integrity["event_schedule_match"]
        and integrity["endpoint_test_finite"]
    )
    (args.out / "integrity.json").write_text(json.dumps(integrity, indent=2), encoding="utf-8")
    if not integrity["passed"]:
        raise ValueError("Natural crossing propagation integrity checks failed")

    units = (
        events.groupby(["seed", "operator", "event_type", "horizon"], as_index=False)
        .agg(
            events=("event_id", "nunique"),
            loss_gain=("selected_minus_alternative_loss_gain", "mean"),
            validation_gain=("selected_minus_alternative_validation_gain", "mean"),
            accuracy_gain=("selected_minus_alternative_validation_accuracy_gain", "mean"),
            test_gain=("selected_minus_alternative_test_gain", "mean"),
            test_accuracy_gain=("selected_minus_alternative_test_accuracy_gain", "mean"),
            immediate_gain=("immediate_selected_loss_gain", "mean"),
        )
    )
    units.to_csv(args.out / "seed_event_horizon_units.csv", index=False)

    support = (
        summary.groupby("operator", as_index=False)
        .agg(
            jobs=("seed", "size"),
            seeds=("seed", "nunique"),
            jobs_with_events=("events_selected", lambda x: int(np.sum(np.asarray(x, dtype=int) > 0))),
            harmful_seed_units=("harmful_events", lambda x: int(np.sum(np.asarray(x, dtype=int) > 0))),
            corrective_seed_units=("corrective_events", lambda x: int(np.sum(np.asarray(x, dtype=int) > 0))),
        )
    )
    support["event_support_rate"] = support["jobs_with_events"] / support["jobs"]
    support.to_csv(args.out / "event_support_summary.csv", index=False)

    rows = []
    for (operator, event_type, horizon), frame in units.groupby(["operator", "event_type", "horizon"], sort=True):
        values = frame["loss_gain"].to_numpy(float)
        validation = frame["validation_gain"].to_numpy(float)
        test = frame["test_gain"].to_numpy(float)
        low, high = bootstrap_interval(values, seed=2026090303 + len(rows))
        vlow, vhigh = bootstrap_interval(validation, seed=2026091303 + len(rows))
        rows.append({
            "operator": str(operator), "event_type": str(event_type), "horizon": str(horizon),
            "seed_units": int(len(frame)), "events": int(frame["events"].sum()),
            "mean_loss_gain": float(values.mean()), "median_loss_gain": float(np.median(values)),
            "loss_gain_ci_low": low, "loss_gain_ci_high": high,
            "positive_seed_units": int(np.sum(values > 0.0)), "loss_gain_sign_p": exact_sign_p(values),
            "loss_gain_positive_sign_p": exact_positive_sign_p(values),
            "mean_validation_gain": float(validation.mean()),
            "validation_gain_ci_low": vlow, "validation_gain_ci_high": vhigh,
            "positive_validation_seed_units": int(np.sum(validation > 0.0)),
            "mean_test_gain": float(np.nanmean(test)) if np.isfinite(test).any() else float("nan"),
            "mean_test_accuracy_gain": float(np.nanmean(frame["test_accuracy_gain"].to_numpy(float))) if np.isfinite(frame["test_accuracy_gain"].to_numpy(float)).any() else float("nan"),
        })
    summary_table = pd.DataFrame(rows)
    horizon_order = {str(value): index for index, value in enumerate(
        config["natural_crossing_propagation"]["horizons"]
    )}
    horizon_order["endpoint"] = len(horizon_order)
    summary_table["horizon_order"] = summary_table["horizon"].map(horizon_order)
    summary_table = summary_table.sort_values(
        ["operator", "event_type", "horizon_order"]
    ).drop(columns="horizon_order")
    summary_table.to_csv(args.out / "horizon_propagation_summary.csv", index=False)

    pooled = (
        units.groupby(["seed", "horizon"], as_index=False)
        .agg(
            contributing_operator_event_units=("events", "size"),
            loss_gain=("loss_gain", "mean"),
            validation_gain=("validation_gain", "mean"),
            accuracy_gain=("accuracy_gain", "mean"),
            test_gain=("test_gain", "mean"),
            test_accuracy_gain=("test_accuracy_gain", "mean"),
        )
    )
    pooled.to_csv(args.out / "seed_pooled_horizon_units.csv", index=False)
    pooled_rows = []
    bootstrap_seed = int(config.get("protocol", {}).get("bootstrap_seed", 2026090303))
    for index, (horizon, frame) in enumerate(pooled.groupby("horizon", sort=False)):
        values = frame["loss_gain"].to_numpy(float)
        low, high = bootstrap_interval(values, seed=bootstrap_seed + index)
        pooled_rows.append({
            "horizon": str(horizon),
            "seed_units": int(len(frame)),
            "operator_event_units": int(frame["contributing_operator_event_units"].sum()),
            "mean_loss_gain": float(values.mean()),
            "median_loss_gain": float(np.median(values)),
            "loss_gain_ci_low": low,
            "loss_gain_ci_high": high,
            "positive_seed_units": int(np.sum(values > 0.0)),
            "negative_seed_units": int(np.sum(values < 0.0)),
            "positive_sign_p": exact_positive_sign_p(values),
            "mean_validation_gain": float(frame["validation_gain"].mean()),
        })
    pooled_summary = pd.DataFrame(pooled_rows)
    pooled_summary["horizon_order"] = pooled_summary["horizon"].map(horizon_order)
    pooled_summary = pooled_summary.sort_values("horizon_order").drop(columns="horizon_order")
    pooled_summary.to_csv(args.out / "pooled_propagation_summary.csv", index=False)

    primary_cfg = config.get("protocol", {}).get("primary_estimand", {})
    primary_horizon = str(primary_cfg.get("horizon", 0))
    primary = pooled_summary[pooled_summary["horizon"] == primary_horizon]
    minimum_units = int(primary_cfg.get("minimum_seed_units", 12))
    alpha = float(primary_cfg.get("one_sided_alpha", 0.05))
    if len(primary) == 1:
        primary_row = primary.iloc[0]
        support_pass = int(primary_row["seed_units"]) >= minimum_units
        effect_pass = float(primary_row["mean_loss_gain"]) > 0.0
        test_pass = float(primary_row["positive_sign_p"]) <= alpha
    else:
        support_pass = effect_pass = test_pass = False
    formal_stage = str(config.get("protocol", {}).get("stage")) == "formal_holdout"
    confirmed = bool(support_pass and effect_pass and test_pass) if formal_stage else None
    verdict = {
        "stage": str(config.get("protocol", {}).get("stage", "unknown")),
        "estimand": "seed-averaged independent audit-loss gain of the task-response-selected candidate at h=0",
        "horizon": primary_horizon,
        "minimum_seed_units": minimum_units,
        "one_sided_alpha": alpha,
        "support_pass": bool(support_pass),
        "positive_mean_pass": bool(effect_pass),
        "one_sided_sign_test_pass": bool(test_pass),
        "primary_confirmed": confirmed,
        "endpoint_positivity_required": False,
    }
    (args.out / "formal_verdict.json").write_text(json.dumps(verdict, indent=2), encoding="utf-8")

    lines = [
        "# Natural crossing propagation report",
        "",
        f"- Integrity: **{'PASS' if integrity['passed'] else 'FAIL'}**",
        f"- Jobs: {len(summary)}/{expected_jobs}",
        f"- Matched events: {events[event_key].drop_duplicates().shape[0]}",
        "",
        "Events and operators are nested within seeds. The seed is the independent unit, and horizons are repeated measurements.",
        "Positive loss gain means that the task-response-selected candidate has lower loss than the alternative candidate.",
        "The prespecified primary endpoint is the independent audit-loss gain at h=0. Later horizons measure retention or loss of that gain; endpoint positivity is not a success requirement.",
        (
            f"Primary verdict: **{'CONFIRMED' if verdict['primary_confirmed'] else 'NOT CONFIRMED'}**."
            if formal_stage else
            "Primary verdict: **DEVELOPMENT ONLY; no confirmatory claim is made from this batch**."
        ),
        "",
        "| operator | type | horizon | units | mean audit gain | mean validation gain | mean test gain | positive validation units |",
        "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in summary_table.itertuples(index=False):
        test_gain = (
            f"{row.mean_test_gain:+.6f}"
            if np.isfinite(row.mean_test_gain)
            else "--"
        )
        lines.append(
            f"| {row.operator} | {row.event_type} | {row.horizon} | {row.seed_units} | "
            f"{row.mean_loss_gain:+.6f} | {row.mean_validation_gain:+.6f} | "
            f"{test_gain} | {row.positive_validation_seed_units} |"
        )
    (args.out / "NATURAL_CROSSING_PROPAGATION_REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines[:7]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
