#!/usr/bin/env python3
"""Analyze formal learned-state finite-step validation with seed-level inference."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import yaml


BOOTSTRAP_REPLICATES = 20_000
BOOTSTRAP_SEED = 2026092202


def bootstrap_mean(values: np.ndarray, *, seed: int) -> tuple[float, float, float]:
    values = np.asarray(values, dtype=float)
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, len(values), size=(BOOTSTRAP_REPLICATES, len(values)))
    statistics = values[draws].mean(axis=1)
    low, high = np.quantile(statistics, [0.025, 0.975])
    return float(values.mean()), float(low), float(high)


def bootstrap_ratio(
    numerator: np.ndarray,
    denominator: np.ndarray,
    *,
    seed: int,
) -> tuple[float, float, float]:
    numerator = np.asarray(numerator, dtype=float)
    denominator = np.asarray(denominator, dtype=float)
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, len(numerator), size=(BOOTSTRAP_REPLICATES, len(numerator)))
    num = numerator[draws].sum(axis=1)
    den = denominator[draws].sum(axis=1)
    statistics = np.divide(num, den, out=np.full_like(num, np.nan), where=den > 0)
    finite = statistics[np.isfinite(statistics)]
    low, high = np.quantile(finite, [0.025, 0.975]) if len(finite) else (np.nan, np.nan)
    point = float(numerator.sum() / denominator.sum()) if denominator.sum() > 0 else float("nan")
    return point, float(low), float(high)


def bootstrap_seed_metric(
    group: pd.DataFrame,
    metric: str,
    *,
    seed: int,
) -> tuple[float, float, float]:
    return bootstrap_mean(group[metric].to_numpy(float), seed=seed)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--result", required=True, type=Path)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    result = args.result.resolve()
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    expected_jobs = int(config["protocol"]["expected_jobs"])
    rounds = int(config["experiment"]["rounds"])
    audit_interval = int(config["finite_step"]["audit_interval"])
    late_window = [int(value) for value in config["state_definition"]["late_window"]]
    tau_num = float(config["finite_step"]["tau_num"])
    ell_values = [float(value) for value in config["finite_step"]["ell_values"]]
    state_thresholds = {
        "35": float(config["state_definition"]["primary_accuracy_threshold"]),
        "40": float(config["state_definition"]["sensitivity_accuracy_thresholds"][0]),
        "50": float(config["state_definition"]["sensitivity_accuracy_thresholds"][1]),
    }
    scales_payload = json.loads(Path(config["finite_step"]["scale_file"]).read_text(encoding="utf-8"))
    scales = scales_payload["scales"]
    summary = pd.read_csv(result / "summary.csv")
    trace_paths = sorted((result / "traces").glob("*.csv"))
    if len(summary) != expected_jobs or len(trace_paths) != expected_jobs:
        raise ValueError(
            f"Completeness failed: summary={len(summary)}, traces={len(trace_paths)}, expected={expected_jobs}"
        )

    all_frames: list[pd.DataFrame] = []
    integrity_rows: list[dict[str, object]] = []
    expected_audit_rounds = list(range(audit_interval, rounds + 1, audit_interval))
    for path in trace_paths:
        frame = pd.read_csv(path)
        required = {
            "seed", "operator", "scenario", "round", "checkpoint", "audit_evaluated",
            "decomposition_error", "delayed_clients", "l0", "lu", "lr", "mu", "mr",
            "delta_m", "rho", "sx_raw", "sm_raw", "validation_loss", "validation_accuracy",
            "validation_examples", "state_qualified_35", "state_qualified_40", "state_qualified_50",
            "s_x", "s_M", "b_ell_0.25", "b_ell_0.5", "b_ell_1", "b_ell_2", "b_ell_4", "b_ell_8",
        }
        missing = required.difference(frame.columns)
        if missing:
            raise ValueError(f"{path.name} missing columns: {sorted(missing)}")
        audit = frame[frame["audit_evaluated"].astype(int) == 1].copy()
        operator = str(frame["operator"].iloc[0])
        scenario = str(frame["scenario"].iloc[0])
        expected_sx = float(scales[operator]["s_x"])
        expected_sm = float(scales[operator]["s_M"])
        scale_error = max(
            float((audit["s_x"] - expected_sx).abs().max()),
            float((audit["s_M"] - expected_sm).abs().max()),
        )
        checks = {
            "round_count": len(frame) == rounds,
            "audit_count": len(audit) == rounds // audit_interval,
            "audit_rounds_predefined": audit["round"].astype(int).tolist() == expected_audit_rounds,
            "late_window_predefined": audit[audit["round"].astype(int).isin(late_window)]["round"].astype(int).tolist() == late_window,
            "finite_metrics": bool(np.isfinite(audit[["l0", "lu", "lr", "delta_m", "rho", "sx_raw", "sm_raw", "s_x", "s_M"]].to_numpy(float)).all()),
            "finite_validation": bool(np.isfinite(audit[["validation_loss", "validation_accuracy"]].to_numpy(float)).all()),
            "validation_examples_exact": bool((audit["validation_examples"].astype(int) == 5000).all()),
            "decomposition_error": bool((frame["decomposition_error"].abs() <= 1e-5).all()),
            "sync_zero_rho": bool((audit["rho"].abs() <= 1e-8).all()) if scenario == "sync" else True,
            "sync_zero_delta": bool((audit["delta_m"].abs() <= 1e-6).all()) if scenario == "sync" else True,
            "fixed_scale_match": scale_error <= 1e-12,
        }
        computed_b_errors: dict[str, float] = {}
        for ell in ell_values:
            key = f"{ell:g}"
            bound = 0.5 * np.maximum(
                np.abs(audit["delta_m"].to_numpy(float))
                - ell * (expected_sm / max(expected_sx, 1e-12)) * audit["rho"].to_numpy(float),
                0.0,
            )
            stored = audit[f"b_ell_{key}"].to_numpy(float)
            computed_b_errors[key] = float(np.max(np.abs(bound - stored)))
            checks[f"b_ell_{key}_recomputed"] = computed_b_errors[key] <= 1e-10
        if not all(checks.values()):
            raise ValueError(f"Integrity failed for {path.name}: {checks}")

        audit["seed"] = int(frame["seed"].iloc[0])
        audit["operator"] = operator
        audit["scenario"] = scenario
        audit["late_window"] = audit["round"].astype(int).isin(late_window).astype(int)
        audit["state_qualified"] = audit["state_qualified_35"].astype(int)
        audit["b1_positive"] = (audit["b_ell_1"] > tau_num).astype(int)
        audit["joint_state_b1_positive"] = ((audit["state_qualified"] == 1) & (audit["b1_positive"] == 1)).astype(int)
        audit["r_better"] = (audit["delta_m"] > tau_num).astype(int)
        audit["u_better"] = (audit["delta_m"] < -tau_num).astype(int)
        audit["near_zero_delta"] = ((audit["delta_m"].abs() <= tau_num)).astype(int)
        audit["abs_delta"] = audit["delta_m"].abs()
        audit["b1_over_sM_fixed"] = audit["b_ell_1"] / max(expected_sm, 1e-12)
        audit["abs_delta_over_sM_fixed"] = audit["abs_delta"] / max(expected_sm, 1e-12)
        for ell in ell_values:
            key = f"{ell:g}"
            audit[f"b_{key}_over_sM_fixed"] = audit[f"b_ell_{key}"] / max(expected_sm, 1e-12)
        all_frames.append(audit)
        integrity_rows.append({
            "file": path.name,
            "seed": int(frame["seed"].iloc[0]),
            "operator": operator,
            "scenario": scenario,
            **checks,
            "max_scale_error": scale_error,
            "max_b_recompute_error": max(computed_b_errors.values()),
        })

    checkpoints = pd.concat(all_frames, ignore_index=True)
    seed_rows: list[dict[str, object]] = []
    for (operator, scenario, seed), group in checkpoints.groupby(["operator", "scenario", "seed"], sort=True):
        late = group[group["late_window"] == 1].copy()
        qualified = late[late["state_qualified"] == 1]
        seed_rows.append({
            "operator": operator,
            "scenario": scenario,
            "seed": int(seed),
            "scheduled_late_points": int(len(late)),
            "qualified_late_points": int(len(qualified)),
            "qualified_40_late_points": int(late["state_qualified_40"].sum()),
            "qualified_50_late_points": int(late["state_qualified_50"].sum()),
            "state_coverage": float(len(qualified) / max(1, len(late))),
            "covered_at_least_4_of_8": int(len(qualified) >= 4),
            "b1_positive_all_late": int(late["b1_positive"].sum()),
            "b1_positive_qualified": int(qualified["b1_positive"].sum()),
            "joint_rate_all_late": float(qualified["b1_positive"].sum() / max(1, len(late))),
            "conditional_b1_rate": float(qualified["b1_positive"].sum() / len(qualified)) if len(qualified) else np.nan,
            "mean_b1_all_late": float(late["b_ell_1"].mean()),
            "mean_b1_qualified": float(qualified["b_ell_1"].mean()) if len(qualified) else np.nan,
            "mean_abs_delta_all_late": float(late["abs_delta"].mean()),
            "mean_abs_delta_qualified": float(qualified["abs_delta"].mean()) if len(qualified) else np.nan,
            "r_better_rate_qualified": float(qualified["r_better"].mean()) if len(qualified) else np.nan,
            "u_better_rate_qualified": float(qualified["u_better"].mean()) if len(qualified) else np.nan,
            "near_zero_rate_qualified": float(qualified["near_zero_delta"].mean()) if len(qualified) else np.nan,
            "mean_validation_accuracy_qualified": float(qualified["validation_accuracy"].mean()) if len(qualified) else np.nan,
            "mean_validation_loss_qualified": float(qualified["validation_loss"].mean()) if len(qualified) else np.nan,
            "mean_b1_over_sM_fixed_qualified": float(qualified["b1_over_sM_fixed"].mean()) if len(qualified) else np.nan,
            "mean_abs_delta_over_sM_fixed_qualified": float(qualified["abs_delta_over_sM_fixed"].mean()) if len(qualified) else np.nan,
        })
    seed_frame = pd.DataFrame(seed_rows)

    inference_rows: list[dict[str, object]] = []
    for (operator, scenario), group in seed_frame.groupby(["operator", "scenario"], sort=True):
        seed_offset = (0 if operator == "fedavg" else 1000) + (0 if scenario == "sync" else 2000)
        metrics = [
            "state_coverage", "joint_rate_all_late", "mean_b1_qualified", "mean_abs_delta_qualified",
            "r_better_rate_qualified", "u_better_rate_qualified", "mean_b1_over_sM_fixed_qualified",
            "mean_abs_delta_over_sM_fixed_qualified",
        ]
        for index, metric in enumerate(metrics):
            values = group[metric].to_numpy(float)
            finite = values[np.isfinite(values)]
            mean, low, high = bootstrap_mean(finite, seed=BOOTSTRAP_SEED + seed_offset + index) if len(finite) else (np.nan, np.nan, np.nan)
            inference_rows.append({
                "operator": operator, "scenario": scenario, "metric": metric,
                "seeds": int(len(group)), "finite_seed_values": int(len(finite)),
                "mean": mean, "ci_low": low, "ci_high": high,
                "bootstrap_replicates": BOOTSTRAP_REPLICATES,
                "bootstrap_seed": BOOTSTRAP_SEED + seed_offset + index,
            })
        point, low, high = bootstrap_ratio(
            group["b1_positive_qualified"].to_numpy(float),
            group["qualified_late_points"].to_numpy(float),
            seed=BOOTSTRAP_SEED + seed_offset + 50,
        )
        inference_rows.append({
            "operator": operator, "scenario": scenario, "metric": "conditional_b1_rate",
            "seeds": int(len(group)), "finite_seed_values": int(group["qualified_late_points"].gt(0).sum()),
            "mean": point, "ci_low": low, "ci_high": high,
            "bootstrap_replicates": BOOTSTRAP_REPLICATES,
            "bootstrap_seed": BOOTSTRAP_SEED + seed_offset + 50,
        })
        for threshold_name, threshold, metric in [
            ("35", state_thresholds["35"], "qualified_late_points"),
            ("40", state_thresholds["40"], "qualified_40_late_points"),
            ("50", state_thresholds["50"], "qualified_50_late_points"),
        ]:
            values = group[metric].to_numpy(float) / float(len(late_window))
            mean, low, high = bootstrap_mean(values, seed=BOOTSTRAP_SEED + seed_offset + 100 + int(threshold * 100))
            inference_rows.append({
                "operator": operator, "scenario": scenario, "metric": f"state_coverage_{threshold_name}",
                "seeds": int(len(group)), "finite_seed_values": int(len(values)),
                "mean": mean, "ci_low": low, "ci_high": high,
                "bootstrap_replicates": BOOTSTRAP_REPLICATES,
                "bootstrap_seed": BOOTSTRAP_SEED + seed_offset + 100 + int(threshold * 100),
            })
    inference = pd.DataFrame(inference_rows)

    ell_rows: list[dict[str, object]] = []
    for (operator, scenario), group in checkpoints.groupby(["operator", "scenario"], sort=True):
        late = group[group["late_window"] == 1].copy()
        per_seed: list[pd.DataFrame] = []
        for seed, seed_group in late.groupby("seed", sort=True):
            row: dict[str, object] = {"seed": int(seed)}
            for ell in ell_values:
                key = f"{ell:g}"
                positive = seed_group[f"b_ell_{key}"] > tau_num
                qualified = seed_group["state_qualified"] == 1
                row[f"all_rate_{key}"] = float(positive.mean())
                row[f"joint_rate_{key}"] = float((positive & qualified).sum() / max(1, len(seed_group)))
                row[f"conditional_{key}"] = float((positive & qualified).sum() / qualified.sum()) if qualified.sum() else np.nan
                row[f"mean_b_{key}_qualified"] = float(seed_group.loc[qualified, f"b_ell_{key}"].mean()) if qualified.any() else np.nan
            per_seed.append(pd.DataFrame([row]))
        per_seed_frame = pd.concat(per_seed, ignore_index=True)
        for ell in ell_values:
            key = f"{ell:g}"
            for metric in [f"all_rate_{key}", f"joint_rate_{key}", f"conditional_{key}", f"mean_b_{key}_qualified"]:
                values = per_seed_frame[metric].to_numpy(float)
                finite = values[np.isfinite(values)]
                mean, low, high = bootstrap_mean(finite, seed=BOOTSTRAP_SEED + int(ell * 1000) + (0 if operator == "fedavg" else 10000)) if len(finite) else (np.nan, np.nan, np.nan)
                ell_rows.append({
                    "operator": operator, "scenario": scenario, "ell": ell,
                    "metric": metric, "mean": mean, "ci_low": low, "ci_high": high,
                    "seeds": int(len(per_seed_frame)), "finite_seed_values": int(len(finite)),
                })
    ell_frame = pd.DataFrame(ell_rows)

    checkpoints.to_csv(out / "checkpoint_metrics.csv", index=False)
    seed_frame.to_csv(out / "seed_summary.csv", index=False)
    inference.to_csv(out / "inference.csv", index=False)
    ell_frame.to_csv(out / "ell_sensitivity.csv", index=False)
    pd.DataFrame(integrity_rows).to_csv(out / "integrity_by_job.csv", index=False)
    integrity = {
        "status": "PASS",
        "jobs": int(len(trace_paths)),
        "expected_jobs": expected_jobs,
        "checkpoint_rows": int(len(checkpoints)),
        "expected_checkpoint_rows": expected_jobs * (rounds // audit_interval),
        "late_rows": int((checkpoints["late_window"] == 1).sum()),
        "tau_num": tau_num,
        "fixed_scale_used": True,
        "seed_cluster_bootstrap": True,
        "bootstrap_replicates": BOOTSTRAP_REPLICATES,
        "bootstrap_seed": BOOTSTRAP_SEED,
        "state_thresholds": state_thresholds,
        "late_window": late_window,
        "sync_zero_rho": bool((checkpoints.loc[checkpoints["scenario"] == "sync", "rho"].abs() <= 1e-8).all()),
        "sync_zero_delta": bool((checkpoints.loc[checkpoints["scenario"] == "sync", "delta_m"].abs() <= 1e-6).all()),
    }
    (out / "integrity.json").write_text(json.dumps(integrity, indent=2) + "\n", encoding="utf-8")

    lines = [
        "# Learned-state natural finite-step validation",
        "",
        f"- Formal jobs: **{len(trace_paths)}/{expected_jobs}**; audit rows: **{len(checkpoints)}**.",
        f"- Late window: `{late_window}`; numerical threshold: `{tau_num:.9g}`.",
        "- The primary independent unit is the seed. Bootstrap intervals resample seeds, not rounds.",
        "- `B(ell)` and normalized values use the frozen development scales, not per-checkpoint `sm_raw`.",
        "",
        "## Delayed late-window summary",
        "",
        "| Operator | State coverage | Joint B(1) rate | Conditional B(1) rate | Mean B(1) on qualified states | R better rate |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    delayed = seed_frame[seed_frame["scenario"] == "delayed"]
    for operator, group in delayed.groupby("operator", sort=True):
        qualified = int(group["qualified_late_points"].sum())
        joint = int(group["b1_positive_qualified"].sum())
        lines.append(
            f"| {operator} | {group['qualified_late_points'].sum()}/{group['scheduled_late_points'].sum()} "
            f"({group['qualified_late_points'].sum()/group['scheduled_late_points'].sum():.3f}) | "
            f"{joint}/{int(group['scheduled_late_points'].sum())} ({joint/group['scheduled_late_points'].sum():.3f}) | "
            f"{joint}/{qualified} ({joint/qualified:.3f}) | "
            f"{group['mean_b1_qualified'].mean():.6f} | {group['r_better_rate_qualified'].mean():.3f} |"
        )
    lines.extend([
        "",
        "The joint rate uses all eight prespecified late points per seed as denominator; the conditional rate uses only state-qualified points.",
        "A positive `DeltaM` means the natural received branch R has lower audit loss than the innovation branch U at that finite step.",
        "The result is a finite-step, state-conditioned diagnostic and does not imply an endpoint accuracy gain or universal predictor failure.",
    ])
    (out / "LEARNED_STATE_FORMAL_REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps(integrity, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
