#!/usr/bin/env python3
from __future__ import annotations

import argparse
import itertools
import json
from pathlib import Path
import sys
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


PACKAGE_ROOT = Path(__file__).resolve().parents[1]
if str(PACKAGE_ROOT) not in sys.path:
    sys.path.insert(0, str(PACKAGE_ROOT))

from l96enkf import evaluate_health_summary  # noqa: E402


def bootstrap_mean_ci(
    values: np.ndarray,
    *,
    replicates: int,
    seed: int,
) -> tuple[float, float, float]:
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    if len(values) == 0:
        return float("nan"), float("nan"), float("nan")
    rng = np.random.default_rng(int(seed))
    draws = rng.integers(0, len(values), size=(int(replicates), len(values)))
    boot = values[draws].mean(axis=1)
    low, high = np.percentile(boot, [2.5, 97.5])
    return float(values.mean()), float(low), float(high)


def exact_sign_flip_p(values: np.ndarray) -> float:
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values) & (values != 0.0)]
    if len(values) == 0:
        return 1.0
    if len(values) > 20:
        return float("nan")
    magnitudes = np.abs(values)
    observed = abs(float(values.mean()))
    extreme = 0
    total = 2 ** len(values)
    tolerance = 1.0e-15
    for signs in itertools.product((-1.0, 1.0), repeat=len(values)):
        statistic = abs(float(np.mean(magnitudes * np.asarray(signs))))
        extreme += int(statistic >= observed - tolerance)
    return float(extreme / total)


def load_results(
    results: list[Path],
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    event_paths = [path for result in results for path in sorted((result / "events").glob("*.csv"))]
    if not event_paths:
        raise FileNotFoundError("No event CSV files found")
    events = pd.concat([pd.read_csv(path) for path in event_paths], ignore_index=True)
    summary_paths = [result / "summary.csv" for result in results]
    if any(not path.exists() for path in summary_paths):
        raise FileNotFoundError("A supplied result is missing summary.csv")
    summaries = pd.concat([pd.read_csv(path) for path in summary_paths], ignore_index=True)
    health_paths = [
        path for result in results for path in sorted((result / "health").glob("*.csv"))
    ]
    health = (
        pd.concat([pd.read_csv(path) for path in health_paths], ignore_index=True)
        if health_paths
        else pd.DataFrame()
    )
    metadata = json.loads((results[0] / "metadata.json").read_text(encoding="utf-8"))
    return events, summaries, health, metadata


def markdown_table(frame: pd.DataFrame) -> str:
    if frame.empty:
        return "(no rows)"
    columns = [str(value) for value in frame.columns]
    lines = [
        "| " + " | ".join(columns) + " |",
        "| " + " | ".join("---" for _ in columns) + " |",
    ]
    for row in frame.itertuples(index=False, name=None):
        formatted = []
        for value in row:
            if isinstance(value, (float, np.floating)):
                formatted.append("nan" if not np.isfinite(value) else f"{float(value):.6g}")
            else:
                formatted.append(str(value))
        lines.append("| " + " | ".join(formatted) + " |")
    return "\n".join(lines)


def plot_summary(seed_units: pd.DataFrame, out: Path) -> None:
    colors = {"dense_obs": "#0072B2", "sparse_obs": "#D55E00"}
    scenarios = [value for value in ("dense_obs", "sparse_obs") if value in set(seed_units["scenario"])]
    figure, axes = plt.subplots(1, 3, figsize=(7.2, 2.45))

    for scenario in scenarios:
        frame = seed_units.loc[seed_units["scenario"] == scenario]
        axes[0].scatter(
            np.full(len(frame), scenarios.index(scenario)),
            frame["transmission_eta"],
            s=17,
            facecolors="none",
            edgecolors=colors[scenario],
            linewidths=0.8,
        )
        axes[0].scatter(
            scenarios.index(scenario), frame["transmission_eta"].mean(),
            marker="D", s=28, color=colors[scenario], zorder=3,
        )
    axes[0].set_xticks(range(len(scenarios)), [value.replace("_obs", "") for value in scenarios])
    axes[0].set_ylabel(r"hidden-mode transmission $\eta$")
    axes[0].set_title("A  Native EnKF transmission", loc="left", fontweight="normal")

    width = 0.16
    for metric_index, (metric, label, marker) in enumerate((
        ("control_contrast", "current control", "o"),
        ("audit_contrast", "future audit", "s"),
    )):
        for scenario_index, scenario in enumerate(scenarios):
            frame = seed_units.loc[seed_units["scenario"] == scenario]
            x = scenario_index + (metric_index - 0.5) * width
            axes[1].scatter(
                np.full(len(frame), x), frame[metric], s=14, marker=marker,
                facecolors="none" if metric_index else colors[scenario],
                edgecolors=colors[scenario], linewidths=0.7,
            )
            axes[1].scatter(
                x, frame[metric].mean(), marker="D", s=24,
                color=colors[scenario], zorder=3,
            )
    axes[1].axhline(0.0, color="#777777", linewidth=0.7, linestyle="--")
    axes[1].set_xticks(range(len(scenarios)), [value.replace("_obs", "") for value in scenarios])
    axes[1].set_ylabel(r"$L_+ - L_-$ (lower favors $+c$)")
    axes[1].set_title("B  Response separation", loc="left", fontweight="normal")
    axes[1].plot([], [], marker="o", color="#333333", linestyle="none", label="control")
    axes[1].plot([], [], marker="s", markerfacecolor="none", color="#333333", linestyle="none", label="future audit")
    axes[1].legend(frameon=False, fontsize=6, loc="best")

    for scenario_index, scenario in enumerate(scenarios):
        frame = seed_units.loc[seed_units["scenario"] == scenario]
        for offset, (metric, marker) in enumerate((
            ("control_ordered_fraction", "o"),
            ("audit_ordered_fraction", "s"),
        )):
            x = scenario_index + (offset - 0.5) * width
            axes[2].scatter(
                np.full(len(frame), x), frame[metric], s=14, marker=marker,
                facecolors="none" if offset else colors[scenario],
                edgecolors=colors[scenario], linewidths=0.7,
            )
            axes[2].scatter(x, frame[metric].mean(), marker="D", s=24, color=colors[scenario])
    axes[2].set_ylim(-0.03, 1.03)
    axes[2].set_xticks(range(len(scenarios)), [value.replace("_obs", "") for value in scenarios])
    axes[2].set_ylabel("strict ordering fraction")
    axes[2].set_title("C  Opposite-response prevalence", loc="left", fontweight="normal")

    for axis in axes:
        axis.spines["top"].set_visible(False)
        axis.spines["right"].set_visible(False)
        axis.tick_params(labelsize=6.5)
        axis.title.set_fontsize(8)
        axis.xaxis.label.set_size(7)
        axis.yaxis.label.set_size(7)
    figure.tight_layout(w_pad=1.5)
    figure.savefig(out / "l96_enkf_cross_domain.png", dpi=400, bbox_inches="tight")
    figure.savefig(out / "l96_enkf_cross_domain.pdf", bbox_inches="tight")
    plt.close(figure)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--result", type=Path, nargs="+", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--bootstrap-replicates", type=int, default=None)
    parser.add_argument("--bootstrap-seed", type=int, default=None)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    events, summaries, health, metadata = load_results(args.result)
    config = metadata["config"]
    stage = str(config.get("protocol", {}).get("stage", "unknown"))
    is_formal = stage in {"formal_holdout", "formal_holdout_healthy"}
    requires_filter_health = stage == "formal_holdout_healthy"
    pair_key = ["seed", "scenario", "cycle", "dose"]
    if events.duplicated(pair_key).any():
        raise ValueError("Duplicate paired events detected")
    if summaries.duplicated(["seed", "scenario"]).any():
        raise ValueError("Duplicate job summaries detected")
    if not health.empty and health.duplicated(["seed", "scenario", "cycle"]).any():
        raise ValueError("Duplicate filter-health cycles detected")

    effective_seeds = sorted(int(value) for value in metadata["effective_seeds"])
    effective_scenarios = sorted(str(value) for value in metadata["effective_scenarios"])
    expected_jobs = len(effective_seeds) * len(effective_scenarios)
    expected_events = (
        expected_jobs
        * len(config["pair"]["event_cycles"])
        * len(config["pair"]["doses"])
    )
    expected_health_rows = expected_jobs * int(config["system"]["measured_cycles"])
    health_rows_complete = bool(
        not health.empty
        and len(health) == expected_health_rows
        and health["all_finite"].eq(1).all()
    )
    health_unit_rows: list[dict[str, Any]] = []
    if "health" in config:
        for row in summaries.to_dict(orient="records"):
            checks = evaluate_health_summary(row, config["health"])
            health_unit_rows.append(
                {
                    "seed": int(row["seed"]),
                    "scenario": str(row["scenario"]),
                    "mean_analysis_nrmse": float(
                        row.get("mean_analysis_nrmse", row["mean_baseline_analysis_nrmse"])
                    ),
                    "mean_forecast_nrmse": float(
                        row.get("mean_forecast_nrmse", row["mean_baseline_forecast_nrmse"])
                    ),
                    "mean_climatology_nrmse": float(row["mean_climatology_nrmse"]),
                    "analysis_improvement_fraction": float(
                        row["analysis_improvement_fraction"]
                    ),
                    "analysis_vs_forecast_delta": float(
                        row["analysis_vs_forecast_delta"]
                    ),
                    "analysis_vs_climatology_delta": float(
                        row["analysis_vs_climatology_delta"]
                    ),
                    "last_minus_first_analysis_nrmse": float(
                        row["last_minus_first_analysis_nrmse"]
                    ),
                    "mean_spread_skill_ratio": float(row["mean_spread_skill_ratio"]),
                    **{key: int(value) for key, value in checks.items()},
                }
            )
    health_units = pd.DataFrame(health_unit_rows)
    filter_health_pass = bool(
        not health_units.empty
        and health_rows_complete
        and health_units["health_pass"].eq(1).all()
        and len(health_units) == expected_jobs
    )
    integrity_columns = [
        "forecast_centered_pair_error",
        "forecast_mean_separation_error",
        "gain_plus_error",
        "gain_minus_error",
        "analysis_centered_pair_error",
        "analysis_mean_separation_error",
        "perturbation_norm_balance_error",
    ]
    tolerance = float(config["selection"]["integrity_tolerance"])
    replay_tolerance = float(config["selection"]["replay_tolerance"])
    integrity = {
        "stage": stage,
        "events": int(len(events)),
        "expected_events": int(expected_events),
        "jobs": int(len(summaries)),
        "expected_jobs": int(expected_jobs),
        "all_finite": bool(events["all_finite"].eq(1).all()),
        "max_replay_error": float(summaries["max_replay_error"].max()),
        "max_nullspace_survival_error": float(
            events["nullspace_survival_error"].dropna().max()
            if events["nullspace_survival_error"].notna().any()
            else 0.0
        ),
    }
    for column in integrity_columns:
        integrity[f"max_{column}"] = float(events[column].max())
    integrity["pass"] = bool(
        integrity["events"] == expected_events
        and integrity["jobs"] == expected_jobs
        and integrity["all_finite"]
        and integrity["max_replay_error"] <= replay_tolerance
        and integrity["max_nullspace_survival_error"] <= tolerance
        and all(integrity[f"max_{column}"] <= tolerance for column in integrity_columns)
    )

    seed_units = (
        events.groupby(["dose", "scenario", "seed"], as_index=False)
        .agg(
            pair_events=("cycle", "size"),
            control_contrast=("control_contrast", "mean"),
            audit_contrast=("audit_contrast", "mean"),
            control_ordered_fraction=("control_ordered", "mean"),
            audit_ordered_fraction=("audit_ordered", "mean"),
            audit_plus_better_fraction=("audit_plus_better", "mean"),
            audit_conditional_regret=("audit_conditional_regret", "mean"),
            audit_unconditional_burden=("audit_unconditional_burden", "mean"),
            transmission_eta=("transmission_eta", "mean"),
            task_transmission_alignment=("task_transmission_alignment", "mean"),
        )
    )
    inference_config = config["inference"]
    replicates = int(
        args.bootstrap_replicates
        if args.bootstrap_replicates is not None
        else inference_config["bootstrap_replicates"]
    )
    bootstrap_seed = int(
        args.bootstrap_seed
        if args.bootstrap_seed is not None
        else inference_config["bootstrap_seed"]
    )
    favorable_min = int(inference_config["favorable_seeds_min"])

    inference_rows: list[dict[str, Any]] = []
    formal_cells: list[dict[str, Any]] = []
    for index, ((dose, scenario), frame) in enumerate(
        seed_units.groupby(["dose", "scenario"], sort=True)
    ):
        metrics: dict[str, tuple[float, float, float]] = {}
        for metric_index, metric in enumerate((
            "control_contrast",
            "audit_contrast",
            "control_ordered_fraction",
            "audit_ordered_fraction",
            "audit_plus_better_fraction",
            "audit_unconditional_burden",
            "transmission_eta",
        )):
            metrics[metric] = bootstrap_mean_ci(
                frame[metric].to_numpy(float),
                replicates=replicates,
                seed=bootstrap_seed + index * 100 + metric_index,
            )
        control_negative = int((frame["control_contrast"] < 0.0).sum())
        audit_negative = int((frame["audit_contrast"] < 0.0).sum())
        audit_ordered_seeds = int((frame["audit_ordered_fraction"] > 0.0).sum())
        control_pass = bool(
            metrics["control_contrast"][2] < 0.0
            and control_negative >= favorable_min
            and metrics["control_ordered_fraction"][1] > 0.0
        )
        audit_pass = bool(
            metrics["audit_contrast"][2] < 0.0
            and audit_negative >= favorable_min
            and metrics["audit_ordered_fraction"][1] > 0.0
            and audit_ordered_seeds >= favorable_min
        )
        row: dict[str, Any] = {
            "dose": float(dose),
            "scenario": str(scenario),
            "seeds": int(frame["seed"].nunique()),
            "control_negative_seeds": control_negative,
            "audit_negative_seeds": audit_negative,
            "audit_ordered_seeds": audit_ordered_seeds,
            "control_exact_sign_flip_p": exact_sign_flip_p(frame["control_contrast"].to_numpy(float)),
            "audit_exact_sign_flip_p": exact_sign_flip_p(frame["audit_contrast"].to_numpy(float)),
            "control_rule_pass": int(control_pass) if is_formal else None,
            "audit_rule_pass": int(audit_pass) if is_formal else None,
        }
        for metric, (mean, low, high) in metrics.items():
            row[f"{metric}_mean"] = mean
            row[f"{metric}_ci_low"] = low
            row[f"{metric}_ci_high"] = high
        inference_rows.append(row)
        formal_cells.append({"scenario": str(scenario), "control_pass": control_pass, "audit_pass": audit_pass})
    inference = pd.DataFrame(inference_rows)

    control_rules_pass = bool(all(cell["control_pass"] for cell in formal_cells))
    future_audit_rules_pass = bool(all(cell["audit_pass"] for cell in formal_cells))
    verdict = {
        "status": "not_formal" if not is_formal else "joint_pass",
        "stage": stage,
        "independent_unit": "seed",
        "integrity_pass": bool(integrity["pass"]),
        "filter_health_required": requires_filter_health,
        "filter_health_pass": filter_health_pass if requires_filter_health else None,
        "control_rules_pass": control_rules_pass if is_formal else None,
        "future_audit_rules_pass": future_audit_rules_pass if is_formal else None,
        "supports_second_native_actuator_class": False,
        "events": int(len(events)),
        "seeds": int(events["seed"].nunique()),
        "scenarios": sorted(events["scenario"].astype(str).unique().tolist()),
        "task_outcomes_used_for_dose_selection": False,
        "interpretation_boundary": (
            "Anomaly-only observers and an OSSE truth-referenced construction; "
            "not operational NWP and not a universality claim."
        ),
    }
    if is_formal:
        joint = bool(
            verdict["integrity_pass"]
            and (filter_health_pass if requires_filter_health else True)
            and control_rules_pass
            and future_audit_rules_pass
        )
        verdict["status"] = "joint_pass" if joint else "formal_fail"
        verdict["supports_second_native_actuator_class"] = bool(
            joint and stage == "formal_holdout_healthy"
        )

    events.to_csv(args.out / "paired_events.csv", index=False)
    seed_units.to_csv(args.out / "seed_scenario_units.csv", index=False)
    inference.to_csv(args.out / "scenario_inference.csv", index=False)
    if not health_units.empty:
        health_units.to_csv(args.out / "filter_health_units.csv", index=False)
    filter_health_record = {
        "required": requires_filter_health,
        "expected_rows": int(expected_health_rows),
        "observed_rows": int(len(health)),
        "rows_complete_and_finite": health_rows_complete,
        "units": int(len(health_units)),
        "expected_units": int(expected_jobs),
        "all_units_pass": bool(
            not health_units.empty and health_units["health_pass"].eq(1).all()
        ),
        "pass": filter_health_pass,
    }
    (args.out / "filter_health.json").write_text(
        json.dumps(filter_health_record, indent=2) + "\n", encoding="utf-8"
    )
    (args.out / "integrity.json").write_text(
        json.dumps(integrity, indent=2) + "\n", encoding="utf-8"
    )
    (args.out / "formal_verdict.json").write_text(
        json.dumps(verdict, indent=2) + "\n", encoding="utf-8"
    )
    plot_units = seed_units
    if len(config["pair"]["doses"]) > 1:
        selected_for_plot = float(sorted(config["pair"]["doses"])[0])
        plot_units = seed_units.loc[np.isclose(seed_units["dose"], selected_for_plot)]
    plot_summary(plot_units, args.out)

    report = [
        "# L96-EnKF cross-domain mechanism report",
        "",
        f"- Stage: **{stage}**",
        f"- Verdict: **{verdict['status']}**",
        f"- Events: {len(events)}",
        f"- Independent seeds: {events['seed'].nunique()}",
        f"- Native EnKF fiber integrity: **{'PASS' if integrity['pass'] else 'FAIL'}**",
        (
            f"- Frozen EnKF filter health: **{'PASS' if filter_health_pass else 'FAIL'}**"
            if requires_filter_health
            else "- Frozen EnKF filter health: not a criterion for this legacy stage"
        ),
        "- Formal decision uses seed-level inference; events are not replicates.",
        "",
        "## Filter health",
        "",
        markdown_table(health_units),
        "",
        "## Scenario inference",
        "",
        markdown_table(inference),
        "",
        "## Interpretation",
        "",
        (
            "A formal joint pass supports a second native actuator-class instantiation: "
            "the EnKF analysis map transports an anomaly-invisible common displacement "
            "through B=I-KH, and the paired states separate on a future forecast audit."
        ),
        "Conditional regret is descriptive after strict ordering; it is not a pass criterion.",
        "",
    ]
    (args.out / "L96_ENKF_REPORT.md").write_text("\n".join(report), encoding="utf-8")
    print(json.dumps(verdict, indent=2))


if __name__ == "__main__":
    main()
