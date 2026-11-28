#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml


OPERATORS = ("fedavg", "fedprox", "fedadam")
COLORS = {"fedavg": "#3B6FB6", "fedprox": "#D4872C", "fedadam": "#2E8B70"}
DISPLAY_LABELS = {"fedavg": "FedAvg", "fedprox": "FedProx", "fedadam": "FedAdam"}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_result_files(
    roots: list[Path], directory: str
) -> tuple[pd.DataFrame, list[Path]]:
    paths = [
        path
        for root in roots
        for path in sorted((root / directory).glob("*.csv"))
    ]
    if not paths:
        raise FileNotFoundError(f"No CSV files found under {directory}")
    return pd.concat([pd.read_csv(path) for path in paths], ignore_index=True), paths


def exact_sign_flip_p(values: np.ndarray) -> float:
    effects = np.asarray(values, dtype=float)
    effects = effects[np.isfinite(effects) & (np.abs(effects) > 0.0)]
    count = len(effects)
    if count == 0:
        return float("nan")
    observed = abs(float(np.mean(effects)))
    magnitudes = np.abs(effects)
    exceed = 0
    total = 1 << count
    for mask in range(total):
        signs = np.asarray(
            [1.0 if mask & (1 << index) else -1.0 for index in range(count)]
        )
        exceed += abs(float(np.mean(signs * magnitudes))) >= observed - 1e-15
    return exceed / total


def bootstrap_mean_ci(
    values: np.ndarray, *, replicates: int, seed: int
) -> tuple[float, float]:
    effects = np.asarray(values, dtype=float)
    effects = effects[np.isfinite(effects)]
    if len(effects) == 0:
        return float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    draws = rng.choice(effects, size=(replicates, len(effects)), replace=True)
    return tuple(float(value) for value in np.quantile(draws.mean(axis=1), [0.025, 0.975]))


def trapezoid_by_dose(group: pd.DataFrame, column: str) -> float:
    ordered = group.sort_values("dose")
    return float(
        np.trapezoid(
            ordered[column].to_numpy(dtype=float),
            ordered["dose"].to_numpy(dtype=float),
        )
    )


def seed_auc_table(seed_dose: pd.DataFrame, panel_count: int) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for (operator, seed), group in seed_dose.groupby(
        ["operator", "seed"], sort=True
    ):
        row = {
            "operator": operator,
            "seed": int(seed),
            "common_masking_auc": trapezoid_by_dose(group, "masking_common"),
            "balanced_masking_auc": trapezoid_by_dose(group, "masking_balanced"),
            "delta_masking_auc": trapezoid_by_dose(
                group, "masking_common_minus_balanced"
            ),
            "mapped_delta_masking_auc": trapezoid_by_dose(
                group, "mapped_masking_common_minus_balanced"
            ),
            "angular_delta_masking_auc": trapezoid_by_dose(
                group, "angular_masking_common_minus_balanced"
            ),
        }
        for panel in range(panel_count):
            row[f"panel_{panel}_delta_masking_auc"] = trapezoid_by_dose(
                group, f"panel_{panel}_masking_common_minus_balanced"
            )
        rows.append(row)
    return pd.DataFrame(rows)


def markdown_table(frame: pd.DataFrame) -> str:
    if frame.empty:
        return "(no rows)"
    columns = [str(column) for column in frame.columns]
    lines = [
        "| " + " | ".join(columns) + " |",
        "| " + " | ".join("---" for _ in columns) + " |",
    ]
    for row in frame.itertuples(index=False, name=None):
        values = []
        for value in row:
            if isinstance(value, (float, np.floating)):
                values.append(
                    "nan" if not np.isfinite(value) else f"{float(value):.6g}"
                )
            else:
                values.append(str(value))
        lines.append("| " + " | ".join(values) + " |")
    return "\n".join(lines)


def plot_results(
    seed_dose: pd.DataFrame,
    seed_auc: pd.DataFrame,
    inference: pd.DataFrame,
    out: Path,
) -> None:
    operators = [value for value in OPERATORS if value in set(seed_auc["operator"])]
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.35))

    for operator in operators:
        subset = seed_dose.loc[seed_dose["operator"] == operator]
        summary = (
            subset.groupby("dose")["masking_common_minus_balanced"]
            .agg(["mean", "std", "count"])
            .reset_index()
        )
        error = summary["std"].fillna(0.0) / np.sqrt(summary["count"].clip(lower=1))
        axes[0].plot(
            summary["dose"],
            summary["mean"],
            marker="o",
            markersize=3,
            linewidth=1.1,
            color=COLORS[operator],
            label=DISPLAY_LABELS[operator],
        )
        axes[0].fill_between(
            summary["dose"],
            summary["mean"] - error,
            summary["mean"] + error,
            color=COLORS[operator],
            alpha=0.14,
            linewidth=0,
        )
    axes[0].axhline(0.0, color="#777777", linewidth=0.7, linestyle="--")
    axes[0].set_xlabel(r"relative perturbation amplitude $\rho$")
    axes[0].set_ylabel("common - balanced masking")
    axes[0].set_title("Response to equal-energy perturbations", loc="center", pad=5)
    axes[0].legend(frameon=False, fontsize=6)

    positions = np.arange(len(operators), dtype=float)
    for index, operator in enumerate(operators):
        values = seed_auc.loc[
            seed_auc["operator"] == operator, "delta_masking_auc"
        ].to_numpy(dtype=float)
        jitter = np.linspace(-0.07, 0.07, len(values)) if len(values) > 1 else np.zeros(1)
        axes[1].scatter(
            np.full(len(values), positions[index]) + jitter,
            values,
            s=16,
            color=COLORS[operator],
            alpha=0.8,
            edgecolors="white",
            linewidths=0.35,
        )
        row = inference.loc[inference["operator"] == operator].iloc[0]
        axes[1].errorbar(
            positions[index],
            row["mean_delta_masking_auc"],
            yerr=np.asarray(
                [
                    [row["mean_delta_masking_auc"] - row["ci_low"]],
                    [row["ci_high"] - row["mean_delta_masking_auc"]],
                ]
            ),
            fmt="D",
            color="#20252B",
            markersize=3.5,
            capsize=2,
            linewidth=0.9,
        )
    axes[1].axhline(0.0, color="#777777", linewidth=0.7, linestyle="--")
    axes[1].set_xticks(positions, [DISPLAY_LABELS[value] for value in operators])
    axes[1].set_ylabel(r"seed-level $\Delta\mathrm{AUC}^{mask}$")
    axes[1].set_title("Formal seed units", loc="center", pad=5)

    secondary_columns = (
        ("delta_masking_auc", "message"),
        ("mapped_delta_masking_auc", "operator-mapped"),
        ("angular_delta_masking_auc", "angular"),
    )
    width = 0.23
    for offset, (column, label) in enumerate(secondary_columns):
        means = [
            float(
                seed_auc.loc[seed_auc["operator"] == operator, column].mean()
            )
            for operator in operators
        ]
        axes[2].bar(
            positions + (offset - 1) * width,
            means,
            width,
            label=label,
            color=("#4C78A8", "#72B7B2", "#B8BEC7")[offset],
        )
    axes[2].axhline(0.0, color="#777777", linewidth=0.7, linestyle="--")
    axes[2].set_xticks(positions, [DISPLAY_LABELS[value] for value in operators])
    axes[2].set_ylabel("endpoint-specific AUC contrast")
    axes[2].set_title("Endpoint-direction robustness", loc="center", pad=5)
    axes[2].legend(frameon=False, fontsize=5.8)
    axes[2].text(
        0.98,
        0.04,
        "scales are not comparable",
        transform=axes[2].transAxes,
        ha="right",
        va="bottom",
        fontsize=5.4,
        color="#555555",
    )

    for panel, axis in zip("ABC", axes):
        axis.spines["top"].set_visible(False)
        axis.spines["right"].set_visible(False)
        axis.tick_params(labelsize=6.5)
        axis.title.set_fontsize(8)
        axis.xaxis.label.set_size(7)
        axis.yaxis.label.set_size(7)
        axis.text(
            -0.18,
            1.06,
            panel,
            transform=axis.transAxes,
            fontsize=8,
            fontweight="normal",
            ha="left",
            va="bottom",
        )
    fig.tight_layout(w_pad=2.1)
    fig.savefig(out / "randomized_common_mode_masking.png", dpi=400, bbox_inches="tight")
    fig.savefig(out / "randomized_common_mode_masking.pdf", bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--result", type=Path, nargs="+", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--bootstrap-replicates", type=int, default=None)
    parser.add_argument("--bootstrap-seed", type=int, default=None)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    metadata = [
        json.loads((root / "metadata.json").read_text(encoding="utf-8"))
        for root in args.result
    ]
    configs = [record["config"] for record in metadata]
    for record, config_part in zip(metadata, configs):
        if str(config_part.get("protocol", {}).get("phase")) != "formal_holdout":
            raise ValueError("Analysis accepts formal_holdout results only")
        if not bool(config_part.get("protocol", {}).get("released", False)):
            raise ValueError("Formal result was not produced from a released config")
        if record.get("task_outcomes_computed") is not False:
            raise ValueError("Formal result metadata does not certify outcome-free execution")
    config_hashes = {record["config_file_sha256"] for record in metadata}
    if len(config_hashes) != 1:
        raise ValueError("Formal result parts do not share one released config")
    config_paths = {str(record["config_path"]) for record in metadata}
    if len(config_paths) != 1:
        raise ValueError("Formal result parts do not reference one released config path")
    released_config_path = Path(next(iter(config_paths)))
    if not released_config_path.exists():
        raise FileNotFoundError(released_config_path)
    if sha256(released_config_path) != next(iter(config_hashes)):
        raise ValueError("Released config file changed after formal execution")
    with released_config_path.open("r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    release_record_path = Path(str(config["protocol"]["release_record"]))
    release_record = json.loads(release_record_path.read_text(encoding="utf-8"))
    if release_record.get("status") != "formal_config_released":
        raise ValueError("Formal release record is not valid")
    if release_record.get("released_config_sha256") != next(iter(config_hashes)):
        raise ValueError("Formal result hash differs from the release record")

    measurements, measurement_paths = load_result_files(args.result, "measurements")
    integrity, integrity_paths = load_result_files(args.result, "integrity")
    key = ["operator", "scenario", "seed", "round", "dose"]
    if measurements.duplicated(key, keep=False).any():
        raise ValueError("Duplicate formal measurement events detected")
    if integrity.duplicated(key, keep=False).any():
        raise ValueError("Duplicate formal integrity events detected")

    preregistration_path = (
        Path(__file__).resolve().parents[1]
        / "randomized_common_mode_masking/PREREGISTRATION.json"
    )
    preregistration = json.loads(preregistration_path.read_text(encoding="utf-8"))
    expected_seeds = {int(value) for value in preregistration["formal_seeds"]}
    expected_operators = {str(value) for value in preregistration["operators"]}
    expected_scenarios = {
        str(value["name"]) for value in config["experiment"]["scenarios"]
    }
    measurement_cfg = config["measurement"]
    expected_rounds = set(
        range(
            int(measurement_cfg["first_round"]),
            int(measurement_cfg["last_round"]) + 1,
            int(measurement_cfg["interval"]),
        )
    )
    expected_doses = {float(value) for value in measurement_cfg["doses"]}
    expected_events = (
        len(expected_seeds)
        * len(expected_operators)
        * len(expected_scenarios)
        * len(expected_rounds)
        * len(expected_doses)
    )
    thresholds = config["integrity"]
    matched_round_groups = integrity.groupby(["seed", "scenario", "round"])
    integrity_checks = {
        "event_count": len(measurements) == expected_events == len(integrity),
        "seed_support": set(measurements["seed"].astype(int)) == expected_seeds,
        "operator_support": set(measurements["operator"].astype(str))
        == expected_operators,
        "scenario_support": set(measurements["scenario"].astype(str))
        == expected_scenarios,
        "round_support": set(measurements["round"].astype(int)) == expected_rounds,
        "dose_support": set(measurements["dose"].astype(float)) == expected_doses,
        "local_energy_equal": float(integrity["local_energy_branch_max_abs_error"].max())
        <= float(thresholds["local_energy_atol"]),
        "injected_energy_equal": float(integrity["injected_energy_relative_error"].max())
        <= float(thresholds["injected_energy_relative_tolerance"]),
        "common_mean_shift_valid": float(integrity["common_mean_shift_relative_error"].max())
        <= float(thresholds["common_mean_shift_tolerance"]),
        "balanced_mean_zero": float(integrity["balanced_weighted_mean_relative_norm"].max())
        <= float(thresholds["balanced_mean_relative_tolerance"]),
        "balanced_coefficients_valid": max(
            float(integrity["balanced_weighted_mean_error"].max()),
            float(integrity["balanced_weighted_second_moment_error"].max()),
        )
        <= float(thresholds["balanced_coefficient_atol"]),
        "dose_zero_exact": bool(integrity["dose_zero_sketch_exact"].eq(1).all()),
        "all_finite": bool(integrity["all_finite"].eq(1).all()),
        "operators_share_client_schedule": bool(
            matched_round_groups["client_schedule_sha256"].nunique().le(1).all()
        ),
        "operators_share_local_randomness": bool(
            matched_round_groups["local_randomness_sha256"].nunique().le(1).all()
        ),
        "operators_share_history_lag": bool(
            matched_round_groups["history_lag"].nunique().le(1).all()
        ),
        "operators_share_direction_sign": bool(
            matched_round_groups["history_direction_sign"].nunique().le(1).all()
        ),
        "operators_share_balanced_seed": bool(
            matched_round_groups["balanced_coefficient_seed"].nunique().le(1).all()
        ),
    }
    if not all(integrity_checks.values()):
        failed = [name for name, passed in integrity_checks.items() if not passed]
        raise ValueError(f"Formal integrity audit failed: {failed}")

    panel_common = sorted(
        column
        for column in measurements.columns
        if column.startswith("masking_common_panel_")
    )
    panel_balanced = sorted(
        column
        for column in measurements.columns
        if column.startswith("masking_balanced_panel_")
    )
    if len(panel_common) != len(panel_balanced) or not panel_common:
        raise ValueError("CountSketch panel columns are incomplete")
    panel_count = len(panel_common)
    for panel in range(panel_count):
        measurements[f"panel_{panel}_masking_common_minus_balanced"] = (
            measurements[f"masking_common_panel_{panel}"]
            - measurements[f"masking_balanced_panel_{panel}"]
        )
    measurements["angular_masking_common_minus_balanced"] = (
        measurements["angular_masking_common"]
        - measurements["angular_masking_balanced"]
    )

    aggregate_columns = [
        "masking_common",
        "masking_balanced",
        "masking_common_minus_balanced",
        "mapped_masking_common_minus_balanced",
        "angular_masking_common_minus_balanced",
    ] + [
        f"panel_{panel}_masking_common_minus_balanced"
        for panel in range(panel_count)
    ]
    scenario_dose = (
        measurements.groupby(
            ["operator", "seed", "scenario", "dose"], as_index=False
        )[aggregate_columns]
        .mean()
    )
    seed_dose = (
        scenario_dose.groupby(["operator", "seed", "dose"], as_index=False)[
            aggregate_columns
        ]
        .mean()
    )
    seed_auc = seed_auc_table(seed_dose, panel_count)
    seed_dose.to_csv(args.out / "seed_operator_dose_curves.csv", index=False)
    seed_auc.to_csv(args.out / "seed_operator_auc.csv", index=False)

    inference_cfg = config["inference"]
    replicates = int(
        args.bootstrap_replicates
        if args.bootstrap_replicates is not None
        else inference_cfg["bootstrap_replicates"]
    )
    bootstrap_seed = int(
        args.bootstrap_seed
        if args.bootstrap_seed is not None
        else inference_cfg["bootstrap_seed"]
    )
    inference_rows = []
    for index, operator in enumerate(OPERATORS):
        values = seed_auc.loc[
            seed_auc["operator"] == operator, "delta_masking_auc"
        ].to_numpy(dtype=float)
        low, high = bootstrap_mean_ci(
            values, replicates=replicates, seed=bootstrap_seed + index
        )
        positive = int(np.sum(values > 0.0))
        passed = bool(
            len(values) >= int(inference_cfg["minimum_complete_seeds"])
            and float(np.mean(values)) > 0.0
            and (
                low > 0.0
                if bool(inference_cfg.get("require_ci_lower_above_zero", True))
                else True
            )
            and positive >= int(inference_cfg["minimum_positive_seeds"])
            and exact_sign_flip_p(values) <= 0.05
        )
        inference_rows.append(
            {
                "operator": operator,
                "seeds": len(values),
                "mean_delta_masking_auc": float(np.mean(values)),
                "ci_low": low,
                "ci_high": high,
                "positive_seeds": positive,
                "exact_sign_flip_p": exact_sign_flip_p(values),
                "passed": int(passed),
            }
        )
    inference = pd.DataFrame(inference_rows)
    inference.to_csv(args.out / "operator_inference.csv", index=False)

    panel_rows = []
    for operator in OPERATORS:
        subset = seed_auc.loc[seed_auc["operator"] == operator]
        for panel in range(panel_count):
            values = subset[f"panel_{panel}_delta_masking_auc"].to_numpy(dtype=float)
            panel_rows.append(
                {
                    "operator": operator,
                    "panel": panel,
                    "mean_delta_masking_auc": float(np.mean(values)),
                    "positive_seeds": int(np.sum(values > 0.0)),
                }
            )
    panel_sensitivity = pd.DataFrame(panel_rows)
    panel_sensitivity.to_csv(args.out / "panel_sensitivity.csv", index=False)

    joint_pass = bool(inference["passed"].eq(1).all())
    verdict = {
        "status": "joint_pass" if joint_pass else "joint_fail",
        "supports_cross_operator_energy_orthogonal_common_mode_masking": joint_pass,
        "independent_unit": "seed",
        "formal_events": len(measurements),
        "formal_seed_operator_units": len(seed_auc),
        "bootstrap_replicates": replicates,
        "bootstrap_seed": bootstrap_seed,
        "integrity_checks": integrity_checks,
        "operator_results": inference.to_dict(orient="records"),
        "accuracy_used": False,
        "task_outcomes_used": False,
        "interpretation_boundary": preregistration["interpretation_boundary"],
    }
    (args.out / "formal_verdict.json").write_text(
        json.dumps(verdict, indent=2) + "\n", encoding="utf-8"
    )
    integrity_record = {
        "checks": integrity_checks,
        "measurement_files": {
            str(path): sha256(path) for path in measurement_paths
        },
        "integrity_files": {str(path): sha256(path) for path in integrity_paths},
        "config_file_sha256": next(iter(config_hashes)),
        "preregistration_sha256": sha256(preregistration_path),
        "all_passed": all(integrity_checks.values()),
    }
    (args.out / "integrity.json").write_text(
        json.dumps(integrity_record, indent=2) + "\n", encoding="utf-8"
    )

    plot_results(seed_dose, seed_auc, inference, args.out)
    report = [
        "# Randomized Common-Mode Masking Formal Report",
        "",
        f"- Formal verdict: **{'PASS' if joint_pass else 'FAIL'}**",
        f"- Formal events: {len(measurements)}",
        f"- Independent seed x operator units: {len(seed_auc)}",
        "- Task outcomes or accuracy used in the decision: no",
        "",
        "## Operator-level primary inference",
        "",
        markdown_table(inference),
        "",
        "## Interpretation",
        "",
    ]
    if joint_pass:
        report.append(
            "All three operators passed the frozen seed-level rule. Under equal injected energy and identical local updates, organizing displacement as a common mode produced stronger independently defined CountSketch masking than the weighted-mean-zero balanced mode."
        )
    else:
        failed = inference.loc[inference["passed"] == 0, "operator"].tolist()
        report.append(
            "The frozen cross-operator claim was not established. Failed operators: "
            + ", ".join(failed)
            + ". The natural stale-exposure relationship must remain descriptive or be restricted to operators/endpoints that passed."
        )
    report.extend(
        [
            "",
            "The intervention is a message-level stale-like displacement, not full stale-client retraining. Projection panels, scenarios, and rounds were averaged within seed and were not treated as independent replicates.",
        ]
    )
    (args.out / "RANDOMIZED_COMMON_MODE_MASKING_REPORT.md").write_text(
        "\n".join(report) + "\n", encoding="utf-8"
    )
    print(json.dumps(verdict, indent=2))


if __name__ == "__main__":
    main()
