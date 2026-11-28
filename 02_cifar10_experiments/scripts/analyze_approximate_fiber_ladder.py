#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def bootstrap_interval(values: np.ndarray, *, replicates: int, seed: int) -> tuple[float, float]:
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    if len(values) == 0:
        return float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    draws = rng.choice(values, size=(replicates, len(values)), replace=True).mean(axis=1)
    return tuple(float(value) for value in np.quantile(draws, [0.025, 0.975]))


def load_rows(results: list[Path]) -> pd.DataFrame:
    paths = [
        path
        for result in results
        for path in sorted((result / "approximate_fiber").glob("*.csv"))
    ]
    if not paths:
        raise FileNotFoundError("No approximate_fiber CSV files found")
    return pd.concat([pd.read_csv(path) for path in paths], ignore_index=True)


def expected_design(results: list[Path]) -> tuple[pd.DataFrame, int] | None:
    """Recover the frozen job matrix and expected rows per job from metadata."""
    metadata_paths = [path / "metadata.json" for path in results if (path / "metadata.json").exists()]
    if not metadata_paths:
        return None
    payload = json.loads(metadata_paths[0].read_text(encoding="utf-8"))
    config = payload["config"]
    experiment = config["experiment"]
    common = config["common_mode"]
    ladder = config["approximate_fiber"]
    event_rounds = list(range(
        int(common["first_round"]),
        int(common["last_round"]) + 1,
        int(common["interval"]),
    ))
    jobs = pd.DataFrame([
        {"operator": operator, "scenario": scenario["name"], "seed": int(seed)}
        for operator in experiment["operators"]
        for scenario in experiment["scenarios"]
        for seed in experiment["seeds"]
    ])
    rows_per_job = (
        len(event_rounds)
        * len(ladder["residual_levels"])
        * len(ladder["noise_scales"])
    )
    return jobs, rows_per_job


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--result", type=Path, nargs="+", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--bootstrap-replicates", type=int, default=20000)
    parser.add_argument("--bootstrap-seed", type=int, default=2026081201)
    parser.add_argument("--integrity-atol", type=float, default=2e-6)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    rows = load_rows(args.result)
    key = [
        "dataset", "operator", "scenario", "seed", "round", "dose",
        "residual_level", "observer_noise_relative",
    ]
    if rows.duplicated(key).any():
        raise ValueError("Duplicate approximate-fiber events detected")

    design = expected_design(args.result)
    observed_jobs = (
        rows.groupby(["operator", "scenario", "seed"], as_index=False)
        .size()
        .rename(columns={"size": "observed_rows"})
    )
    missing_jobs = pd.DataFrame(columns=["operator", "scenario", "seed", "observed_rows"])
    expected_rows = None
    expected_jobs = None
    rows_per_job = None
    design_complete = True
    if design is not None:
        expected_matrix, rows_per_job = design
        expected_jobs = int(len(expected_matrix))
        expected_rows = int(expected_jobs * rows_per_job)
        coverage = expected_matrix.merge(
            observed_jobs, on=["operator", "scenario", "seed"], how="left"
        )
        coverage["observed_rows"] = coverage["observed_rows"].fillna(0).astype(int)
        missing_jobs = coverage[coverage["observed_rows"] != rows_per_job].copy()
        design_complete = bool(missing_jobs.empty and len(rows) == expected_rows)
        coverage.to_csv(args.out / "job_coverage.csv", index=False)
        missing_jobs.to_csv(args.out / "missing_or_incomplete_jobs.csv", index=False)

    event_integrity = {
        "events": int(len(rows)),
        "seeds": int(rows["seed"].nunique()),
        "operators": sorted(rows["operator"].unique().tolist()),
        "observed_jobs": int(len(observed_jobs)),
        "expected_jobs": expected_jobs,
        "rows_per_job": rows_per_job,
        "expected_events": expected_rows,
        "missing_or_incomplete_jobs": int(len(missing_jobs)),
        "design_complete": design_complete,
        "max_pair_mean_separation_error": float(rows["pair_mean_separation_error"].max()),
        "max_plus_step_deviation_from_exact": float(rows["plus_step_deviation_from_exact"].max()),
        "max_minus_step_deviation_from_exact": float(rows["minus_step_deviation_from_exact"].max()),
        "all_finite": bool(np.isfinite(rows.select_dtypes(include=[np.number])).all().all()),
    }
    event_integrity["passed"] = bool(
        design_complete
        and event_integrity["all_finite"]
        and event_integrity["max_pair_mean_separation_error"] <= args.integrity_atol
        and event_integrity["max_plus_step_deviation_from_exact"] <= args.integrity_atol
        and event_integrity["max_minus_step_deviation_from_exact"] <= args.integrity_atol
    )

    seed_units = (
        rows.groupby(
            ["operator", "seed", "residual_level", "observer_noise_relative"],
            as_index=False,
        )
        .agg(
            visible_relative=("measured_relative_fiber_residual", "mean"),
            hidden_task_separation=("hidden_post_operator_task_separation", "mean"),
            transmission_ratio=("hidden_to_visible_transmission_ratio", "mean"),
            empirical_auc=("empirical_noisy_pair_auc", "mean"),
            theoretical_auc=("theoretical_noisy_pair_auc", "mean"),
            theoretical_error=("theoretical_single_state_error", "mean"),
            events=("round", "size"),
        )
    )
    summaries: list[dict[str, float | int | str]] = []
    for keys, frame in seed_units.groupby(
        ["operator", "residual_level", "observer_noise_relative"], sort=True
    ):
        operator, residual, noise = keys
        ci = bootstrap_interval(
            frame["empirical_auc"].to_numpy(),
            replicates=args.bootstrap_replicates,
            seed=args.bootstrap_seed + len(summaries),
        )
        summaries.append({
            "operator": str(operator),
            "residual_level": float(residual),
            "observer_noise_relative": float(noise),
            "seeds": int(frame["seed"].nunique()),
            "visible_relative_mean": float(frame["visible_relative"].mean()),
            "hidden_task_separation_mean": float(frame["hidden_task_separation"].mean()),
            "transmission_ratio_mean": float(frame["transmission_ratio"].mean()),
            "empirical_auc_mean": float(frame["empirical_auc"].mean()),
            "empirical_auc_ci_low": ci[0],
            "empirical_auc_ci_high": ci[1],
            "theoretical_auc_mean": float(frame["theoretical_auc"].mean()),
            "auc_theory_absolute_error": float(
                np.mean(np.abs(frame["empirical_auc"] - frame["theoretical_auc"]))
            ),
            "theoretical_error_mean": float(frame["theoretical_error"].mean()),
        })
    summary = pd.DataFrame(summaries)

    monotonic_rows: list[dict[str, object]] = []
    for keys, frame in seed_units.groupby(["operator", "seed", "observer_noise_relative"]):
        ordered = frame.sort_values("residual_level")
        auc_values = ordered["empirical_auc"].to_numpy(dtype=float)
        monotonic_rows.append({
            "operator": keys[0],
            "seed": int(keys[1]),
            "observer_noise_relative": float(keys[2]),
            "nondecreasing_empirical_auc": int(np.all(np.diff(auc_values) >= -0.03)),
        })
    monotonic = pd.DataFrame(monotonic_rows)

    curve_absolute_error = np.abs(
        seed_units["empirical_auc"] - seed_units["theoretical_auc"]
    )
    positive_residual = seed_units["residual_level"] > 0.0
    hidden_constancy = (
        seed_units.groupby(["operator", "seed", "observer_noise_relative"])[
            "hidden_task_separation"
        ]
        .agg(lambda values: (values.max() - values.min()) / (abs(values.mean()) + 1e-12))
    )
    calibration = {
        "monotonic_seed_operator_noise_units": int(
            monotonic["nondecreasing_empirical_auc"].sum()
        ),
        "total_seed_operator_noise_units": int(len(monotonic)),
        "mean_seed_unit_auc_absolute_error": float(curve_absolute_error.mean()),
        "max_seed_unit_auc_absolute_error": float(curve_absolute_error.max()),
        "max_summary_cell_auc_absolute_error": float(
            summary["auc_theory_absolute_error"].max()
        ),
        "max_hidden_task_separation_relative_range": float(hidden_constancy.max()),
        "zero_residual_empirical_auc_mean": float(
            seed_units.loc[~positive_residual, "empirical_auc"].mean()
        ),
    }

    seed_units.to_csv(args.out / "seed_units.csv", index=False)
    summary.to_csv(args.out / "ladder_summary.csv", index=False)
    monotonic.to_csv(args.out / "monotonicity.csv", index=False)
    with (args.out / "integrity.json").open("w", encoding="utf-8") as handle:
        json.dump(event_integrity, handle, indent=2)
    with (args.out / "calibration.json").open("w", encoding="utf-8") as handle:
        json.dump(calibration, handle, indent=2)

    colors = {"fedavg": "#2474A6", "fedprox": "#D97706", "fedadam": "#1C8C68"}
    operators = [name for name in ("fedavg", "fedprox", "fedadam") if name in set(summary["operator"])]
    noises = sorted(summary["observer_noise_relative"].unique())
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.35))
    selected_noise = 0.1 if 0.1 in noises else noises[len(noises) // 2]

    # The normalized Gaussian observer curve is operator-invariant, and the
    # Monte Carlo panels are deliberately matched across operators. Plot it
    # once rather than presenting overlapping traces as independent evidence.
    observer_frame = (
        summary[summary["observer_noise_relative"] == selected_noise]
        .groupby("residual_level", as_index=False)
        .agg(
            visible_relative_mean=("visible_relative_mean", "mean"),
            empirical_auc_mean=("empirical_auc_mean", "mean"),
            theoretical_auc_mean=("theoretical_auc_mean", "mean"),
        )
        .sort_values("visible_relative_mean")
    )
    axes[0].plot(
        observer_frame["visible_relative_mean"],
        observer_frame["empirical_auc_mean"],
        marker="o", color="#222222", label="simulation",
    )
    axes[0].plot(
        observer_frame["visible_relative_mean"],
        observer_frame["theoretical_auc_mean"],
        linestyle="--", linewidth=1.1, color="#888888", label="Gaussian curve",
    )
    for operator in operators:
        frame = summary[
            (summary["operator"] == operator)
            & (summary["observer_noise_relative"] == selected_noise)
        ].sort_values("visible_relative_mean")
        axes[1].plot(
            frame["visible_relative_mean"], frame["hidden_task_separation_mean"],
            marker="o", color=colors[operator], label=operator,
        )
        positive = frame[frame["residual_level"] > 0]
        axes[2].plot(
            positive["visible_relative_mean"], positive["transmission_ratio_mean"],
            marker="o", color=colors[operator], label=operator,
        )
    axes[0].axhline(0.5, color="#777777", linewidth=0.7, linestyle=":")
    axes[0].set_title("A  Visibility follows residual", loc="left")
    axes[0].set_xlabel("relative transverse separation")
    axes[0].set_ylabel("pair discrimination AUC")
    axes[0].legend(frameon=False, fontsize=6)
    axes[1].set_title("B  Task action is held fixed", loc="left")
    axes[1].set_xlabel("relative transverse separation")
    axes[1].set_ylabel("post-operator task separation")
    axes[2].set_title("C  Hidden-to-visible ratio", loc="left")
    axes[2].set_xlabel("relative transverse separation")
    axes[2].set_ylabel("task separation / visible residual")
    axes[2].set_yscale("log")
    for axis in axes:
        axis.spines[["top", "right"]].set_visible(False)
        axis.tick_params(labelsize=6.5)
        axis.title.set_fontsize(8)
        axis.xaxis.label.set_size(7)
        axis.yaxis.label.set_size(7)
    fig.tight_layout(w_pad=1.4)
    fig.savefig(args.out / "approximate_fiber_ladder.pdf", bbox_inches="tight")
    fig.savefig(args.out / "approximate_fiber_ladder.png", dpi=400, bbox_inches="tight")
    plt.close(fig)

    report = [
        "# Approximate-Fiber Residual Ladder Report",
        "",
        f"- Frozen design integrity: **{'PASS' if event_integrity['passed'] else 'INCOMPLETE_OR_FAIL'}**",
        f"- Numerical integrity: **{'PASS' if event_integrity['all_finite'] else 'FAIL'}**",
        f"- Events: {event_integrity['events']}",
        f"- Jobs: {event_integrity['observed_jobs']} / {event_integrity['expected_jobs']}",
        f"- Missing or incomplete jobs: {event_integrity['missing_or_incomplete_jobs']}",
        f"- Independent seeds: {event_integrity['seeds']}",
        f"- Operators: {', '.join(event_integrity['operators'])}",
        (
            "- Nondecreasing seed x operator x noise curves: "
            f"{calibration['monotonic_seed_operator_noise_units']} / "
            f"{calibration['total_seed_operator_noise_units']}"
        ),
        (
            "- Mean absolute AUC error from the declared Gaussian curve: "
            f"{calibration['mean_seed_unit_auc_absolute_error']:.6f}"
        ),
        (
            "- Maximum relative range of hidden task separation across residual levels: "
            f"{calibration['max_hidden_task_separation_relative_range']:.3e}"
        ),
        "",
        "The ladder keeps the common displacement and post-operator task action fixed while adding a weighted-mean-zero transverse residual. The dashed curve is the Gaussian observer prediction and is not fitted to task outcomes. Observer-noise draws are matched across operators, so the shared visibility curve is shown once; the operator panels test preservation of the hidden action separation.",
        "",
        (
            "Formal interpretation: the complete experiment quantifies how approximate-fiber departure restores "
            "observability under a declared noise model. It does not claim a minimax bound for arbitrary noiseless "
            "or discontinuous observers."
            if event_integrity["passed"]
            else "The frozen job matrix is incomplete. All summaries are interim and must not be used as formal evidence."
        ),
    ]
    (args.out / "APPROXIMATE_FIBER_LADDER_REPORT.md").write_text(
        "\n".join(report) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
