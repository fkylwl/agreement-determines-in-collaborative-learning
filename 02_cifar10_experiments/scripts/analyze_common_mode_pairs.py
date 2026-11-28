#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def midranks(values: np.ndarray) -> np.ndarray:
    order = np.argsort(values, kind="mergesort")
    ranks = np.empty(len(values), dtype=float)
    position = 0
    while position < len(values):
        end = position + 1
        while end < len(values) and values[order[end]] == values[order[position]]:
            end += 1
        ranks[order[position:end]] = 0.5 * (position + 1 + end)
        position = end
    return ranks


def auc(labels: np.ndarray, scores: np.ndarray) -> float:
    labels = np.asarray(labels, dtype=int)
    scores = np.asarray(scores, dtype=float)
    keep = np.isfinite(scores) & np.isin(labels, [0, 1])
    labels = labels[keep]
    scores = scores[keep]
    positives = int(np.sum(labels == 1))
    negatives = int(np.sum(labels == 0))
    if positives == 0 or negatives == 0:
        return float("nan")
    ranks = midranks(scores)
    rank_sum = float(np.sum(ranks[labels == 1]))
    return (rank_sum - positives * (positives + 1) / 2.0) / (positives * negatives)


def exact_sign_flip_p(effects: np.ndarray) -> float:
    values = np.asarray(effects, dtype=float)
    values = values[np.isfinite(values) & (np.abs(values) > 0.0)]
    n = len(values)
    if n == 0:
        return float("nan")
    observed = abs(float(np.mean(values)))
    if n <= 20:
        exceed = 0
        total = 1 << n
        magnitudes = np.abs(values)
        for mask in range(total):
            signs = np.asarray(
                [1.0 if mask & (1 << index) else -1.0 for index in range(n)]
            )
            exceed += abs(float(np.mean(signs * magnitudes))) >= observed - 1e-15
        return exceed / total
    rng = np.random.default_rng(20260727)
    samples = 200000
    signs = rng.choice([-1.0, 1.0], size=(samples, n))
    null = np.abs(np.mean(signs * np.abs(values), axis=1))
    return float((1 + np.sum(null >= observed)) / (samples + 1))


def bootstrap_seed_mean(
    effects: pd.DataFrame,
    column: str,
    *,
    replicates: int,
    seed: int,
) -> tuple[float, float]:
    seed_values = effects.groupby("seed", sort=True)[column].mean().to_numpy(dtype=float)
    seed_values = seed_values[np.isfinite(seed_values)]
    if len(seed_values) == 0:
        return float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    draws = rng.choice(seed_values, size=(replicates, len(seed_values)), replace=True)
    means = np.mean(draws, axis=1)
    return tuple(float(value) for value in np.quantile(means, [0.025, 0.975]))


def expand_branches(frame: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for pair_id, row in frame.reset_index(drop=True).iterrows():
        plus_loss = float(row["audit_loss_plus"])
        minus_loss = float(row["audit_loss_minus"])
        if math.isclose(plus_loss, minus_loss, rel_tol=0.0, abs_tol=1e-15):
            continue
        plus_better = int(plus_loss < minus_loss)
        common = {
            "pair_id": pair_id,
            "seed": int(row["seed"]),
            "operator": row["operator"],
            "scenario": row["scenario"],
            "dose": float(row["dose"]),
            "coherence_score": float(row["base_transverse_energy"]),
        }
        rows.append({
            **common,
            "branch": "plus",
            "better_audit_branch": plus_better,
            "task_score": float(row["plus_task_transport"]),
        })
        rows.append({
            **common,
            "branch": "minus",
            "better_audit_branch": 1 - plus_better,
            "task_score": float(row["minus_task_transport"]),
        })
    return pd.DataFrame(rows)


def load_pairs(results: list[Path]) -> pd.DataFrame:
    paths = [
        path
        for result in results
        for path in sorted((result / "pairs").glob("*.csv"))
    ]
    if not paths:
        raise FileNotFoundError("No pair CSV files found under the supplied results")
    return pd.concat([pd.read_csv(path) for path in paths], ignore_index=True)


def markdown_table(frame: pd.DataFrame) -> str:
    if frame.empty:
        return "(no rows)"
    columns = [str(column) for column in frame.columns]
    formatted: list[list[str]] = []
    for row in frame.itertuples(index=False, name=None):
        values: list[str] = []
        for value in row:
            if isinstance(value, (float, np.floating)):
                values.append("nan" if not np.isfinite(value) else f"{float(value):.6g}")
            else:
                values.append(str(value))
        formatted.append(values)
    lines = [
        "| " + " | ".join(columns) + " |",
        "| " + " | ".join("---" for _ in columns) + " |",
    ]
    lines.extend("| " + " | ".join(row) + " |" for row in formatted)
    return "\n".join(lines)


def plot_analysis(seed_units: pd.DataFrame, auc_units: pd.DataFrame, integrity: dict[str, Any], out: Path) -> None:
    colors = {"fedavg": "#3B6FB6", "fedprox": "#D4872C", "fedadam": "#2E8B70"}
    operators = [value for value in ("fedavg", "fedprox", "fedadam") if value in set(seed_units["operator"])]
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.35))

    errors = [
        integrity["max_centered_pair_error"],
        integrity["max_pair_mean_separation_error"],
        integrity["max_common_norm_balance_error"],
    ]
    axes[0].bar(range(3), np.maximum(errors, 1e-18), color="#7A8491", width=0.68)
    axes[0].set_yscale("log")
    axes[0].set_xticks(range(3), ["centered", "mean shift", "norm match"], rotation=20)
    axes[0].set_ylabel("maximum absolute error")
    axes[0].set_title("A  Pair integrity", loc="left", fontweight="normal")

    x = np.arange(len(operators), dtype=float)
    for offset, (column, label, marker) in enumerate((
        ("control_contrast", "control probe", "o"),
        ("audit_contrast", "audit probe", "s"),
    )):
        shift = (offset - 0.5) * 0.20
        means = []
        for operator in operators:
            values = seed_units.loc[seed_units["operator"] == operator, column].to_numpy(dtype=float)
            means.append(float(np.mean(values)))
            axes[1].scatter(
                np.full(len(values), x[operators.index(operator)] + shift),
                values,
                s=11,
                marker=marker,
                facecolors="none" if offset else colors[operator],
                edgecolors=colors[operator],
                linewidths=0.7,
                alpha=0.8,
            )
        axes[1].plot(x + shift, means, marker=marker, linewidth=0.9, label=label, color="#20252B")
    axes[1].axhline(0.0, color="#888888", linewidth=0.7, linestyle="--")
    axes[1].set_xticks(x, operators)
    axes[1].set_ylabel(r"$L_+ - L_-$ (lower favors +c)")
    axes[1].set_title("B  Response separation", loc="left", fontweight="normal")
    axes[1].legend(frameon=False, fontsize=6, loc="best")

    width = 0.30
    coherence = [
        float(auc_units.loc[auc_units["operator"] == operator, "coherence_auc"].mean())
        for operator in operators
    ]
    task = [
        float(auc_units.loc[auc_units["operator"] == operator, "task_auc"].mean())
        for operator in operators
    ]
    axes[2].bar(x - width / 2, coherence, width, color="#B8BEC7", label="centered geometry")
    axes[2].bar(x + width / 2, task, width, color=[colors[value] for value in operators], label="task-sensitive score")
    axes[2].axhline(0.5, color="#666666", linewidth=0.7, linestyle="--")
    axes[2].set_ylim(0.0, 1.0)
    axes[2].set_xticks(x, operators)
    axes[2].set_ylabel("paired audit AUC")
    axes[2].set_title("C  Task signal restores prediction", loc="left", fontweight="normal")
    axes[2].legend(frameon=False, fontsize=6, loc="lower right")

    for axis in axes:
        axis.spines["top"].set_visible(False)
        axis.spines["right"].set_visible(False)
        axis.tick_params(labelsize=6.5)
        axis.title.set_fontsize(8)
        axis.xaxis.label.set_size(7)
        axis.yaxis.label.set_size(7)
    fig.tight_layout(w_pad=1.6)
    fig.savefig(out / "common_mode_mechanism.png", dpi=400, bbox_inches="tight")
    fig.savefig(out / "common_mode_mechanism.pdf", bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--result", type=Path, nargs="+", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--bootstrap-replicates", type=int, default=10000)
    parser.add_argument("--bootstrap-seed", type=int, default=20260727)
    parser.add_argument("--integrity-atol", type=float, default=2e-6)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    pairs = load_pairs(args.result)
    pair_key = ["dataset", "operator", "scenario", "seed", "round", "dose"]
    duplicates = pairs.duplicated(pair_key, keep=False)
    if duplicates.any():
        raise ValueError(
            "Duplicate paired events detected across result parts: "
            f"{pairs.loc[duplicates, pair_key].head().to_dict(orient='records')}"
        )
    pairs["audit_benefit_gap"] = pairs["audit_loss_base"] - pairs["audit_loss_plus"]
    pairs["audit_harm_gap"] = pairs["audit_loss_minus"] - pairs["audit_loss_base"]
    positive_gap = (pairs["audit_benefit_gap"] > 0.0) & (pairs["audit_harm_gap"] > 0.0)
    regret_denominator = pairs["audit_benefit_gap"] + pairs["audit_harm_gap"]
    pairs["audit_binary_minimax_regret"] = np.where(
        positive_gap & (regret_denominator > 0.0),
        pairs["audit_benefit_gap"] * pairs["audit_harm_gap"] / regret_denominator,
        np.nan,
    )
    branches = expand_branches(pairs)
    integrity = {
        "pairs": int(len(pairs)),
        "max_centered_pair_error": float(pairs["centered_pair_max_abs_error"].max()),
        "max_pair_mean_separation_error": float(pairs["pair_mean_separation_error"].max()),
        "max_common_norm_balance_error": float(pairs["common_norm_balance_error"].max()),
        "max_relative_centered_pair_error": float(pairs["relative_centered_pair_error"].max()),
        "strict_audit_ordering_events": int(positive_gap.sum()),
    }
    integrity["pass"] = bool(
        integrity["max_centered_pair_error"] <= args.integrity_atol
        and integrity["max_pair_mean_separation_error"] <= args.integrity_atol
        and integrity["max_common_norm_balance_error"] <= args.integrity_atol
    )

    seed_units = (
        pairs.groupby(["operator", "scenario", "dose", "seed"], as_index=False)
        .agg(
            pair_events=("round", "size"),
            control_contrast=("control_plus_minus_contrast", "mean"),
            audit_contrast=("audit_plus_minus_contrast", "mean"),
            control_plus_better_fraction=("control_plus_minus_contrast", lambda values: float(np.mean(np.asarray(values) < 0.0))),
            audit_plus_better_fraction=("audit_plus_minus_contrast", lambda values: float(np.mean(np.asarray(values) < 0.0))),
            control_sign_reversal_fraction=("control_sign_reversal", "mean"),
            audit_sign_reversal_fraction=("audit_sign_reversal", "mean"),
            task_transport_contrast=("task_transport_contrast", "mean"),
            audit_benefit_gap=("audit_benefit_gap", "mean"),
            audit_harm_gap=("audit_harm_gap", "mean"),
            audit_binary_minimax_regret=("audit_binary_minimax_regret", "mean"),
        )
    )

    auc_rows: list[dict[str, Any]] = []
    for keys, frame in branches.groupby(["operator", "scenario", "dose", "seed"], sort=True):
        operator, scenario, dose, seed = keys
        auc_rows.append({
            "operator": operator,
            "scenario": scenario,
            "dose": float(dose),
            "seed": int(seed),
            "branches": len(frame),
            "coherence_auc": auc(
                frame["better_audit_branch"].to_numpy(),
                frame["coherence_score"].to_numpy(),
            ),
            "task_auc": auc(
                frame["better_audit_branch"].to_numpy(),
                frame["task_score"].to_numpy(),
            ),
        })
    auc_units = pd.DataFrame(auc_rows)

    inference_rows: list[dict[str, Any]] = []
    for (operator, dose), frame in seed_units.groupby(["operator", "dose"], sort=True):
        collapsed = frame.groupby("seed", as_index=False).agg(
            control_contrast=("control_contrast", "mean"),
            audit_contrast=("audit_contrast", "mean"),
            task_transport_contrast=("task_transport_contrast", "mean"),
            audit_benefit_gap=("audit_benefit_gap", "mean"),
            audit_harm_gap=("audit_harm_gap", "mean"),
            audit_binary_minimax_regret=("audit_binary_minimax_regret", "mean"),
        )
        control_ci = bootstrap_seed_mean(
            collapsed, "control_contrast",
            replicates=args.bootstrap_replicates,
            seed=args.bootstrap_seed,
        )
        audit_ci = bootstrap_seed_mean(
            collapsed, "audit_contrast",
            replicates=args.bootstrap_replicates,
            seed=args.bootstrap_seed + 1,
        )
        regret_ci = bootstrap_seed_mean(
            collapsed, "audit_binary_minimax_regret",
            replicates=args.bootstrap_replicates,
            seed=args.bootstrap_seed + 2,
        )
        inference_rows.append({
            "operator": operator,
            "dose": float(dose),
            "independent_seeds": len(collapsed),
            "control_contrast_mean": float(collapsed["control_contrast"].mean()),
            "control_contrast_ci_low": control_ci[0],
            "control_contrast_ci_high": control_ci[1],
            "control_sign_flip_p": exact_sign_flip_p(collapsed["control_contrast"].to_numpy()),
            "audit_contrast_mean": float(collapsed["audit_contrast"].mean()),
            "audit_contrast_ci_low": audit_ci[0],
            "audit_contrast_ci_high": audit_ci[1],
            "audit_sign_flip_p": exact_sign_flip_p(collapsed["audit_contrast"].to_numpy()),
            "task_transport_contrast_mean": float(collapsed["task_transport_contrast"].mean()),
            "audit_benefit_gap_mean": float(collapsed["audit_benefit_gap"].mean()),
            "audit_harm_gap_mean": float(collapsed["audit_harm_gap"].mean()),
            "audit_binary_minimax_regret_mean": float(
                collapsed["audit_binary_minimax_regret"].mean()
            ),
            "audit_binary_minimax_regret_ci_low": regret_ci[0],
            "audit_binary_minimax_regret_ci_high": regret_ci[1],
            "audit_binary_minimax_regret_positive_seeds": int(
                (collapsed["audit_binary_minimax_regret"] > 0.0).sum()
            ),
            "coherence_auc_mean": float(
                auc_units.loc[
                    (auc_units["operator"] == operator) & (auc_units["dose"] == dose),
                    "coherence_auc",
                ].mean()
            ),
            "task_auc_mean": float(
                auc_units.loc[
                    (auc_units["operator"] == operator) & (auc_units["dose"] == dose),
                    "task_auc",
                ].mean()
            ),
        })
    inference = pd.DataFrame(inference_rows)
    regret_units = (
        seed_units.groupby(["operator", "seed"], as_index=False)
        .agg(
            audit_benefit_gap=("audit_benefit_gap", "mean"),
            audit_harm_gap=("audit_harm_gap", "mean"),
            audit_binary_minimax_regret=("audit_binary_minimax_regret", "mean"),
        )
    )

    pairs.to_csv(args.out / "paired_events.csv", index=False)
    branches.to_csv(args.out / "paired_branches.csv", index=False)
    seed_units.to_csv(args.out / "seed_scenario_units.csv", index=False)
    auc_units.to_csv(args.out / "seed_level_auc.csv", index=False)
    regret_units.to_csv(args.out / "seed_operator_regret.csv", index=False)
    inference.to_csv(args.out / "operator_dose_inference.csv", index=False)
    (args.out / "integrity.json").write_text(
        json.dumps(integrity, indent=2) + "\n", encoding="utf-8"
    )
    plot_analysis(seed_units, auc_units, integrity, args.out)

    lines = [
        "# Paired common-mode perturbation analysis",
        "",
        f"- Paired events: {len(pairs)}",
        f"- Independent seeds: {pairs['seed'].nunique()}",
        f"- Exact centered-geometry integrity: {'PASS' if integrity['pass'] else 'FAIL'}",
        f"- Maximum centered pair error: {integrity['max_centered_pair_error']:.3e}",
        f"- Strict audit ordering events: {integrity['strict_audit_ordering_events']}/{len(pairs)}",
        "",
        "The deterministic claim is observational equivalence under weighted centering. "
        "Control-probe separation and disjoint audit transfer are empirical claims and are "
        "reported at the seed level; round-level p-values are intentionally omitted. The "
        "binary minimax regret treats applying versus rejecting the candidate step as the "
        "only two actions and uses positive audit gaps L0-L+ and L--L0.",
        "",
        "## Operator-level results",
        "",
        markdown_table(inference),
        "",
    ]
    (args.out / "COMMON_MODE_REPORT.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines[:9]))


if __name__ == "__main__":
    main()
