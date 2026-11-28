#!/usr/bin/env python3
"""Analyze the frozen S29 formal holdout with seed-level inference."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd


BASE = Path(__file__).resolve().parent
FORMAL_SEEDS = list(range(93001, 93011))
SCENARIOS = ["natural_sync", "strong_delayed"]
BETA2_GRID = [0.9, 0.99, 0.999]
TAU_GRID = [1e-8, 1e-4, 1e-3, 1e-2, 1e-1]
ROUNDS = 60
WARMUP = 5
BOOTSTRAP_REPLICATES = 20000
BOOTSTRAP_SEED = 2026080602
NEAR_ISOTROPY_MARGIN = 0.01


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--channel", nargs="+", type=Path,
        default=[BASE / "results/operator_channel_formal"],
    )
    parser.add_argument(
        "--endtoend", nargs="+", type=Path,
        default=[BASE / "results/operator_endtoend_formal"],
    )
    parser.add_argument("--out", type=Path, default=BASE / "results/s29_formal_analysis")
    return parser.parse_args()


def read_many(paths: list[Path], filename: str) -> pd.DataFrame:
    frames = []
    for directory in paths:
        path = directory.resolve() / filename
        if path.exists():
            frames.append(pd.read_csv(path))
    if not frames:
        raise FileNotFoundError(f"No {filename} found under: {paths}")
    return pd.concat(frames, ignore_index=True)


def bootstrap_mean(values: np.ndarray, rng: np.random.Generator) -> dict:
    values = np.asarray(values, dtype=float)
    if len(values) == 0:
        return {
            "n_seeds": 0,
            "mean": None,
            "ci95": [None, None],
            "positive_seeds": 0,
            "negative_seeds": 0,
        }
    draws = rng.integers(0, len(values), size=(BOOTSTRAP_REPLICATES, len(values)))
    means = values[draws].mean(axis=1)
    low, high = np.quantile(means, [0.025, 0.975])
    return {
        "n_seeds": int(len(values)),
        "mean": float(values.mean()),
        "ci95": [float(low), float(high)],
        "positive_seeds": int((values > 0).sum()),
        "negative_seeds": int((values < 0).sum()),
    }


def exact_sign_p(values: np.ndarray) -> float:
    values = np.asarray(values, dtype=float)
    nonzero = values[values != 0]
    n = len(nonzero)
    if n == 0:
        return 1.0
    k = int((nonzero > 0).sum())
    tail = min(k, n - k)
    probability = sum(math.comb(n, i) for i in range(tail + 1)) / (2 ** n)
    return float(min(1.0, 2.0 * probability))


def main() -> int:
    args = parse_args()
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(BOOTSTRAP_SEED)

    channel = read_many(args.channel, "per_round.csv").drop_duplicates(
        ["seed", "scenario", "round", "beta2", "tau"]
    )
    trajectories = read_many(args.endtoend, "trajectories.csv").drop_duplicates(
        ["seed", "scenario", "arm", "beta2", "tau"]
    )
    end_rounds = read_many(args.endtoend, "per_round.csv").drop_duplicates(
        ["seed", "scenario", "arm", "beta2", "tau", "round"]
    )

    expected_channel_rows = len(FORMAL_SEEDS) * len(SCENARIOS) * len(BETA2_GRID) * len(TAU_GRID) * (ROUNDS - WARMUP)
    expected_trajectories = len(FORMAL_SEEDS) * len(SCENARIOS) * (1 + len(BETA2_GRID) * len(TAU_GRID))
    expected_end_rounds = expected_trajectories * ROUNDS
    observed_seeds = sorted(set(channel["seed"].astype(int)) & set(trajectories["seed"].astype(int)))
    completion = {
        "expected_seeds": FORMAL_SEEDS,
        "observed_complete_seed_intersection": observed_seeds,
        "channel_rows": int(len(channel)),
        "expected_channel_rows": expected_channel_rows,
        "endtoend_trajectories": int(len(trajectories)),
        "expected_endtoend_trajectories": expected_trajectories,
        "endtoend_round_rows": int(len(end_rounds)),
        "expected_endtoend_round_rows": expected_end_rounds,
    }
    complete = (
        observed_seeds == FORMAL_SEEDS
        and len(channel) == expected_channel_rows
        and len(trajectories) == expected_trajectories
        and len(end_rounds) == expected_end_rounds
    )
    completion["complete"] = bool(complete)

    channel["violation"] = (
        (channel["condition_predicts_safe"] == 1) & (channel["reversal"] == 1)
    ).astype(int)
    channel_seed = (
        channel.groupby("seed", as_index=False)
        .agg(
            configuration_rounds=("reversal", "size"),
            certified_rounds=("condition_predicts_safe", "sum"),
            violations=("violation", "sum"),
            reversals=("reversal", "sum"),
            reversal_rate=("reversal", "mean"),
        )
    )
    channel_seed.to_csv(out / "channel_seed.csv", index=False)
    channel_summary = {
        "configuration_rounds": int(len(channel)),
        "certified_rounds": int(channel["condition_predicts_safe"].sum()),
        "violations": int(channel["violation"].sum()),
        "total_reversals": int(channel["reversal"].sum()),
        "seeds_with_zero_violations": int((channel_seed["violations"] == 0).sum()),
    }

    plain = trajectories[trajectories["arm"] == "plain"][
        ["seed", "scenario", "final_val_rmse", "final_test_rmse"]
    ].rename(columns={
        "final_val_rmse": "plain_val_rmse",
        "final_test_rmse": "plain_test_rmse",
    })
    fedadam = trajectories[trajectories["arm"] == "fedadam"].merge(
        plain, on=["seed", "scenario"], how="inner", validate="many_to_one"
    )
    fedadam["d_val"] = fedadam["final_val_rmse"] - fedadam["plain_val_rmse"]
    fedadam["d_test"] = fedadam["final_test_rmse"] - fedadam["plain_test_rmse"]
    fedadam.to_csv(out / "deltas_vs_plain.csv", index=False)

    scenario_tau = (
        fedadam.groupby(["seed", "scenario", "tau"], as_index=False)
        .agg(
            d_val=("d_val", "mean"),
            d_test=("d_test", "mean"),
            reversal_rate=("reversal_rate", "mean"),
        )
    )
    seed_tau = (
        scenario_tau.groupby(["seed", "tau"], as_index=False)
        .agg(
            d_val=("d_val", "mean"),
            d_test=("d_test", "mean"),
            reversal_rate=("reversal_rate", "mean"),
        )
    )
    seed_tau.to_csv(out / "seed_tau.csv", index=False)

    dose = []
    for tau in TAU_GRID:
        subset = seed_tau[np.isclose(seed_tau["tau"], tau)]
        val = bootstrap_mean(subset["d_val"].to_numpy(), rng)
        test = bootstrap_mean(subset["d_test"].to_numpy(), rng)
        dose.append({"tau": tau, "validation": val, "test": test})

    extreme = seed_tau[np.isclose(seed_tau["tau"], min(TAU_GRID))].set_index("seed")
    near = seed_tau[np.isclose(seed_tau["tau"], max(TAU_GRID))].set_index("seed")
    paired_seeds = sorted(set(extreme.index) & set(near.index))
    extreme_minus_near_val = (
        extreme.loc[paired_seeds, "d_val"] - near.loc[paired_seeds, "d_val"]
    ).to_numpy()
    extreme_minus_near_test = (
        extreme.loc[paired_seeds, "d_test"] - near.loc[paired_seeds, "d_test"]
    ).to_numpy()
    contrast_val = bootstrap_mean(extreme_minus_near_val, rng)
    contrast_test = bootstrap_mean(extreme_minus_near_test, rng)
    contrast_val["exact_sign_p"] = exact_sign_p(extreme_minus_near_val)
    contrast_test["exact_sign_p"] = exact_sign_p(extreme_minus_near_test)

    seed_trends = []
    for seed, group in seed_tau.groupby("seed"):
        ordered = group.sort_values("tau")
        pearson = ordered[["reversal_rate", "d_val"]].corr().iloc[0, 1]
        spearman = ordered["tau"].rank().corr(ordered["d_val"].rank())
        seed_trends.append({
            "seed": int(seed),
            "reversal_rmse_pearson": None if pd.isna(pearson) else float(pearson),
            "tau_harm_spearman": None if pd.isna(spearman) else float(spearman),
        })
    pd.DataFrame(seed_trends).to_csv(out / "seed_trends.csv", index=False)

    extreme_result = dose[0]["validation"]
    near_result = dose[-1]["validation"]
    formal_rules = {
        "complete_matrix": bool(complete),
        "certificate_zero_violations": channel_summary["violations"] == 0,
        "extreme_anisotropy_harm_ci_positive": extreme_result["ci95"][0] > 0,
        "extreme_anisotropy_positive_in_at_least_8_seeds": extreme_result["positive_seeds"] >= 8,
        "near_isotropy_within_frozen_margin": (
            near_result["ci95"][0] >= -NEAR_ISOTROPY_MARGIN
            and near_result["ci95"][1] <= NEAR_ISOTROPY_MARGIN
        ),
        "extreme_minus_near_ci_positive": contrast_val["ci95"][0] > 0,
    }
    verdict = "PASS" if all(formal_rules.values()) else ("INCOMPLETE" if not complete else "FAIL")
    summary = {
        "verdict": verdict,
        "independent_unit": "seed",
        "bootstrap_replicates": BOOTSTRAP_REPLICATES,
        "bootstrap_seed": BOOTSTRAP_SEED,
        "near_isotropy_abs_margin": NEAR_ISOTROPY_MARGIN,
        "completion": completion,
        "operator_channel": channel_summary,
        "dose_response": dose,
        "extreme_minus_near": {
            "validation": contrast_val,
            "test": contrast_test,
        },
        "formal_rules": formal_rules,
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")

    lines = [
        "# S29 Formal Holdout Report",
        "",
        f"- Verdict: **{verdict}**",
        "- Independent unit: seed",
        f"- Formal seeds: {FORMAL_SEEDS[0]}--{FORMAL_SEEDS[-1]}",
        f"- Operator-channel violations: {channel_summary['violations']}",
        "",
        "## Primary endpoint contrasts",
        "",
        f"- Extreme anisotropy validation delta: {extreme_result['mean']:+.6f} "
        f"[{extreme_result['ci95'][0]:+.6f}, {extreme_result['ci95'][1]:+.6f}]",
        f"- Near-isotropy validation delta: {near_result['mean']:+.6f} "
        f"[{near_result['ci95'][0]:+.6f}, {near_result['ci95'][1]:+.6f}]",
        f"- Extreme minus near: {contrast_val['mean']:+.6f} "
        f"[{contrast_val['ci95'][0]:+.6f}, {contrast_val['ci95'][1]:+.6f}]",
        "",
        "## Frozen rules",
        "",
    ]
    lines.extend(f"- {'PASS' if passed else 'FAIL'}: {name}" for name, passed in formal_rules.items())
    (out / "S29_FORMAL_REPORT.md").write_text("\n".join(lines) + "\n")
    print(json.dumps({"verdict": verdict, "out": str(out)}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
