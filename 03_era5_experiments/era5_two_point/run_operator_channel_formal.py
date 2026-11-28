#!/usr/bin/env python3
"""Run the frozen S29 operator-channel experiment on fresh formal seeds."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

import operator_channel_experiment as experiment


BASE = Path(__file__).resolve().parent
FORMAL_SEEDS = list(range(93001, 93011))
DEFAULT_OUT = BASE / "results/operator_channel_formal"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--seeds", nargs="+", type=int, default=FORMAL_SEEDS)
    parser.add_argument("--smoke", action="store_true")
    return parser.parse_args()


def write_outputs(frame: pd.DataFrame, out: Path) -> None:
    frame = frame.sort_values(
        ["seed", "scenario", "round", "beta2", "tau"]
    ).reset_index(drop=True)
    frame.to_csv(out / "per_round.csv", index=False)

    grid = (
        frame.groupby(["beta2", "tau"])
        .agg(
            reversal_rate=("reversal", "mean"),
            median_kappa=("kappa", "median"),
            rounds=("reversal", "size"),
        )
        .reset_index()
        .sort_values(["beta2", "tau"])
    )
    grid.to_csv(out / "grid.csv", index=False)

    violations = frame[
        (frame["condition_predicts_safe"] == 1) & (frame["reversal"] == 1)
    ]
    distinct_rounds = frame.drop_duplicates(["seed", "scenario", "round"])
    summary = {
        "status": "complete",
        "seeds": sorted(frame["seed"].unique().astype(int).tolist()),
        "scenarios": sorted(frame["scenario"].unique().tolist()),
        "trajectories": int(frame.groupby(["seed", "scenario"]).ngroups),
        "configuration_rounds": int(len(frame)),
        "independent_unit": "seed",
        "r_distribution": {
            "median": float(distinct_rounds["r"].median()),
            "q10": float(distinct_rounds["r"].quantile(0.1)),
            "q90": float(distinct_rounds["r"].quantile(0.9)),
        },
        "sufficient_condition_check": {
            "rounds_predicted_safe": int(frame["condition_predicts_safe"].sum()),
            "violations": int(len(violations)),
        },
        "total_reversals": int(frame["reversal"].sum()),
        "reversals_from_task_positive_mean": int(
            ((frame["reversal"] == 1) & (frame["mean_task_positive"] == 1)).sum()
        ),
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")


def main() -> int:
    args = parse_args()
    seeds = list(dict.fromkeys(args.seeds))
    scenarios = list(experiment.SCENARIOS)
    out = args.out.resolve()
    if args.smoke:
        seeds = seeds[:1]
        scenarios = scenarios[:1]
        experiment.ROUNDS = 8
        experiment.WARMUP = 2
        if args.out == DEFAULT_OUT:
            out = BASE / "results/s29_formal_smoke/operator_channel"

    config = experiment.load_frozen_observer_config(experiment.OBSERVER_CONFIG)
    config["training"]["device"] = args.device
    data = experiment.load_data_from_config(config)
    out.mkdir(parents=True, exist_ok=True)

    existing_path = out / "per_round.csv"
    existing = pd.read_csv(existing_path) if existing_path.exists() else pd.DataFrame()
    completed = set()
    if not existing.empty:
        completed = set(
            zip(existing["seed"].astype(int), existing["scenario"].astype(str))
        )
    rows = existing.to_dict(orient="records") if not existing.empty else []

    jobs = [(seed, scenario) for seed in seeds for scenario in scenarios]
    for index, (seed, scenario) in enumerate(jobs, 1):
        key = (seed, scenario["name"])
        if key in completed:
            experiment.log(f"SKIP [{index}/{len(jobs)}] seed={seed} scenario={scenario['name']}")
            continue
        experiment.log(f"RUN  [{index}/{len(jobs)}] seed={seed} scenario={scenario['name']}")
        experiment.run(seed, scenario, config, data, rows)
        frame = pd.DataFrame(rows)
        write_outputs(frame, out)
        completed.add(key)
        experiment.log(f"DONE [{index}/{len(jobs)}] seed={seed} scenario={scenario['name']}")

    metadata = {
        "formal_seeds": seeds,
        "scenarios": scenarios,
        "beta2_grid": experiment.BETA2_GRID,
        "tau_grid": experiment.TAU_GRID,
        "rounds": experiment.ROUNDS,
        "warmup": experiment.WARMUP,
        "device": args.device,
        "smoke": bool(args.smoke),
    }
    (out / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
