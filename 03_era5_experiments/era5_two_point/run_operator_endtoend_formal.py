#!/usr/bin/env python3
"""Run the frozen S29 end-to-end operator sweep on fresh formal seeds."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

import operator_endtoend_experiment as experiment


BASE = Path(__file__).resolve().parent
FORMAL_SEEDS = list(range(93001, 93011))
DEFAULT_OUT = BASE / "results/operator_endtoend_formal"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--seeds", nargs="+", type=int, default=FORMAL_SEEDS)
    parser.add_argument("--smoke", action="store_true")
    return parser.parse_args()


def arm_key(arm: str, beta2, tau) -> tuple[str, float | None, float | None]:
    if arm == "plain":
        return ("plain", None, None)
    return ("fedadam", float(beta2), float(tau))


def row_key(row: pd.Series) -> tuple[int, str, str, float | None, float | None]:
    beta2 = None if pd.isna(row.get("beta2")) else float(row["beta2"])
    tau = None if pd.isna(row.get("tau")) else float(row["tau"])
    return (int(row["seed"]), str(row["scenario"]), str(row["arm"]), beta2, tau)


def write_outputs(trajectories: list[dict], rounds: list[dict], out: Path) -> None:
    trajectory_frame = pd.DataFrame(trajectories).sort_values(
        ["seed", "scenario", "arm", "beta2", "tau"], na_position="first"
    )
    round_frame = pd.DataFrame(rounds).sort_values(
        ["seed", "scenario", "arm", "beta2", "tau", "round"],
        na_position="first",
    )
    trajectory_frame.to_csv(out / "trajectories.csv", index=False)
    round_frame.to_csv(out / "per_round.csv", index=False)


def main() -> int:
    args = parse_args()
    seeds = list(dict.fromkeys(args.seeds))
    scenarios = list(experiment.SCENARIOS)
    arms = [("plain", None)] + [
        ("fedadam", (beta2, tau))
        for beta2 in experiment.BETA2_GRID
        for tau in experiment.TAU_GRID
    ]
    out = args.out.resolve()
    if args.smoke:
        seeds = seeds[:1]
        scenarios = scenarios[:1]
        arms = [
            ("plain", None),
            ("fedadam", (0.99, 1e-8)),
            ("fedadam", (0.99, 1e-1)),
        ]
        experiment.ROUNDS = 8
        experiment.WARMUP = 2
        if args.out == DEFAULT_OUT:
            out = BASE / "results/s29_formal_smoke/operator_endtoend"

    config = experiment.load_frozen_observer_config(experiment.OBSERVER_CONFIG)
    config["training"]["device"] = args.device
    data = experiment.load_data_from_config(config)
    out.mkdir(parents=True, exist_ok=True)

    trajectories_path = out / "trajectories.csv"
    rounds_path = out / "per_round.csv"
    trajectory_frame = pd.read_csv(trajectories_path) if trajectories_path.exists() else pd.DataFrame()
    round_frame = pd.read_csv(rounds_path) if rounds_path.exists() else pd.DataFrame()
    trajectories = trajectory_frame.to_dict(orient="records") if not trajectory_frame.empty else []
    rounds = round_frame.to_dict(orient="records") if not round_frame.empty else []
    completed = {row_key(row) for _, row in trajectory_frame.iterrows()}

    jobs = [(seed, scenario, arm) for seed in seeds for scenario in scenarios for arm in arms]
    for index, (seed, scenario, arm) in enumerate(jobs, 1):
        kind, params = arm
        beta2, tau = params if params is not None else (None, None)
        key = (seed, scenario["name"], *arm_key(kind, beta2, tau))
        if key in completed:
            experiment.log(f"SKIP [{index}/{len(jobs)}] seed={seed} {scenario['name']} {kind}")
            continue
        tag = kind if params is None else f"fedadam_b{beta2}_t{tau:g}"
        experiment.log(f"RUN  [{index}/{len(jobs)}] seed={seed} {scenario['name']} {tag}")
        job_rounds: list[dict] = []
        summary = experiment.run_trajectory(seed, scenario, arm, config, data, job_rounds)
        trajectories.append(summary)
        rounds.extend(job_rounds)
        write_outputs(trajectories, rounds, out)
        completed.add(key)
        experiment.log(
            f"DONE [{index}/{len(jobs)}] seed={seed} {scenario['name']} {tag} "
            f"rev={summary['reversal_rate']:.3f} val={summary['final_val_rmse']:.4f}"
        )

    metadata = {
        "formal_seeds": seeds,
        "scenarios": scenarios,
        "beta2_grid": experiment.BETA2_GRID,
        "tau_grid": experiment.TAU_GRID,
        "rounds": experiment.ROUNDS,
        "warmup": experiment.WARMUP,
        "arms_per_seed_scenario": len(arms),
        "jobs": len(jobs),
        "device": args.device,
        "smoke": bool(args.smoke),
    }
    (out / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
