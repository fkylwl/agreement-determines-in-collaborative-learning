#!/usr/bin/env python3
from __future__ import annotations

import argparse
import concurrent.futures as futures
from datetime import datetime, timezone
import json
import multiprocessing as mp
from pathlib import Path
import shutil
import sys
from typing import Any

import pandas as pd
import yaml


PACKAGE_ROOT = Path(__file__).resolve().parents[1]
if str(PACKAGE_ROOT) not in sys.path:
    sys.path.insert(0, str(PACKAGE_ROOT))

from l96enkf import HealthJobSpec, evaluate_health_summary, run_filter_health_job  # noqa: E402


def log(message: str) -> None:
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    print(f"[{timestamp}] {message}", flush=True)


def load_config(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def health_name(spec: HealthJobSpec) -> str:
    inflation = f"{spec.inflation:.6g}".replace(".", "p")
    radius = f"{spec.localization_radius:.6g}".replace(".", "p")
    return f"seed{spec.seed}_{spec.scenario}_inf{inflation}_loc{radius}.csv"


def summary_key(
    seed: int,
    scenario: str,
    inflation: float,
    localization_radius: float,
) -> tuple[int, str, float, float]:
    return int(seed), str(scenario), float(inflation), float(localization_radius)


def write_frame_atomic(path: Path, frame: pd.DataFrame) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    frame.to_csv(temporary, index=False)
    temporary.replace(path)


def trace_is_complete(path: Path, expected_rows: int) -> bool:
    if not path.exists():
        return False
    try:
        frame = pd.read_csv(path, usecols=["cycle"])
    except Exception:
        return False
    return len(frame) == expected_rows and not frame.duplicated(["cycle"]).any()


def run_one(config: dict[str, Any], spec: HealthJobSpec):
    return run_filter_health_job(config, spec)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--clean-output", action="store_true")
    args = parser.parse_args()

    config = load_config(args.config)
    if str(config.get("protocol", {}).get("stage")) != "filter_health_development":
        parser.error("The health runner requires a filter_health_development config")

    if args.clean_output and args.out.exists():
        shutil.rmtree(args.out)
    health_dir = args.out / "health"
    health_dir.mkdir(parents=True, exist_ok=True)

    seeds = [int(value) for value in config["experiment"]["seeds"]]
    scenarios = [str(value) for value in config["experiment"]["scenarios"]]
    inflations = [float(value) for value in config["health_grid"]["inflations"]]
    radii = [float(value) for value in config["health_grid"]["localization_radii"]]
    jobs = [
        HealthJobSpec(seed, scenario, inflation, radius)
        for seed in seeds
        for scenario in scenarios
        for inflation in inflations
        for radius in radii
    ]

    metadata = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "config_path": str(args.config.resolve()),
        "config": config,
        "effective_seeds": seeds,
        "effective_scenarios": scenarios,
        "effective_inflations": inflations,
        "effective_localization_radii": radii,
        "resume": bool(args.resume),
    }
    (args.out / "metadata.json").write_text(
        json.dumps(metadata, indent=2, default=str) + "\n", encoding="utf-8"
    )

    summary_path = args.out / "summary.csv"
    existing: dict[tuple[int, str, float, float], dict[str, Any]] = {}
    summaries: list[dict[str, Any]] = []
    if args.resume and summary_path.exists():
        for row in pd.read_csv(summary_path).to_dict(orient="records"):
            existing[
                summary_key(
                    row["seed"],
                    row["scenario"],
                    row["inflation"],
                    row["localization_radius"],
                )
            ] = row

    expected_rows = int(config["system"]["measured_cycles"])
    pending: list[HealthJobSpec] = []
    for job in jobs:
        key = summary_key(job.seed, job.scenario, job.inflation, job.localization_radius)
        if (
            args.resume
            and key in existing
            and trace_is_complete(health_dir / health_name(job), expected_rows)
        ):
            summaries.append(existing[key])
        else:
            pending.append(job)

    workers = max(1, int(args.workers))
    completed = len(summaries)
    log(f"Running {len(pending)} pending health jobs out of {len(jobs)} with workers={workers}")

    def consume(
        job: HealthJobSpec,
        result: tuple[dict[str, Any], list[dict[str, Any]]],
    ) -> None:
        nonlocal completed
        summary, trace = result
        checks = evaluate_health_summary(summary, config["health"])
        summary.update({key: int(value) for key, value in checks.items()})
        write_frame_atomic(health_dir / health_name(job), pd.DataFrame(trace))
        summaries.append(summary)
        completed += 1
        ordered = pd.DataFrame(summaries).sort_values(
            ["inflation", "localization_radius", "seed", "scenario"]
        )
        write_frame_atomic(summary_path, ordered.reset_index(drop=True))
        log(
            f"DONE [{completed}/{len(jobs)}] seed={job.seed} {job.scenario} "
            f"inflation={job.inflation:.2f} localization={job.localization_radius:.1f} "
            f"analysis_nRMSE={summary['mean_analysis_nrmse']:.3f} "
            f"health_pass={int(checks['health_pass'])}"
        )

    if workers == 1:
        for job in pending:
            log(
                f"START [{completed + 1}/{len(jobs)}] seed={job.seed} {job.scenario} "
                f"inflation={job.inflation:.2f} localization={job.localization_radius:.1f}"
            )
            consume(job, run_one(config, job))
    else:
        context = mp.get_context("spawn")
        with futures.ProcessPoolExecutor(max_workers=workers, mp_context=context) as executor:
            future_to_job = {executor.submit(run_one, config, job): job for job in pending}
            for future in futures.as_completed(future_to_job):
                job = future_to_job[future]
                consume(job, future.result())

    final = pd.DataFrame(summaries).sort_values(
        ["inflation", "localization_radius", "seed", "scenario"]
    )
    write_frame_atomic(summary_path, final.reset_index(drop=True))
    log(f"Wrote {summary_path} with {len(final)} completed jobs")


if __name__ == "__main__":
    main()
