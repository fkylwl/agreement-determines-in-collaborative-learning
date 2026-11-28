#!/usr/bin/env python3
from __future__ import annotations

import argparse
import concurrent.futures as futures
from datetime import datetime, timezone
import hashlib
import json
import multiprocessing as mp
from pathlib import Path
import shutil
import sys
from typing import Any

import numpy as np
import pandas as pd
import yaml


PACKAGE_ROOT = Path(__file__).resolve().parents[1]
if str(PACKAGE_ROOT) not in sys.path:
    sys.path.insert(0, str(PACKAGE_ROOT))

from l96enkf import JobSpec, run_job  # noqa: E402


def log(message: str) -> None:
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    print(f"[{timestamp}] {message}", flush=True)


def load_config(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def verify_frozen_manifest(config_path: Path, config: dict[str, Any]) -> None:
    protocol = config.get("protocol", {})
    if bool(protocol.get("portable", False)):
        return
    if str(protocol.get("stage")) not in {"formal_holdout", "formal_holdout_healthy"}:
        return
    manifest_value = protocol.get("manifest")
    if not bool(protocol.get("frozen", False)) or not manifest_value:
        raise RuntimeError("Formal holdout requires a frozen config with a manifest")
    manifest_path = Path(str(manifest_value))
    if not manifest_path.exists():
        raise FileNotFoundError(f"Frozen manifest not found: {manifest_path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("status") != "frozen":
        raise RuntimeError("Frozen manifest status is invalid")
    expected_config = str(config_path.resolve())
    manifest_config = str(manifest.get("out_config", ""))
    # The original freeze manifest stores an absolute path.  The artifact
    # package also accepts a relative path or matching basename so that the
    # authenticated code can be run after extraction to another directory.
    accepted_config_names = {
        expected_config,
        str(config_path),
        config_path.name,
        str(config_path.parent / config_path.name),
    }
    if manifest_config not in accepted_config_names and Path(manifest_config).name != config_path.name:
        raise RuntimeError("Manifest was released for a different formal config")
    mismatches: list[str] = []
    for raw_path, expected_hash in manifest.get("sha256", {}).items():
        path = Path(raw_path)
        if not path.exists() or sha256(path) != str(expected_hash):
            mismatches.append(raw_path)
    if mismatches:
        raise RuntimeError(
            "Frozen manifest verification failed for: " + ", ".join(mismatches)
        )


def verify_health_manifest(config: dict[str, Any]) -> None:
    protocol = config.get("protocol", {})
    if bool(protocol.get("portable", False)):
        return
    if not bool(protocol.get("frozen_health", False)):
        if bool(protocol.get("requires_frozen_health", False)):
            raise RuntimeError("This run requires a frozen EnKF health selection")
        return
    manifest_value = protocol.get("health_manifest")
    if not manifest_value:
        raise RuntimeError("Frozen EnKF health selection has no manifest")
    manifest_path = Path(str(manifest_value))
    if not manifest_path.exists():
        raise FileNotFoundError(f"Health manifest not found: {manifest_path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("status") != "frozen_health":
        raise RuntimeError("Health manifest status is invalid")
    if not np.isclose(
        float(config["enkf"]["inflation"]), float(manifest["selected_inflation"])
    ):
        raise RuntimeError("Configured inflation differs from the frozen health selection")
    if not np.isclose(
        float(config["enkf"].get("localization_radius", 0.0)),
        float(manifest["selected_localization_radius"]),
    ):
        raise RuntimeError("Configured localization differs from the frozen health selection")


def event_name(spec: JobSpec) -> str:
    return f"seed{spec.seed}_{spec.scenario}.csv"


def health_name(spec: JobSpec) -> str:
    return f"seed{spec.seed}_{spec.scenario}.csv"


def summary_key(seed: int, scenario: str) -> tuple[int, str]:
    return int(seed), str(scenario)


def write_frame_atomic(path: Path, frame: pd.DataFrame) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    frame.to_csv(temporary, index=False)
    temporary.replace(path)


def expected_event_rows(config: dict[str, Any]) -> int:
    return len(config["pair"]["event_cycles"]) * len(config["pair"]["doses"])


def event_is_complete(path: Path, expected_rows: int) -> bool:
    if not path.exists():
        return False
    try:
        frame = pd.read_csv(path, usecols=["cycle", "dose"])
    except Exception:
        return False
    return len(frame) == expected_rows and not frame.duplicated(["cycle", "dose"]).any()


def health_is_complete(path: Path, expected_rows: int) -> bool:
    if not path.exists():
        return False
    try:
        frame = pd.read_csv(path, usecols=["cycle"])
    except Exception:
        return False
    return len(frame) == expected_rows and not frame.duplicated(["cycle"]).any()


def run_one(config: dict[str, Any], seed: int, scenario: str):
    return run_job(config, JobSpec(seed=int(seed), scenario=str(scenario)))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--seeds", default=None, help="Comma-separated subset of configured seeds")
    parser.add_argument("--override-seeds", default=None, help="Comma-separated replacement seed list")
    parser.add_argument("--scenarios", default=None, help="Comma-separated scenario subset")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--clean-output", action="store_true")
    args = parser.parse_args()

    config = load_config(args.config)
    protocol = config.get("protocol", {})
    if bool(protocol.get("requires_frozen_selection", False)):
        parser.error(
            "This formal template is not runnable. Run freeze_l96_enkf.py on "
            "the completed development result first."
        )
    if not config.get("pair", {}).get("doses"):
        parser.error("The runnable config must contain at least one frozen dose")
    verify_frozen_manifest(args.config, config)
    verify_health_manifest(config)

    seeds = [int(value) for value in config["experiment"]["seeds"]]
    scenarios = [str(value) for value in config["experiment"]["scenarios"]]
    if args.override_seeds:
        seeds = [int(value) for value in args.override_seeds.split(",") if value.strip()]
    elif args.seeds:
        allowed = {int(value) for value in args.seeds.split(",") if value.strip()}
        seeds = [value for value in seeds if value in allowed]
    if args.scenarios:
        allowed_scenarios = {value.strip() for value in args.scenarios.split(",") if value.strip()}
        scenarios = [value for value in scenarios if value in allowed_scenarios]
    if not seeds or not scenarios:
        parser.error("No jobs remain after seed/scenario filtering")

    if args.clean_output and args.out.exists():
        shutil.rmtree(args.out)
    events_dir = args.out / "events"
    health_dir = args.out / "health"
    events_dir.mkdir(parents=True, exist_ok=True)
    health_dir.mkdir(parents=True, exist_ok=True)

    metadata = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "config_path": str(args.config.resolve()),
        "config": config,
        "effective_seeds": seeds,
        "effective_scenarios": scenarios,
        "resume": bool(args.resume),
    }
    metadata_tmp = args.out / "metadata.json.tmp"
    metadata_tmp.write_text(json.dumps(metadata, indent=2, default=str) + "\n", encoding="utf-8")
    metadata_tmp.replace(args.out / "metadata.json")

    jobs = [JobSpec(seed=seed, scenario=scenario) for seed in seeds for scenario in scenarios]
    summaries: list[dict[str, Any]] = []
    existing: dict[tuple[int, str], dict[str, Any]] = {}
    summary_path = args.out / "summary.csv"
    if args.resume and summary_path.exists():
        for row in pd.read_csv(summary_path).to_dict(orient="records"):
            existing[summary_key(row["seed"], row["scenario"])] = row

    pending: list[JobSpec] = []
    expected_rows = expected_event_rows(config)
    expected_health_rows = int(config["system"]["measured_cycles"])
    for job in jobs:
        key = summary_key(job.seed, job.scenario)
        path = events_dir / event_name(job)
        if (
            args.resume
            and key in existing
            and event_is_complete(path, expected_rows)
            and health_is_complete(health_dir / health_name(job), expected_health_rows)
        ):
            summaries.append(existing[key])
        else:
            pending.append(job)

    workers = max(1, int(args.workers))
    log(f"Running {len(pending)} pending jobs out of {len(jobs)} with workers={workers}")

    completed = len(summaries)

    def consume(
        job: JobSpec,
        result: tuple[dict[str, Any], list[dict[str, Any]], list[dict[str, Any]]],
    ) -> None:
        nonlocal completed
        summary, events, health = result
        completed += 1
        write_frame_atomic(events_dir / event_name(job), pd.DataFrame(events))
        write_frame_atomic(health_dir / health_name(job), pd.DataFrame(health))
        summaries.append(summary)
        ordered = pd.DataFrame(summaries).sort_values(["seed", "scenario"]).reset_index(drop=True)
        write_frame_atomic(summary_path, ordered)
        log(
            f"DONE [{completed}/{len(jobs)}] seed={job.seed} {job.scenario} "
            f"events={summary['events']} control_ordered={summary['control_ordered_fraction']:.3f} "
            f"audit_ordered={summary['audit_ordered_fraction']:.3f} "
            f"audit_delta={summary['mean_audit_contrast']:+.6f}"
        )

    if workers == 1:
        for job in pending:
            log(f"START [{completed + 1}/{len(jobs)}] seed={job.seed} {job.scenario}")
            consume(job, run_one(config, job.seed, job.scenario))
    else:
        context = mp.get_context("spawn")
        with futures.ProcessPoolExecutor(max_workers=workers, mp_context=context) as executor:
            future_to_job = {
                executor.submit(run_one, config, job.seed, job.scenario): job
                for job in pending
            }
            for future in futures.as_completed(future_to_job):
                job = future_to_job[future]
                consume(job, future.result())

    final = pd.DataFrame(summaries).sort_values(["seed", "scenario"]).reset_index(drop=True)
    write_frame_atomic(summary_path, final)
    log(f"Wrote {summary_path} with {len(final)} completed jobs")


if __name__ == "__main__":
    main()
