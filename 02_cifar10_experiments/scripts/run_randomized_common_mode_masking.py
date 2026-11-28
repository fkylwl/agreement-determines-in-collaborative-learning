#!/usr/bin/env python3
from __future__ import annotations

import argparse
import concurrent.futures as futures
import csv
from datetime import datetime, timezone
import hashlib
import itertools
import json
import multiprocessing as mp
import os
from pathlib import Path
import shutil
import sys
from typing import Any

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from controlcore.experiment import dirichlet_partition, load_cifar  # noqa: E402
from controlcore.randomized_masking import (  # noqa: E402
    INTEGRITY_COLUMNS,
    RandomizedMaskingParams,
    run_randomized_masking_cifar,
)


def log(message: str) -> None:
    print(f"[{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}] {message}", flush=True)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_config(path: str | Path) -> dict[str, Any]:
    with Path(path).open("r", encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def build_jobs(config: dict[str, Any]) -> list[RandomizedMaskingParams]:
    experiment = config["experiment"]
    jobs: list[RandomizedMaskingParams] = []
    for seed, scenario, operator in itertools.product(
        experiment["seeds"], experiment["scenarios"], experiment["operators"]
    ):
        jobs.append(
            RandomizedMaskingParams(
                scenario=str(scenario["name"]),
                seed=int(seed),
                dirichlet_alpha=float(scenario["dirichlet_alpha"]),
                learning_rate=float(
                    scenario.get("learning_rate", experiment["learning_rate"])
                ),
                local_epochs=int(
                    scenario.get("local_epochs", experiment["local_epochs"])
                ),
                client_fraction=float(scenario["client_fraction"]),
                delay=int(scenario.get("delay", 0)),
                rounds=int(scenario.get("rounds", experiment["rounds"])),
                operator=str(operator),
            )
        )
    return jobs


def run_job(
    config: dict[str, Any], params: RandomizedMaskingParams
) -> tuple[dict[str, Any], list[dict[str, Any]], list[dict[str, Any]]]:
    data = load_cifar(config["dataset"])
    partitions = dirichlet_partition(
        data.labels,
        data.train_indices,
        clients=int(config["partition"]["clients"]),
        alpha=params.dirichlet_alpha,
        seed=params.seed,
        min_examples=int(config["partition"].get("min_examples_per_client", 10)),
    )
    return run_randomized_masking_cifar(
        data=data,
        partitions=partitions,
        params=params,
        config=config,
    )


def write_rows(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    keys: list[str] = []
    seen: set[str] = set()
    for row in rows:
        for key in row:
            if key not in seen:
                seen.add(key)
                keys.append(key)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)


def job_stem(summary: dict[str, Any]) -> str:
    return (
        f"{summary['dataset']}_{summary['operator']}_{summary['scenario']}"
        f"_seed{summary['seed']}"
    )


def validate_formal_release(config_path: Path, config: dict[str, Any]) -> None:
    protocol = config.get("protocol", {})
    if str(protocol.get("phase", "")) != "formal_holdout":
        return
    if bool(protocol.get("requires_integrity_release", False)) and not bool(
        protocol.get("released", False)
    ):
        raise ValueError(
            "Formal holdout is guarded until the development integrity release passes"
        )
    record_value = protocol.get("release_record")
    if not record_value:
        raise ValueError("Released formal config lacks protocol.release_record")
    record_path = Path(str(record_value))
    if not record_path.exists():
        raise FileNotFoundError(f"Release record not found: {record_path}")
    record = json.loads(record_path.read_text(encoding="utf-8"))
    if record.get("status") != "formal_config_released":
        raise ValueError("Release record does not authorize the formal holdout")
    expected_hash = str(record.get("released_config_sha256", ""))
    if expected_hash and sha256(config_path) != expected_hash:
        raise ValueError("Formal config hash does not match the release record")


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Run equal-energy randomized common-mode masking counterfactuals "
            "without reading task outcomes."
        )
    )
    parser.add_argument("--config", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--device", default=None)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--seeds", default=None)
    parser.add_argument("--operators", default=None)
    parser.add_argument("--scenarios", default=None)
    parser.add_argument("--clean-output", action="store_true")
    args = parser.parse_args()

    config_path = Path(args.config).resolve()
    config = load_config(config_path)
    validate_formal_release(config_path, config)
    if args.device:
        config["training"]["device"] = args.device
    if args.seeds:
        allowed = {int(value) for value in args.seeds.split(",")}
        config["experiment"]["seeds"] = [
            int(value)
            for value in config["experiment"]["seeds"]
            if int(value) in allowed
        ]
    if args.operators:
        allowed = {value.strip() for value in args.operators.split(",")}
        config["experiment"]["operators"] = [
            value
            for value in config["experiment"]["operators"]
            if value in allowed
        ]
    if args.scenarios:
        allowed = {value.strip() for value in args.scenarios.split(",")}
        config["experiment"]["scenarios"] = [
            value
            for value in config["experiment"]["scenarios"]
            if value["name"] in allowed
        ]

    output = Path(args.out)
    if args.clean_output and output.exists():
        shutil.rmtree(output)
    for directory in ("measurements", "integrity", "base_traces"):
        (output / directory).mkdir(parents=True, exist_ok=True)
    metadata = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "config_path": str(config_path),
        "config_file_sha256": sha256(config_path),
        "config": config,
        "runner_sha256": sha256(Path(__file__)),
        "task_outcomes_computed": False,
    }
    (output / "metadata.json").write_text(
        json.dumps(metadata, indent=2) + "\n", encoding="utf-8"
    )

    jobs = build_jobs(config)
    summaries: list[dict[str, Any]] = []
    workers = max(1, int(args.workers))
    log(f"Running {len(jobs)} randomized-masking jobs with workers={workers}")

    def consume(
        index: int,
        result: tuple[
            dict[str, Any], list[dict[str, Any]], list[dict[str, Any]]
        ],
    ) -> None:
        summary, measurements, base_trace = result
        summaries.append(summary)
        stem = job_stem(summary)
        write_rows(output / "measurements" / f"{stem}.csv", measurements)
        integrity_rows = [
            {column: row[column] for column in INTEGRITY_COLUMNS}
            for row in measurements
        ]
        write_rows(output / "integrity" / f"{stem}.csv", integrity_rows)
        write_rows(output / "base_traces" / f"{stem}.csv", base_trace)
        ordered = sorted(
            summaries,
            key=lambda row: (int(row["seed"]), row["operator"], row["scenario"]),
        )
        write_rows(output / "summary.csv", ordered)
        log(
            f"DONE [{index}/{len(jobs)}] {summary['operator']} "
            f"{summary['scenario']} seed={summary['seed']} "
            f"events={summary['measurement_events']} "
            f"integrity_finite={summary['all_finite']}"
        )

    if workers == 1:
        for index, job in enumerate(jobs, start=1):
            log(
                f"START [{index}/{len(jobs)}] {job.operator} "
                f"{job.scenario} seed={job.seed}"
            )
            consume(index, run_job(config, job))
    else:
        context = mp.get_context("spawn")
        with futures.ProcessPoolExecutor(
            max_workers=workers, mp_context=context
        ) as executor:
            pending = [executor.submit(run_job, config, job) for job in jobs]
            for index, future in enumerate(
                futures.as_completed(pending), start=1
            ):
                consume(index, future.result())
    ordered = sorted(
        summaries,
        key=lambda row: (int(row["seed"]), row["operator"], row["scenario"]),
    )
    write_rows(output / "summary.csv", ordered)
    log(f"Wrote {output / 'summary.csv'}")


if __name__ == "__main__":
    main()
