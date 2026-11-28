#!/usr/bin/env python3
from __future__ import annotations

import argparse
import concurrent.futures as futures
import csv
from datetime import datetime, timezone
import itertools
import json
import multiprocessing as mp
import os
from pathlib import Path
import shutil
import sys
from typing import Any

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from controlcore.experiment import (  # noqa: E402
    RunParams,
    dirichlet_partition,
    load_cifar,
    run_federated_cifar,
)


def log(message: str) -> None:
    print(f"[{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}] {message}", flush=True)


def load_config(path: str | Path) -> dict[str, Any]:
    with Path(path).open("r", encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def build_jobs(config: dict[str, Any]) -> list[RunParams]:
    experiment = config["experiment"]
    jobs: list[RunParams] = []
    operator_explicit = "operators" in experiment
    operators = [str(value) for value in experiment.get("operators", ["fedavg"])]
    doses = [
        float(value)
        for value in experiment.get(
            "doses", [config.get("gate", {}).get("target_transport_fraction", 0.25)]
        )
    ]
    for seed, scenario, operator, method, dose in itertools.product(
        experiment["seeds"],
        experiment["scenarios"],
        operators,
        experiment["methods"],
        doses,
    ):
        jobs.append(RunParams(
            method=str(method),
            scenario=str(scenario["name"]),
            seed=int(seed),
            dirichlet_alpha=float(scenario["dirichlet_alpha"]),
            learning_rate=float(scenario.get("learning_rate", experiment["learning_rate"])),
            local_epochs=int(scenario.get("local_epochs", experiment["local_epochs"])),
            client_fraction=float(scenario["client_fraction"]),
            delay=int(scenario.get("delay", 0)),
            rounds=int(scenario.get("rounds", experiment["rounds"])),
            target_transport_fraction=float(dose),
            operator=str(operator),
            operator_explicit=operator_explicit,
        ))
    return jobs


def trace_name(summary: dict[str, Any]) -> str:
    dose = float(summary["target_transport_fraction"])
    operator = f"_{summary['operator']}" if int(summary.get("operator_explicit", 0)) else ""
    return (
        f"{summary['dataset']}{operator}_{summary['method']}_{summary['scenario']}"
        f"_dose{dose:.2f}_seed{summary['seed']}.csv"
    )


def checkpoint_name(summary: dict[str, Any], kind: str) -> str:
    dose = float(summary["target_transport_fraction"])
    operator = f"_{summary['operator']}" if int(summary.get("operator_explicit", 0)) else ""
    return (
        f"{summary['dataset']}{operator}_{summary['method']}_{summary['scenario']}"
        f"_dose{dose:.2f}_seed{summary['seed']}_{kind}.pt"
    )


def write_rows(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    ordered = sorted(rows, key=lambda row: (
        row["scenario"],
        row.get("operator", "fedavg"),
        float(row["target_transport_fraction"]),
        row["method"],
        int(row["seed"]),
    ))
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(ordered[0].keys()))
        writer.writeheader()
        writer.writerows(ordered)


def write_trace(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def read_rows(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    with path.open("r", newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def job_key(job: RunParams) -> tuple[str, str, str, float, int]:
    return (
        str(job.operator),
        str(job.method),
        str(job.scenario),
        float(job.target_transport_fraction),
        int(job.seed),
    )


def summary_key(row: dict[str, Any]) -> tuple[str, str, str, float, int]:
    return (
        str(row.get("operator", "fedavg")),
        str(row["method"]),
        str(row["scenario"]),
        float(row["target_transport_fraction"]),
        int(row["seed"]),
    )


def expected_trace_name(config: dict[str, Any], job: RunParams) -> str:
    return trace_name({
        "dataset": str(config["dataset"].get("name", "cifar10")),
        "operator": job.operator,
        "operator_explicit": int(job.operator_explicit),
        "method": job.method,
        "scenario": job.scenario,
        "target_transport_fraction": job.target_transport_fraction,
        "seed": job.seed,
    })


def trace_is_complete(path: Path, expected_rounds: int) -> bool:
    if not path.exists():
        return False
    try:
        with path.open("r", newline="", encoding="utf-8") as handle:
            reader = csv.DictReader(handle)
            required = {
                "round",
                "operator",
                "method",
                "scenario",
                "seed",
                "partition_hash",
                "selection_hash",
                "schedule_hash",
                "probe_innovation_alignment",
                "probe_message_alignment",
                "probe_operator_alignment",
            }
            if reader.fieldnames is None or not required.issubset(reader.fieldnames):
                return False
            rows = list(reader)
        return len(rows) == int(expected_rounds) and int(rows[-1]["round"]) == int(expected_rounds) - 1
    except (OSError, ValueError, KeyError):
        return False


def run_job(config: dict[str, Any], params: RunParams) -> tuple[dict[str, Any], list[dict[str, Any]], dict[str, torch.Tensor]]:
    data = load_cifar(config["dataset"])
    partitions = dirichlet_partition(
        data.labels,
        data.train_indices,
        clients=int(config["partition"]["clients"]),
        alpha=params.dirichlet_alpha,
        seed=params.seed,
        min_examples=int(config["partition"].get("min_examples_per_client", 10)),
    )
    return run_federated_cifar(data=data, partitions=partitions, params=params, config=config)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run high-accuracy compute-matched CIFAR mechanism validation.")
    parser.add_argument("--config", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--device", default=None)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--seeds", default=None, help="Optional comma-separated seed subset.")
    parser.add_argument(
        "--override-seeds",
        default=None,
        help="Replace configured seeds for a clearly labeled development pilot.",
    )
    parser.add_argument("--methods", default=None, help="Optional comma-separated method subset.")
    parser.add_argument("--operators", default=None, help="Optional comma-separated operator subset.")
    parser.add_argument("--scenarios", default=None, help="Optional comma-separated scenario subset.")
    parser.add_argument("--clean-output", action="store_true")
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Skip jobs with both a complete trace and an existing summary row.",
    )
    args = parser.parse_args()
    if args.seeds and args.override_seeds:
        parser.error("--seeds and --override-seeds are mutually exclusive")
    if args.clean_output and args.resume:
        parser.error("--clean-output and --resume are mutually exclusive")

    config = load_config(args.config)
    protocol = config.get("protocol", {})
    if bool(protocol.get("requires_frozen_selection", False)) and not bool(
        protocol.get("frozen", False)
    ):
        parser.error(
            "This holdout template is not runnable until the development-only "
            "dose selector writes a frozen config."
        )
    if args.device:
        config["training"]["device"] = args.device
    if args.seeds:
        allowed = {int(value) for value in args.seeds.split(",")}
        config["experiment"]["seeds"] = [
            int(value) for value in config["experiment"]["seeds"] if int(value) in allowed
        ]
    if args.override_seeds:
        config["experiment"]["seeds"] = [
            int(value) for value in args.override_seeds.split(",") if value.strip()
        ]
    if args.methods:
        allowed = {value.strip() for value in args.methods.split(",")}
        config["experiment"]["methods"] = [
            value for value in config["experiment"]["methods"] if value in allowed
        ]
    if args.operators:
        allowed = {value.strip() for value in args.operators.split(",")}
        config["experiment"]["operators"] = [
            value for value in config["experiment"].get("operators", ["fedavg"])
            if value in allowed
        ]
    if args.scenarios:
        allowed = {value.strip() for value in args.scenarios.split(",")}
        config["experiment"]["scenarios"] = [
            value for value in config["experiment"]["scenarios"] if value["name"] in allowed
        ]
    output = Path(args.out)
    if args.clean_output and output.exists():
        shutil.rmtree(output)
    (output / "traces").mkdir(parents=True, exist_ok=True)
    (output / "checkpoints").mkdir(exist_ok=True)
    metadata_path = output / "metadata.json"
    metadata_temporary = output / "metadata.json.tmp"
    with metadata_temporary.open("w", encoding="utf-8") as handle:
        json.dump({
            "created_at": datetime.now(timezone.utc).isoformat(),
            "config_path": str(Path(args.config).resolve()),
            "config": config,
            "resume": bool(args.resume),
        }, handle, indent=2, default=str)
    metadata_temporary.replace(metadata_path)

    jobs = build_jobs(config)
    summaries: list[dict[str, Any]] = []
    if args.resume:
        existing = {summary_key(row): row for row in read_rows(output / "summary.csv")}
        pending: list[RunParams] = []
        for job in jobs:
            key = job_key(job)
            trace_path = output / "traces" / expected_trace_name(config, job)
            if key in existing and trace_is_complete(trace_path, job.rounds):
                summaries.append(existing[key])
            else:
                pending.append(job)
        jobs_to_run = pending
    else:
        jobs_to_run = jobs
    workers = max(1, int(args.workers))
    log(
        f"Running {len(jobs_to_run)} pending jobs out of {len(jobs)} "
        f"with workers={workers}"
    )

    def consume(index: int, result: tuple[dict[str, Any], list[dict[str, Any]], dict[str, torch.Tensor]]) -> None:
        summary, trace, checkpoints = result
        summaries.append(summary)
        write_trace(output / "traces" / trace_name(summary), trace)
        if bool(config.get("output", {}).get("save_checkpoints", True)):
            for kind, vector in checkpoints.items():
                torch.save({"summary": summary, "parameter_vector": vector}, output / "checkpoints" / checkpoint_name(summary, kind))
        write_rows(output / "summary.csv", summaries)
        log(
            f"DONE [{index}/{len(jobs)}] {summary.get('operator', 'fedavg')} "
            f"{summary['method']} {summary['scenario']} "
            f"dose={summary['target_transport_fraction']:.2f} seed={summary['seed']} "
            f"valbest={summary['validation_accuracy_best']:.4f} test={summary['test_accuracy_valbest']:.4f} "
            f"action={summary['action_reason']}@{summary['action_start_round']}"
        )

    if workers == 1:
        for index, job in enumerate(jobs_to_run, start=len(summaries) + 1):
            log(
                f"START [{index}/{len(jobs)}] {job.operator} {job.method} "
                f"{job.scenario} seed={job.seed}"
            )
            consume(index, run_job(config, job))
    else:
        context = mp.get_context("spawn")
        with futures.ProcessPoolExecutor(max_workers=workers, mp_context=context) as executor:
            pending = [executor.submit(run_job, config, job) for job in jobs_to_run]
            for index, future in enumerate(
                futures.as_completed(pending), start=len(summaries) + 1
            ):
                consume(index, future.result())
    write_rows(output / "summary.csv", summaries)
    log(f"Wrote {output / 'summary.csv'}")


if __name__ == "__main__":
    main()
