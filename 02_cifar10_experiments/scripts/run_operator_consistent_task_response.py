#!/usr/bin/env python3
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import copy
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

from controlcore.decentralized_task_bit import split_client_validation_partitions  # noqa: E402
from controlcore.experiment import dirichlet_partition, load_cifar  # noqa: E402
from controlcore.operator_consistent_task_response import (  # noqa: E402
    OperatorConsistentResponseParams,
    run_operator_consistent_task_response_cifar,
)


def log(message: str) -> None:
    print(f"[{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}] {message}", flush=True)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def canonical_hash(payload: Any) -> str:
    return hashlib.sha256(json.dumps(
        payload, sort_keys=True, separators=(",", ":"), default=str
    ).encode("utf-8")).hexdigest()


def execution_code_paths() -> list[Path]:
    return [
        ROOT / "controlcore/accuracy_aligned_aggregation.py",
        ROOT / "controlcore/common_mode.py",
        ROOT / "controlcore/decentralized_signed_margin.py",
        ROOT / "controlcore/decentralized_task_bit.py",
        ROOT / "controlcore/experiment.py",
        ROOT / "controlcore/horizon_branches.py",
        ROOT / "controlcore/longitudinal_rebased_aggregation.py",
        ROOT / "controlcore/operator_consistent_task_response.py",
        ROOT / "controlcore/response_state_aggregation.py",
        ROOT / "controlcore/model.py",
        ROOT / "controlcore/tinyvgg.py",
        ROOT / "scripts/analyze_operator_consistent_task_response.py",
        Path(__file__).resolve(),
    ]


def resolve_dataset_root(config: dict[str, Any]) -> None:
    root = Path(config["dataset"]["root"])
    if root.is_absolute():
        return
    candidates = [Path.cwd() / root, ROOT.parent / root, ROOT / root]
    for candidate in candidates:
        if candidate.exists():
            config["dataset"]["root"] = str(candidate.resolve())
            return
    config["dataset"]["root"] = str((ROOT.parent / root).resolve())


def design_signature(config: dict[str, Any]) -> tuple[str, dict[str, str]]:
    hashes = {
        str(path.relative_to(ROOT)): sha256_file(path)
        for path in execution_code_paths()
    }
    return canonical_hash({"config": config, "code_hashes": hashes}), hashes


def build_jobs(config: dict[str, Any]) -> list[OperatorConsistentResponseParams]:
    experiment = config["experiment"]
    return [
        OperatorConsistentResponseParams(
            arm=str(arm),
            scenario=str(scenario["name"]),
            seed=int(seed),
            dirichlet_alpha=float(scenario["dirichlet_alpha"]),
            learning_rate=float(scenario.get("learning_rate", experiment["learning_rate"])),
            local_epochs=int(scenario.get("local_epochs", experiment["local_epochs"])),
            client_fraction=float(scenario["client_fraction"]),
            delay=int(scenario.get("delay", 0)),
            rounds=int(scenario.get("rounds", experiment["rounds"])),
            operator=str(operator),
        )
        for seed, scenario, operator, arm in itertools.product(
            experiment["seeds"], experiment["scenarios"],
            experiment["operators"], experiment["arms"],
        )
    ]


def run_job(config: dict[str, Any], params: OperatorConsistentResponseParams):
    data = load_cifar(config["dataset"])
    full = dirichlet_partition(
        data.labels, data.train_indices,
        clients=int(config["partition"]["clients"]),
        alpha=params.dirichlet_alpha, seed=params.seed,
        min_examples=int(config["partition"].get("min_examples_per_client", 10)),
    )
    response_cfg = config["operator_consistent_task_response"]
    partitions, response = split_client_validation_partitions(
        full,
        validation_examples=int(response_cfg["local_response_examples_per_client"]),
        seed=int(response_cfg.get("local_response_seed", 2026082617)) + params.seed * 101,
    )
    return run_operator_consistent_task_response_cifar(
        data=data, partitions=partitions, local_response_indices=response,
        params=params, config=config,
    )


def key(row: dict[str, Any]) -> tuple[int, str, str, str]:
    return int(row["seed"]), str(row["operator"]), str(row["scenario"]), str(row["arm"])


def stem(row: dict[str, Any]) -> str:
    return f"{row['dataset']}_{row['model']}_{row['operator']}_{row['arm']}_{row['scenario']}_seed{row['seed']}"


def read_rows(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    with path.open("r", newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def write_table(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def write_summary(path: Path, rows: list[dict[str, Any]]) -> None:
    write_table(path, sorted(rows, key=key))


def trace_complete(path: Path, rounds: int) -> bool:
    rows = read_rows(path)
    return bool(len(rows) == int(rounds) and int(rows[-1]["round"]) == int(rounds) - 1)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--device", default=None)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--clean-output", action="store_true")
    args = parser.parse_args()
    if args.workers < 1 or (args.resume and args.clean_output):
        parser.error("workers must be positive and resume/clean-output are exclusive")
    config_path = Path(args.config).resolve()
    source_config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    resolve_dataset_root(source_config)
    signature, code_hashes = design_signature(source_config)
    config = copy.deepcopy(source_config)
    if args.device:
        config["training"]["device"] = args.device
    output = Path(args.out)
    if args.clean_output and output.exists():
        shutil.rmtree(output)
    summary_path = output / "summary.csv"
    metadata_path = output / "metadata.json"
    existing_metadata = None
    if output.exists() and summary_path.exists() and not args.clean_output:
        if not args.resume:
            parser.error("Output contains jobs; use --resume or --clean-output")
        existing_metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        if existing_metadata.get("design_signature") != signature:
            parser.error("Resume refused because code or configuration changed")
    (output / "traces").mkdir(parents=True, exist_ok=True)
    now = datetime.now(timezone.utc).isoformat()
    metadata = {
        "created_at": existing_metadata.get("created_at") if existing_metadata else now,
        "updated_at": now,
        "config_path": str(config_path),
        "config": source_config,
        "effective_config": config,
        "design_signature": signature,
        "code_hashes": code_hashes,
        "runtime_workers": int(args.workers),
    }
    metadata_path.write_text(json.dumps(metadata, indent=2, default=str), encoding="utf-8")
    jobs = build_jobs(config)
    expected_jobs = int(source_config["protocol"].get("expected_jobs", len(jobs)))
    if len(jobs) != expected_jobs:
        parser.error(f"Config creates {len(jobs)} jobs but expected_jobs={expected_jobs}")
    existing = {key(row): row for row in read_rows(summary_path)} if args.resume else {}
    summaries: list[dict[str, Any]] = []
    pending: list[tuple[int, OperatorConsistentResponseParams]] = []
    for number, job in enumerate(jobs, start=1):
        expected = {
            "dataset": str(config["dataset"].get("name", "cifar10")),
            "model": str(config["training"].get("model", "tinyvgg_bn")),
            "seed": job.seed, "operator": job.operator,
            "scenario": job.scenario, "arm": job.arm,
        }
        if key(expected) in existing and trace_complete(
            output / "traces" / f"{stem(expected)}.csv", job.rounds
        ):
            summaries.append(existing[key(expected)])
        else:
            pending.append((number, job))
    log(f"Running {len(pending)} pending jobs out of {len(jobs)} with workers={args.workers}")

    def consume(number: int, result: Any) -> None:
        summary, trace = result
        summaries.append(summary)
        write_table(output / "traces" / f"{stem(summary)}.csv", trace)
        write_summary(summary_path, summaries)
        log(f"DONE [{number}/{len(jobs)}] {summary['operator']} {summary['arm']} seed={summary['seed']}")

    if args.workers == 1:
        for number, job in pending:
            consume(number, run_job(config, job))
    else:
        context = mp.get_context("spawn")
        with ProcessPoolExecutor(max_workers=args.workers, mp_context=context) as executor:
            futures = {executor.submit(run_job, config, job): number for number, job in pending}
            for future in as_completed(futures):
                consume(futures[future], future.result())
    write_summary(summary_path, summaries)
    log(f"Wrote {summary_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
