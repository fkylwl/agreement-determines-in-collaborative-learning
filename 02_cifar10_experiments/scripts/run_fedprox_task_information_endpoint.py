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

from controlcore.decentralized_task_bit import (  # noqa: E402
    split_client_validation_partitions,
)
from controlcore.experiment import dirichlet_partition, load_cifar  # noqa: E402
from controlcore.task_information_endpoint_fedprox import (  # noqa: E402
    FedProxTaskInformationEndpointParams,
    run_fedprox_task_information_endpoint_cifar,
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
    encoded = json.dumps(
        payload, sort_keys=True, separators=(",", ":"), default=str
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def execution_code_paths() -> list[Path]:
    return [
        ROOT / "protocols" / "FEDPROX_TASK_INFORMATION_ENDPOINT_CONFIRMATION_PROTOCOL_20260825.md",
        ROOT / "controlcore/common_mode.py",
        ROOT / "controlcore/experiment.py",
        ROOT / "controlcore/model.py",
        ROOT / "controlcore/tinyvgg.py",
        ROOT / "controlcore/horizon_branches.py",
        ROOT / "controlcore/decentralized_task_bit.py",
        ROOT / "controlcore/decentralized_signed_margin.py",
        ROOT / "controlcore/staleness_weight_headroom.py",
        ROOT / "controlcore/response_state_aggregation.py",
        ROOT / "controlcore/accuracy_aligned_aggregation.py",
        ROOT / "controlcore/task_information_endpoint_fedprox.py",
        Path(__file__).resolve(),
    ]


def verify_manifest(config_path: Path, manifest_path: Path) -> str:
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if sha256_file(config_path) != manifest.get("formal_config_sha256"):
        raise ValueError("Configuration does not match the frozen manifest")
    authenticated = {
        Path(name).resolve(): digest
        for name, digest in manifest.get("files", {}).items()
    }
    for path, digest in authenticated.items():
        if not path.exists() or sha256_file(path) != digest:
            raise ValueError(f"Frozen file is missing or changed: {path}")
    for current in execution_code_paths():
        if authenticated.get(current.resolve()) != sha256_file(current):
            raise ValueError(f"Execution code is not authenticated: {current}")
    return sha256_file(manifest_path)


def design_signature(config: dict[str, Any]) -> tuple[str, dict[str, str]]:
    hashes = {
        str(path.relative_to(ROOT)): sha256_file(path)
        for path in execution_code_paths()
    }
    return canonical_hash({"config": config, "code_hashes": hashes}), hashes


def build_jobs(config: dict[str, Any]) -> list[FedProxTaskInformationEndpointParams]:
    experiment = config["experiment"]
    return [
        FedProxTaskInformationEndpointParams(
            arm=str(arm),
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
        for seed, scenario, operator, arm in itertools.product(
            experiment["seeds"],
            experiment["scenarios"],
            experiment["operators"],
            experiment["arms"],
        )
    ]


def run_job(config: dict[str, Any], params: TaskInformationEndpointParams):
    data = load_cifar(config["dataset"])
    full_partitions = dirichlet_partition(
        data.labels,
        data.train_indices,
        clients=int(config["partition"]["clients"]),
        alpha=params.dirichlet_alpha,
        seed=params.seed,
        min_examples=int(config["partition"].get("min_examples_per_client", 10)),
    )
    cfg = config["task_information_endpoint"]
    partitions, response = split_client_validation_partitions(
        full_partitions,
        validation_examples=int(cfg["local_response_examples_per_client"]),
        seed=int(cfg.get("local_response_seed", 2026082521)) + params.seed * 101,
    )
    return run_fedprox_task_information_endpoint_cifar(
        data=data,
        partitions=partitions,
        local_response_indices=response,
        params=params,
        config=config,
    )


def key(row: dict[str, Any]) -> tuple[int, str, str, str]:
    return (
        int(row["seed"]),
        str(row["operator"]),
        str(row["scenario"]),
        str(row["arm"]),
    )


def stem(row: dict[str, Any]) -> str:
    return (
        f"{row['dataset']}_{row['model']}_{row['operator']}_{row['arm']}_"
        f"{row['scenario']}_seed{row['seed']}"
    )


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
    return bool(len(rows) == rounds and int(rows[-1]["round"]) == rounds - 1)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--device", default=None)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--clean-output", action="store_true")
    parser.add_argument("--frozen-manifest", default=None)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be at least one")
    if args.resume and args.clean_output:
        parser.error("--resume and --clean-output are mutually exclusive")

    config_path = Path(args.config).resolve()
    source_config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    protocol = source_config.get("protocol", {})
    manifest_path: Path | None = None
    manifest_sha256: str | None = None
    if bool(protocol.get("requires_frozen_manifest", False)) and not bool(protocol.get("portable", False)):
        if not bool(protocol.get("frozen", False)) or args.frozen_manifest is None:
            parser.error("Formal jobs require a frozen configuration and manifest")
        manifest_path = Path(args.frozen_manifest).resolve()
        manifest_sha256 = verify_manifest(config_path, manifest_path)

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
            parser.error("Resume refused because code or config changed")
        if existing_metadata.get("frozen_manifest_sha256") != manifest_sha256:
            parser.error("Resume refused because the frozen manifest changed")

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
        "frozen_manifest_path": None if manifest_path is None else str(manifest_path),
        "frozen_manifest_sha256": manifest_sha256,
        "runtime_workers": int(args.workers),
    }
    metadata_path.write_text(
        json.dumps(metadata, indent=2, default=str), encoding="utf-8"
    )

    jobs = build_jobs(config)
    expected_jobs = int(source_config["protocol"].get("expected_jobs", len(jobs)))
    if len(jobs) != expected_jobs:
        parser.error(f"Config creates {len(jobs)} jobs but expected_jobs={expected_jobs}")
    existing = {key(row): row for row in read_rows(summary_path)} if args.resume else {}
    summaries: list[dict[str, Any]] = []
    pending: list[tuple[int, FedProxTaskInformationEndpointParams]] = []
    for number, job in enumerate(jobs, start=1):
        expected = {
            "dataset": str(config["dataset"].get("name", "cifar10")),
            "model": str(config["training"].get("model", "tinyvgg_bn")),
            "seed": job.seed,
            "operator": job.operator,
            "scenario": job.scenario,
            "arm": job.arm,
        }
        name = stem(expected)
        if key(expected) in existing and trace_complete(
            output / "traces" / f"{name}.csv", job.rounds
        ):
            summaries.append(existing[key(expected)])
            log(f"SKIP [{number}/{len(jobs)}] {job.arm} seed={job.seed}")
        else:
            pending.append((number, job))
    log(f"Running {len(pending)} pending jobs out of {len(jobs)} with workers={args.workers}")

    def consume(number: int, result: Any) -> None:
        summary, trace = result
        summaries.append(summary)
        write_table(output / "traces" / f"{stem(summary)}.csv", trace)
        write_summary(summary_path, summaries)
        log(
            f"DONE [{number}/{len(jobs)}] {summary['arm']} seed={summary['seed']} "
            f"mean_theta={float(summary['mean_selected_theta']):.3f}"
        )

    if args.workers == 1:
        for number, job in pending:
            log(f"START [{number}/{len(jobs)}] {job.arm} seed={job.seed}")
            consume(number, run_job(config, job))
    else:
        context = mp.get_context("spawn")
        with ProcessPoolExecutor(max_workers=args.workers, mp_context=context) as executor:
            futures = {}
            for number, job in pending:
                log(f"START [{number}/{len(jobs)}] {job.arm} seed={job.seed}")
                futures[executor.submit(run_job, config, job)] = number
            for future in as_completed(futures):
                consume(futures[future], future.result())
    write_summary(summary_path, summaries)
    log(f"Wrote {summary_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
