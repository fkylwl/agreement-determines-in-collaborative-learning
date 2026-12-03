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
from pathlib import Path
import shutil
import sys
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from controlcore.decentralized_task_bit import split_client_validation_partitions  # noqa: E402
from controlcore.experiment import dirichlet_partition, load_cifar  # noqa: E402
from controlcore.natural_crossing_propagation import (  # noqa: E402
    NaturalCrossingPropagationParams,
    PROPAGATION_EVENT_COLUMNS,
    run_natural_crossing_propagation_cifar,
)


def log(message: str) -> None:
    print(f"[{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}] {message}", flush=True)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def code_paths() -> list[Path]:
    return [
        ROOT / "controlcore/common_mode.py",
        ROOT / "controlcore/experiment.py",
        ROOT / "controlcore/model.py",
        ROOT / "controlcore/tinyvgg.py",
        ROOT / "controlcore/horizon_branches.py",
        ROOT / "controlcore/phase_performance.py",
        ROOT / "controlcore/decentralized_signed_margin.py",
        ROOT / "controlcore/decentralized_task_bit.py",
        ROOT / "controlcore/response_state_aggregation.py",
        ROOT / "controlcore/staleness_weight_headroom.py",
        ROOT / "controlcore/natural_crossing_propagation.py",
        Path(__file__).resolve(),
    ]


def design_signature(config: dict[str, Any]) -> tuple[str, dict[str, str]]:
    hashes = {str(path.relative_to(ROOT)): sha256_file(path) for path in code_paths()}
    payload = {"config": config, "code_hashes": hashes}
    encoded = json.dumps(payload, sort_keys=True, default=str).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest(), hashes


def verify_frozen_manifest(config_path: Path, manifest_path: Path) -> str:
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    expected_config = manifest.get("formal_config_sha256")
    if expected_config is None or sha256_file(config_path) != expected_config:
        raise ValueError("Formal config does not match the frozen manifest")
    authenticated = {
        str(Path(name).resolve()): digest
        for name, digest in manifest.get("files", {}).items()
    }
    for path in code_paths():
        resolved = str(path.resolve())
        if resolved not in authenticated:
            raise ValueError(f"Frozen manifest does not authenticate {path}")
        if sha256_file(path) != authenticated[resolved]:
            raise ValueError(f"Execution code changed after freeze: {path}")
    return sha256_file(manifest_path)


def build_jobs(config: dict[str, Any]) -> list[NaturalCrossingPropagationParams]:
    experiment = config["experiment"]
    operator_seeds = experiment.get("operator_seeds")
    if operator_seeds is None:
        pairs = [
            (str(operator), int(seed))
            for operator, seed in itertools.product(
                experiment["operators"], experiment["seeds"]
            )
        ]
    else:
        pairs = [
            (str(operator), int(seed))
            for operator in experiment["operators"]
            for seed in operator_seeds[str(operator)]
        ]
    return [
        NaturalCrossingPropagationParams(
            scenario=str(scenario["name"]), seed=int(seed),
            dirichlet_alpha=float(scenario["dirichlet_alpha"]),
            learning_rate=float(scenario.get("learning_rate", experiment["learning_rate"])),
            local_epochs=int(scenario.get("local_epochs", experiment["local_epochs"])),
            client_fraction=float(scenario["client_fraction"]),
            delay=int(scenario.get("delay", 0)),
            rounds=int(scenario.get("rounds", experiment["rounds"])),
            operator=str(operator),
        )
        for (operator, seed), scenario in itertools.product(
            pairs, experiment["scenarios"]
        )
    ]


def run_job(config: dict[str, Any], params: NaturalCrossingPropagationParams):
    data = load_cifar(config["dataset"])
    full_partitions = dirichlet_partition(
        data.labels,
        data.train_indices,
        clients=int(config["partition"]["clients"]),
        alpha=params.dirichlet_alpha,
        seed=params.seed,
        min_examples=int(config["partition"].get("min_examples_per_client", 10)),
    )
    prop_cfg = config["natural_crossing_propagation"]
    partitions, response_pool = split_client_validation_partitions(
        full_partitions,
        validation_examples=int(prop_cfg["response_pool_size"]),
        seed=int(prop_cfg["response_partition_seed"]) + params.seed * 101,
    )
    job_config = copy.deepcopy(config)
    job_config["response_pool"] = response_pool
    return run_natural_crossing_propagation_cifar(
        data=data, partitions=partitions, params=params, config=job_config
    )


def key(row: dict[str, Any]) -> tuple[int, str, str]:
    return int(row["seed"]), str(row["operator"]), str(row["scenario"])


def stem(row: dict[str, Any]) -> str:
    return f"{row['dataset']}_{row['model']}_{row['operator']}_{row['scenario']}_seed{row['seed']}"


def read_rows(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    with path.open("r", newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def write_table(path: Path, rows: list[dict[str, Any]], fieldnames: list[str] | None = None) -> None:
    if not rows and fieldnames is None:
        return
    columns = fieldnames or list(rows[0].keys())
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        if rows:
            writer.writerows(rows)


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
    allowed_protocols = {
        "cifar10_natural_crossing_propagation_development",
        "cifar10_natural_crossing_propagation_formal",
    }
    if protocol.get("name") not in allowed_protocols:
        parser.error("Unexpected propagation protocol name")
    manifest_path: Path | None = None
    manifest_sha256: str | None = None
    if bool(protocol.get("requires_frozen_manifest", False)) and not bool(
        protocol.get("portable", False)
    ):
        if not bool(protocol.get("frozen", False)):
            parser.error("Formal propagation config has not been frozen")
        if args.frozen_manifest is None:
            parser.error("Formal propagation run requires --frozen-manifest")
        manifest_path = Path(args.frozen_manifest).resolve()
        manifest_sha256 = verify_frozen_manifest(config_path, manifest_path)
    signature, code_hashes = design_signature(source_config)
    config = copy.deepcopy(source_config)
    if args.device:
        config["training"]["device"] = args.device
    output = Path(args.out)
    if args.clean_output and output.exists():
        shutil.rmtree(output)
    if output.exists() and (output / "summary.csv").exists() and not args.resume:
        parser.error("Output contains completed jobs; use --resume or --clean-output")
    output.mkdir(parents=True, exist_ok=True)
    summary_path = output / "summary.csv"
    metadata_path = output / "metadata.json"
    existing: dict[tuple[int, str, str], dict[str, Any]] = {}
    if args.resume and summary_path.exists():
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        if metadata.get("design_signature") != signature:
            parser.error("Resume refused because config or code changed")
        if metadata.get("frozen_manifest_sha256") != manifest_sha256:
            parser.error("Resume refused because the frozen manifest changed")
        existing = {key(row): row for row in read_rows(summary_path)}
    metadata_path.write_text(json.dumps({
        "created_at": datetime.now(timezone.utc).isoformat(),
        "config_path": str(config_path), "config": source_config,
        "effective_config": config, "design_signature": signature,
        "code_hashes": code_hashes, "runtime_workers": int(args.workers),
        "frozen_manifest_path": None if manifest_path is None else str(manifest_path),
        "frozen_manifest_sha256": manifest_sha256,
    }, indent=2, default=str), encoding="utf-8")
    (output / "traces").mkdir(exist_ok=True)
    (output / "events").mkdir(exist_ok=True)
    jobs = build_jobs(config)
    expected_jobs = int(protocol.get("expected_jobs", len(jobs)))
    if len(jobs) != expected_jobs:
        parser.error(f"Config creates {len(jobs)} jobs but expected_jobs={expected_jobs}")
    pending: list[NaturalCrossingPropagationParams] = []
    summaries: list[dict[str, Any]] = []
    for job in jobs:
        expected = {
            "dataset": config["dataset"]["name"],
            "model": config["training"]["model"],
            "seed": job.seed, "operator": job.operator, "scenario": job.scenario,
        }
        event_path = output / "events" / f"{stem(expected)}.csv"
        trace_path = output / "traces" / f"{stem(expected)}.csv"
        complete = key(expected) in existing and event_path.exists() and trace_path.exists()
        if complete and args.resume:
            summaries.append(existing[key(expected)])
            log(f"SKIP {job.operator} seed={job.seed}")
        else:
            pending.append(job)
    log(f"Running {len(pending)} pending jobs out of {len(jobs)} with workers={args.workers}")

    def consume(result: Any) -> None:
        summary, trace, events = result
        summaries.append(summary)
        name = stem(summary)
        write_table(output / "traces" / f"{name}.csv", trace)
        write_table(output / "events" / f"{name}.csv", events, PROPAGATION_EVENT_COLUMNS)
        write_table(summary_path, sorted(summaries, key=key))
        log(f"DONE {summary['operator']} seed={summary['seed']} events={summary['events_selected']}")

    if args.workers == 1:
        for job in pending:
            consume(run_job(config, job))
    else:
        with ProcessPoolExecutor(max_workers=args.workers, mp_context=mp.get_context("spawn")) as executor:
            futures = [executor.submit(run_job, config, job) for job in pending]
            for future in as_completed(futures):
                consume(future.result())
    write_table(summary_path, sorted(summaries, key=key))
    log(f"Wrote {summary_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
