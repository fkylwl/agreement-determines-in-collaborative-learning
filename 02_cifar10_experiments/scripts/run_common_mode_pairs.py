#!/usr/bin/env python3
from __future__ import annotations

import argparse
import copy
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

from controlcore.common_mode import CommonModeParams, run_common_mode_cifar  # noqa: E402
from controlcore.experiment import dirichlet_partition, load_cifar  # noqa: E402


def log(message: str) -> None:
    print(f"[{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}] {message}", flush=True)


def load_config(path: str | Path) -> dict[str, Any]:
    with Path(path).open("r", encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def canonical_hash(payload: Any) -> str:
    encoded = json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        default=str,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def design_signature(config: dict[str, Any]) -> tuple[str, dict[str, str]]:
    code_hashes = {
        "controlcore/common_mode.py": sha256_file(ROOT / "controlcore/common_mode.py"),
        "scripts/run_common_mode_pairs.py": sha256_file(Path(__file__).resolve()),
    }
    return canonical_hash({"config": config, "code_hashes": code_hashes}), code_hashes


def verify_frozen_manifest(config_path: Path, manifest_path: Path) -> str:
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    expected = manifest.get("formal_config_sha256")
    if expected is None:
        resolved = config_path.resolve()
        for name, digest in manifest.get("files", {}).items():
            if Path(name).resolve() == resolved:
                expected = digest
                break
    if expected is None:
        raise ValueError("Frozen manifest does not authenticate the formal config")
    observed = sha256_file(config_path)
    if observed != expected:
        raise ValueError(
            "Formal config hash does not match the frozen manifest: "
            f"expected={expected}, observed={observed}"
        )
    authenticated_files = manifest.get("files", {})
    for current in (ROOT / "controlcore/common_mode.py", Path(__file__).resolve()):
        expected_code = None
        for name, digest in authenticated_files.items():
            if Path(name).resolve() == current.resolve():
                expected_code = digest
                break
        if expected_code is None:
            raise ValueError(f"Frozen manifest does not authenticate {current}")
        observed_code = sha256_file(current)
        if observed_code != expected_code:
            raise ValueError(
                f"Execution code changed after freeze: {current}"
            )
    return sha256_file(manifest_path)


def build_jobs(config: dict[str, Any]) -> list[CommonModeParams]:
    experiment = config["experiment"]
    jobs: list[CommonModeParams] = []
    for seed, scenario, operator in itertools.product(
        experiment["seeds"], experiment["scenarios"], experiment["operators"]
    ):
        jobs.append(CommonModeParams(
            scenario=str(scenario["name"]),
            seed=int(seed),
            dirichlet_alpha=float(scenario["dirichlet_alpha"]),
            learning_rate=float(scenario.get("learning_rate", experiment["learning_rate"])),
            local_epochs=int(scenario.get("local_epochs", experiment["local_epochs"])),
            client_fraction=float(scenario["client_fraction"]),
            delay=int(scenario.get("delay", 0)),
            rounds=int(scenario.get("rounds", experiment["rounds"])),
            operator=str(operator),
        ))
    return jobs


def run_job(
    config: dict[str, Any], params: CommonModeParams
) -> tuple[
    dict[str, Any],
    list[dict[str, Any]],
    list[dict[str, Any]],
    list[dict[str, Any]],
    list[dict[str, Any]],
    list[dict[str, Any]],
]:
    data = load_cifar(config["dataset"])
    partitions = dirichlet_partition(
        data.labels,
        data.train_indices,
        clients=int(config["partition"]["clients"]),
        alpha=params.dirichlet_alpha,
        seed=params.seed,
        min_examples=int(config["partition"].get("min_examples_per_client", 10)),
    )
    return run_common_mode_cifar(
        data=data, partitions=partitions, params=params, config=config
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


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run paired +/- common-mode counterfactuals on CIFAR FL trajectories."
    )
    parser.add_argument("--config", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--device", default=None)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--seeds", default=None)
    parser.add_argument("--operators", default=None)
    parser.add_argument("--scenarios", default=None)
    parser.add_argument("--clean-output", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--frozen-manifest", default=None)
    args = parser.parse_args()

    config_path = Path(args.config).resolve()
    source_config = load_config(config_path)
    protocol = source_config.get("protocol", {})
    if bool(protocol.get("requires_frozen_selection", False)) and not bool(
        protocol.get("frozen", False)
    ):
        parser.error(
            "Formal holdout is guarded until development-only selection is frozen."
        )
    manifest_path: Path | None = None
    manifest_sha256: str | None = None
    if bool(protocol.get("requires_frozen_selection", False)) and not bool(
        protocol.get("portable", False)
    ):
        if args.frozen_manifest is None:
            parser.error("Formal holdout requires --frozen-manifest")
        manifest_path = Path(args.frozen_manifest).resolve()
        manifest_sha256 = verify_frozen_manifest(config_path, manifest_path)

    signature, code_hashes = design_signature(source_config)
    config = copy.deepcopy(source_config)
    if args.device:
        config["training"]["device"] = args.device
    if args.seeds:
        allowed = {int(value) for value in args.seeds.split(",")}
        config["experiment"]["seeds"] = [
            int(value) for value in config["experiment"]["seeds"]
            if int(value) in allowed
        ]
    if args.operators:
        allowed = {value.strip() for value in args.operators.split(",")}
        config["experiment"]["operators"] = [
            value for value in config["experiment"]["operators"] if value in allowed
        ]
    if args.scenarios:
        allowed = {value.strip() for value in args.scenarios.split(",")}
        config["experiment"]["scenarios"] = [
            value for value in config["experiment"]["scenarios"]
            if value["name"] in allowed
        ]

    output = Path(args.out)
    if args.clean_output and output.exists():
        shutil.rmtree(output)
    metadata_path = output / "metadata.json"
    summary_path = output / "summary.csv"
    existing_metadata: dict[str, Any] | None = None
    if output.exists() and summary_path.exists() and not args.clean_output:
        if not args.resume:
            parser.error(
                "Output already contains completed jobs; use --resume or --clean-output"
            )
        if not metadata_path.exists():
            parser.error("Cannot resume without metadata.json")
        existing_metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        if existing_metadata.get("design_signature") != signature:
            parser.error(
                "Resume refused because the source config or execution code changed"
            )
        if existing_metadata.get("frozen_manifest_sha256") != manifest_sha256:
            parser.error("Resume refused because the frozen manifest changed")
    (output / "pairs").mkdir(parents=True, exist_ok=True)
    (output / "base_traces").mkdir(exist_ok=True)
    (output / "approximate_fiber").mkdir(exist_ok=True)
    (output / "centered_action").mkdir(exist_ok=True)
    (output / "action_observability_phase").mkdir(exist_ok=True)
    now = datetime.now(timezone.utc).isoformat()
    metadata = {
        "created_at": (
            existing_metadata.get("created_at") if existing_metadata else now
        ),
        "updated_at": now,
        "config_path": str(config_path),
        "config": source_config,
        "effective_config": config,
        "design_signature": signature,
        "code_hashes": code_hashes,
        "frozen_manifest_path": None if manifest_path is None else str(manifest_path),
        "frozen_manifest_sha256": manifest_sha256,
        "resume_history": (
            list(existing_metadata.get("resume_history", [])) if existing_metadata else []
        ) + ([now] if args.resume else []),
    }
    with metadata_path.open("w", encoding="utf-8") as handle:
        json.dump(metadata, handle, indent=2, default=str)

    jobs = build_jobs(config)
    summaries: list[dict[str, Any]] = []
    completed: set[tuple[int, str, str]] = set()
    if args.resume and summary_path.exists():
        with summary_path.open("r", newline="", encoding="utf-8") as handle:
            summaries = list(csv.DictReader(handle))
        completed = {
            (int(row["seed"]), str(row["scenario"]), str(row["operator"]))
            for row in summaries
        }
        jobs = [
            job for job in jobs
            if (job.seed, job.scenario, job.operator.lower()) not in completed
        ]
    workers = max(1, int(args.workers))
    total_jobs = len(jobs) + len(completed)
    log(
        f"Running {len(jobs)} pending common-mode jobs with workers={workers}; "
        f"completed={len(completed)} total={total_jobs}"
    )

    def consume(
        index: int,
        result: tuple[
            dict[str, Any],
            list[dict[str, Any]],
            list[dict[str, Any]],
            list[dict[str, Any]],
            list[dict[str, Any]],
            list[dict[str, Any]],
        ],
    ) -> None:
        summary, pairs, base_trace, ladder, centered_actions, phase_rows = result
        summaries.append(summary)
        stem = job_stem(summary)
        write_rows(output / "pairs" / f"{stem}.csv", pairs)
        write_rows(output / "base_traces" / f"{stem}.csv", base_trace)
        write_rows(output / "approximate_fiber" / f"{stem}.csv", ladder)
        write_rows(output / "centered_action" / f"{stem}.csv", centered_actions)
        write_rows(
            output / "action_observability_phase" / f"{stem}.csv",
            phase_rows,
        )
        write_rows(output / "summary.csv", summaries)
        completed_index = len(completed) + index
        log(
            f"DONE [{completed_index}/{total_jobs}] {summary['operator']} {summary['scenario']} "
            f"seed={summary['seed']} pairs={summary['pair_events']} "
            f"ladder={summary['approximate_fiber_events']} "
            f"actions={summary['centered_action_events']} "
            f"phase={summary['action_observability_phase_events']} "
            f"audit+={summary['audit_plus_better_fraction']:.3f} "
            f"test={summary['endpoint_test_accuracy']:.4f}"
        )

    if workers == 1:
        for index, job in enumerate(jobs, start=1):
            log(
                f"START [{index}/{len(jobs)}] {job.operator} {job.scenario} "
                f"seed={job.seed}"
            )
            consume(index, run_job(config, job))
    else:
        context = mp.get_context("spawn")
        with futures.ProcessPoolExecutor(max_workers=workers, mp_context=context) as executor:
            pending = [executor.submit(run_job, config, job) for job in jobs]
            for index, future in enumerate(futures.as_completed(pending), start=1):
                consume(index, future.result())
    write_rows(output / "summary.csv", summaries)
    log(f"Wrote {output / 'summary.csv'}")


if __name__ == "__main__":
    main()
