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

import numpy as np
import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from controlcore.decentralized_signed_margin import aggregate_sufficient_margin  # noqa: E402
from controlcore.decentralized_task_bit import split_client_validation_partitions  # noqa: E402
from controlcore.experiment import (  # noqa: E402
    configure_determinism,
    dirichlet_partition,
    evaluate,
    flatten_parameters,
    load_cifar,
    seed_everything,
)
from controlcore.horizon_branches import _apply_stack, _local_messages  # noqa: E402
from controlcore.horizon_branches import HorizonBranchParams  # noqa: E402
from controlcore.accuracy_aligned_aggregation import _make_model  # noqa: E402
from controlcore.phase_performance import _tensor_hash  # noqa: E402
from controlcore.response_state_aggregation import (  # noqa: E402
    _client_candidate_losses,
    rotating_response_indices,
)
from controlcore.staleness_weight_headroom import staleness_adjusted_weights  # noqa: E402


OPERATORS = ["fedavg", "fedprox", "fedadam"]


def log(message: str) -> None:
    print(f"[{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}] {message}", flush=True)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def code_paths() -> list[Path]:
    return [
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
        ROOT / "scripts/run_natural_crossing_prospective.py",
    ]


def design_signature(config: dict[str, Any]) -> tuple[str, dict[str, str]]:
    hashes = {str(path.relative_to(ROOT)): sha256_file(path) for path in code_paths()}
    encoded = json.dumps({"config": config, "code_hashes": hashes}, sort_keys=True, default=str).encode()
    return hashlib.sha256(encoded).hexdigest(), hashes


def build_jobs(config: dict[str, Any]) -> list[dict[str, Any]]:
    experiment = config["experiment"]
    return [
        {
            "seed": int(seed),
            "operator": str(operator),
            "scenario": str(scenario["name"]),
            "dirichlet_alpha": float(scenario["dirichlet_alpha"]),
            "learning_rate": float(scenario.get("learning_rate", experiment["learning_rate"])),
            "local_epochs": int(scenario.get("local_epochs", experiment["local_epochs"])),
            "client_fraction": float(scenario["client_fraction"]),
            "delay": int(scenario.get("delay", 0)),
            "rounds": int(scenario.get("rounds", experiment["rounds"])),
        }
        for seed, operator, scenario in itertools.product(
            experiment["seeds"], experiment["operators"], experiment["scenarios"]
        )
    ]


def job_stem(job: dict[str, Any]) -> str:
    return f"{job['operator']}_{job['scenario']}_seed{job['seed']}"


def _candidate_response(
    *, template: torch.nn.Module, data: Any, candidates: dict[str, tuple[torch.Tensor, dict[str, Any], torch.Tensor]],
    no_op: torch.Tensor, response_indices: list[np.ndarray], population_sizes: np.ndarray,
    samples: int, confidence: float, device: torch.device,
) -> dict[str, float]:
    vectors = {"noop": no_op, **{name: value[0] for name, value in candidates.items()}}
    losses = {
        name: _client_candidate_losses(
            template=template, vector=vector, data=data,
            client_indices=response_indices, device=device,
        )
        for name, vector in vectors.items()
    }
    out: dict[str, float] = {}
    for name in ["natural", "static"]:
        gains = losses["noop"] - losses[name]
        client_means = gains.mean(axis=1)
        client_ses = gains.std(axis=1, ddof=1) / np.sqrt(samples)
        aggregate = aggregate_sufficient_margin(
            client_means, client_ses, population_sizes,
            samples_per_client=samples,
            confidence=confidence,
        )
        out[f"task_gain_{name}"] = float(aggregate["mean"])
        out[f"task_gain_{name}_se"] = float(aggregate["se"])
        out[f"task_gain_{name}_lcb"] = float(aggregate["lcb"])
    return out


def run_job(config: dict[str, Any], job: dict[str, Any]) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    seed_everything(job["seed"])
    job_params = HorizonBranchParams(**job)
    train_cfg = config["training"]
    response_cfg = config["natural_crossing"]
    eps = float(config.get("eps", 1e-12))
    device = torch.device(str(train_cfg["device"]))
    configure_determinism(bool(train_cfg.get("deterministic", True)))
    data = load_cifar(config["dataset"])
    full_partitions = dirichlet_partition(
        data.labels, data.train_indices,
        clients=int(config["partition"]["clients"]),
        alpha=float(job["dirichlet_alpha"]), seed=int(job["seed"]),
        min_examples=int(config["partition"].get("min_examples_per_client", 10)),
    )
    partitions, response_pool = split_client_validation_partitions(
        full_partitions,
        validation_examples=int(response_cfg["response_pool_size"]),
        seed=int(response_cfg.get("response_seed", 2026090111)) + int(job["seed"]) * 101,
    )
    template = _make_model(config)
    global_vector = flatten_parameters(template)
    history = [global_vector.clone()]
    server_state: dict[str, Any] = {}
    operator = str(job["operator"]).lower()
    if operator not in OPERATORS:
        raise ValueError(f"Unsupported operator: {operator}")
    proximal_mu = float(config.get("federated", {}).get("fedprox_mu", 0.01)) if operator == "fedprox" else 0.0
    fixed_theta = float(response_cfg.get("fixed_theta", 0.5))
    samples = int(response_cfg["response_examples_per_client"])
    confidence = float(response_cfg.get("response_confidence", 0.95))
    population_sizes = np.asarray([len(train) + len(response) for train, response in zip(partitions, response_pool, strict=True)], dtype=float)
    response_partition_hash = hashlib.sha256()
    overlap = 0
    for client_id, (train, response) in enumerate(zip(partitions, response_pool, strict=True)):
        response_partition_hash.update(f"{client_id}:".encode("ascii"))
        response_partition_hash.update(np.asarray(response, dtype=np.int64).tobytes())
        overlap += len(set(map(int, train)) & set(map(int, response)))

    trace: list[dict[str, Any]] = []
    delayed_rounds = 0
    response_rounds = 0
    near_fiber_rounds = 0
    crossing_rounds = 0
    natural_better_rounds = 0
    static_better_rounds = 0
    total_response_examples = 0
    total_local_examples = 0
    max_decomposition_error = 0.0
    validation_points: list[tuple[int, float, float]] = []
    for round_index in range(int(job["rounds"])):
        messages = _local_messages(
            template=template, data=data, partitions=partitions,
            global_vector=global_vector, history=history, params=job_params,
            config=config, round_index=round_index, proximal_mu=proximal_mu,
            device=device,
        )
        total_local_examples += int(messages["local_examples"])
        stale_reconstructed = messages["stale_mean"].unsqueeze(0) + messages["stale_transverse"]
        max_decomposition_error = max(
            max_decomposition_error,
            float(torch.linalg.norm(
                stale_reconstructed - messages["received_stack"] + messages["innovation_stack"]
            ).item()),
        )
        delayed_clients = int(sum(int(value) > 0 for value in messages["delays"]))
        delayed_rounds += int(delayed_clients > 0)
        common_norm = float(torch.linalg.norm(messages["stale_mean"]).item())
        transverse_norm = float(torch.sqrt(torch.sum(messages["weights"] * messages["stale_transverse"].square())).item())
        centered_monitor_norm = float(torch.sqrt(torch.sum(
            messages["weights"] * (
                messages["received_stack"] - messages["received_mean"].unsqueeze(0)
            ).square()
        )).item())
        fiber_ratio = transverse_norm / (common_norm + eps)
        near_fiber = int(
            delayed_clients > 0
            and common_norm > eps
            and fiber_ratio <= float(config["protocol"]["near_fiber_ratio_threshold"])
        )
        near_fiber_rounds += near_fiber
        natural_vector, natural_state, natural_step = _apply_stack(
            global_vector=global_vector, stack=messages["received_stack"],
            weights=messages["weights"], operator=operator,
            pre_state=server_state,
            server_cfg=config.get("server_optimizer", {}), eps=eps,
        )
        static_weights = staleness_adjusted_weights(
            messages["weights"], messages["delays"], fixed_theta, eps=eps
        )
        static_vector, static_state, static_step = _apply_stack(
            global_vector=global_vector, stack=messages["received_stack"],
            weights=static_weights, operator=operator,
            pre_state=server_state,
            server_cfg=config.get("server_optimizer", {}), eps=eps,
        )
        response_values = {
            "task_gain_natural": float("nan"), "task_gain_natural_se": float("nan"),
            "task_gain_natural_lcb": float("nan"), "task_gain_static": float("nan"),
            "task_gain_static_se": float("nan"), "task_gain_static_lcb": float("nan"),
        }
        crossing = 0
        if delayed_clients > 0:
            response_rounds += 1
            round_indices = [
                rotating_response_indices(
                    values, samples=samples, round_index=round_index,
                    seed=int(response_cfg.get("response_seed", 2026090111))
                    + int(job["seed"]) * 101 + client_id * 10_007,
                )
                for client_id, values in enumerate(response_pool)
            ]
            response_values = _candidate_response(
                template=template, data=data,
                candidates={
                    "natural": (natural_vector, natural_state, natural_step),
                    "static": (static_vector, static_state, static_step),
                }, no_op=global_vector, response_indices=round_indices,
                population_sizes=population_sizes, samples=samples,
                confidence=confidence, device=device,
            )
            total_response_examples += len(partitions) * samples * 3
            natural_gain = response_values["task_gain_natural"]
            static_gain = response_values["task_gain_static"]
            floor = float(config["protocol"]["response_gain_floor"])
            natural_resolved = abs(natural_gain) >= floor
            static_resolved = abs(static_gain) >= floor
            crossing = int(natural_resolved and static_resolved and natural_gain * static_gain < 0.0)
            crossing_rounds += crossing
            natural_better_rounds += int(static_resolved and static_gain < -floor)
            static_better_rounds += int(natural_resolved and static_gain > floor)
        if round_index % max(1, int(config["evaluation"].get("interval", 5))) == 0 or round_index == int(job["rounds"]) - 1:
            loss, accuracy = evaluate(
                template, natural_vector, data.validation,
                batch_size=int(config["evaluation"].get("batch_size", 256)),
                max_batches=config["evaluation"].get("max_validation_batches"),
                device=device,
            )
            validation_points.append((round_index, float(loss), float(accuracy)))
        trace.append({
            "dataset": str(config["dataset"].get("name", "cifar10")),
            "model": str(train_cfg.get("model", "resnet8")),
            "seed": int(job["seed"]), "operator": operator,
            "scenario": str(job["scenario"]), "round": round_index,
            "communication_round": round_index + 1,
            "schedule_hash": messages["schedule_hash"],
            "delayed_clients": delayed_clients,
            "common_stale_norm": common_norm,
            "transverse_stale_norm": transverse_norm,
            "natural_fiber_ratio": fiber_ratio,
            "stale_common_energy_fraction": common_norm**2 / (common_norm**2 + transverse_norm**2 + eps),
            "centered_monitor_norm": centered_monitor_norm,
            "candidate_monitor_distance": 0.0,
            "natural_action_committed": 1,
            "near_fiber": near_fiber, "response_evaluated": int(delayed_clients > 0),
            "natural_task_gain": response_values["task_gain_natural"],
            "static_task_gain": response_values["task_gain_static"],
            "natural_task_gain_lcb": response_values["task_gain_natural_lcb"],
            "static_task_gain_lcb": response_values["task_gain_static_lcb"],
            "task_crossing": crossing,
            "natural_step_norm": float(torch.linalg.norm(natural_step).item()),
            "static_step_norm": float(torch.linalg.norm(static_step).item()),
            "natural_model_sha256": _tensor_hash(natural_vector),
        })
        global_vector = natural_vector
        server_state = natural_state
        history.append(global_vector.clone())
    final_loss, final_accuracy = evaluate(
        template, global_vector, data.validation,
        batch_size=int(config["evaluation"].get("batch_size", 256)),
        max_batches=config["evaluation"].get("max_validation_batches"), device=device,
    )
    x = np.asarray([point[0] for point in validation_points], dtype=float)
    loss_values = np.asarray([point[1] for point in validation_points], dtype=float)
    acc_values = np.asarray([point[2] for point in validation_points], dtype=float)
    span = max(1.0, float(x[-1] - x[0]))
    summary = {
        "dataset": str(config["dataset"].get("name", "cifar10")),
        "model": str(train_cfg.get("model", "resnet8")), "seed": int(job["seed"]),
        "operator": operator, "scenario": str(job["scenario"]),
        "rounds": int(job["rounds"]), "fixed_theta": fixed_theta,
        "initial_model_sha256": _tensor_hash(history[0]),
        "final_model_sha256": _tensor_hash(global_vector),
        "response_partition_sha256": response_partition_hash.hexdigest(),
        "response_overlap": int(overlap), "delayed_rounds": delayed_rounds,
        "response_rounds": response_rounds, "near_fiber_rounds": near_fiber_rounds,
        "crossing_rounds": crossing_rounds,
        "natural_better_rounds": natural_better_rounds,
        "static_better_rounds": static_better_rounds,
        "total_response_examples": total_response_examples,
        "total_local_examples": total_local_examples,
        "response_example_ratio": total_response_examples / max(1, total_local_examples),
        "max_decomposition_error": max_decomposition_error,
        "final_validation_loss": float(final_loss),
        "final_validation_accuracy": float(final_accuracy),
        "validation_loss_auc": float(np.trapezoid(loss_values, x) / span),
        "validation_accuracy_auc": float(np.trapezoid(acc_values, x) / span),
    }
    return summary, trace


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
    if args.resume and args.clean_output:
        parser.error("--resume and --clean-output are mutually exclusive")
    config_path = Path(args.config).resolve()
    source_config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    if not bool(source_config.get("protocol", {}).get("prospective_natural_crossing", False)):
        parser.error("Configuration is not marked as prospective natural crossing")
    protocol = source_config["protocol"]
    manifest_path = None
    manifest_hash = None
    if bool(protocol.get("requires_frozen_manifest", False)) and not bool(
        protocol.get("portable", False)
    ):
        if not bool(protocol.get("frozen", False)) or args.frozen_manifest is None:
            parser.error("Formal natural-crossing jobs require a frozen manifest")
        manifest_path = Path(args.frozen_manifest).resolve()
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if sha256_file(config_path) != manifest.get("formal_config_sha256"):
            parser.error("Formal configuration does not match the frozen manifest")
        authenticated = {Path(name).resolve(): digest for name, digest in manifest.get("files", {}).items()}
        for path, digest in authenticated.items():
            if not path.exists() or sha256_file(path) != digest:
                parser.error(f"Frozen file is missing or changed: {path}")
        for path in code_paths():
            if authenticated.get(path.resolve()) != sha256_file(path):
                parser.error(f"Execution code is not authenticated: {path}")
        manifest_hash = sha256_file(manifest_path)
    config = copy.deepcopy(source_config)
    if args.device:
        config["training"]["device"] = args.device
    signature, hashes = design_signature(source_config)
    output = Path(args.out)
    if args.clean_output and output.exists():
        shutil.rmtree(output)
    output.mkdir(parents=True, exist_ok=True)
    summary_path = output / "summary.csv"
    metadata_path = output / "metadata.json"
    existing: dict[tuple[int, str, str], dict[str, Any]] = {}
    if args.resume and summary_path.exists():
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        if metadata.get("design_signature") != signature:
            parser.error("Resume refused because config or code changed")
        with summary_path.open("r", newline="", encoding="utf-8") as handle:
            for row in csv.DictReader(handle):
                existing[(int(row["seed"]), str(row["operator"]), str(row["scenario"]))] = row
    metadata = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "config_path": str(config_path), "config": source_config,
        "effective_config": config, "design_signature": signature,
        "code_hashes": hashes, "runtime_workers": int(args.workers),
        "frozen_manifest_path": None if manifest_path is None else str(manifest_path),
        "frozen_manifest_sha256": manifest_hash,
    }
    metadata_path.write_text(json.dumps(metadata, indent=2, default=str), encoding="utf-8")
    (output / "traces").mkdir(exist_ok=True)
    jobs = build_jobs(config)
    expected = int(source_config["protocol"]["expected_jobs"])
    if len(jobs) != expected:
        parser.error(f"Config creates {len(jobs)} jobs but expected_jobs={expected}")
    pending = []
    summaries: list[dict[str, Any]] = []
    for number, job in enumerate(jobs, 1):
        key = (job["seed"], job["operator"], job["scenario"])
        trace_path = output / "traces" / f"{job_stem(job)}.csv"
        if key in existing and trace_path.exists():
            with trace_path.open("r", newline="", encoding="utf-8") as handle:
                complete = sum(1 for _ in csv.DictReader(handle)) == int(job["rounds"])
            if complete:
                summaries.append(existing[key])
                log(f"SKIP [{number}/{len(jobs)}] {job['operator']} seed={job['seed']}")
                continue
        pending.append((number, job))
    log(f"Running {len(pending)} pending jobs out of {len(jobs)} with workers={args.workers}")

    def consume(number: int, result: tuple[dict[str, Any], list[dict[str, Any]]]) -> None:
        summary, trace = result
        summaries.append(summary)
        with (output / "traces" / f"{job_stem(summary)}.csv").open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(trace[0].keys()))
            writer.writeheader(); writer.writerows(trace)
        with summary_path.open("w", newline="", encoding="utf-8") as handle:
            rows = sorted(summaries, key=lambda row: (int(row["seed"]), str(row["operator"]), str(row["scenario"])))
            writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
            writer.writeheader(); writer.writerows(rows)
        log(f"DONE [{number}/{len(jobs)}] {summary['operator']} seed={summary['seed']} crossings={summary['crossing_rounds']}")

    if args.workers == 1:
        for number, job in pending:
            consume(number, run_job(config, job))
    else:
        with ProcessPoolExecutor(max_workers=args.workers, mp_context=mp.get_context("spawn")) as executor:
            futures = {executor.submit(run_job, config, job): number for number, job in pending}
            for future in as_completed(futures):
                consume(futures[future], future.result())
    if summaries:
        with summary_path.open("w", newline="", encoding="utf-8") as handle:
            rows = sorted(summaries, key=lambda row: (int(row["seed"]), str(row["operator"]), str(row["scenario"])))
            writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
            writer.writeheader(); writer.writerows(rows)
    log(f"Wrote {summary_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
