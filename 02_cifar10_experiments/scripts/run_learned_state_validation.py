#!/usr/bin/env python3
"""Run the natural finite-step audit-loss validation protocol."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
import copy
from datetime import datetime, timezone
import hashlib
import itertools
import json
import multiprocessing as mp
from pathlib import Path
import random
import shutil
import sys
from typing import Any

import numpy as np
import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from controlcore.experiment import (  # noqa: E402
    configure_determinism,
    dirichlet_partition,
    evaluate,
    flatten_parameters,
    load_cifar,
    load_vector,
    seed_everything,
)
from controlcore.horizon_branches import (  # noqa: E402
    HorizonBranchParams,
    _apply_stack,
    _local_messages,
)
from controlcore.model import CifarResNet20GN  # noqa: E402


ELL_VALUES = (0.25, 0.5, 1.0, 2.0, 4.0, 8.0)
STATE_CE_THRESHOLD = float(np.log(10.0))
STATE_ACCURACY_THRESHOLDS = (0.35, 0.40, 0.50)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def tensor_hash(value: torch.Tensor) -> str:
    array = value.detach().cpu().contiguous().numpy()
    return hashlib.sha256(array.tobytes()).hexdigest()


def array_hash(values: np.ndarray) -> str:
    return hashlib.sha256(np.asarray(values, dtype=np.int64).tobytes()).hexdigest()


def object_hash(value: Any) -> str:
    """Hash nested replay state without depending on Python object addresses."""
    digest = hashlib.sha256()

    def update(item: Any) -> None:
        if isinstance(item, torch.Tensor):
            tensor = item.detach().cpu().contiguous()
            digest.update(b"tensor")
            digest.update(str(tensor.dtype).encode("ascii"))
            digest.update(json.dumps(list(tensor.shape)).encode("ascii"))
            digest.update(tensor.numpy().tobytes())
            return
        if isinstance(item, np.ndarray):
            array = np.ascontiguousarray(item)
            digest.update(b"ndarray")
            digest.update(str(array.dtype).encode("ascii"))
            digest.update(json.dumps(list(array.shape)).encode("ascii"))
            digest.update(array.tobytes())
            return
        if isinstance(item, dict):
            digest.update(b"dict")
            for key in sorted(item, key=str):
                update(str(key))
                update(item[key])
            return
        if isinstance(item, (list, tuple)):
            digest.update(b"sequence")
            for child in item:
                update(child)
            return
        digest.update(repr(item).encode("utf-8"))

    update(value)
    return digest.hexdigest()


def checkpoint_clone(value: Any) -> Any:
    """Clone replay state to CPU while preserving its nested structure."""
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().clone()
    if isinstance(value, np.ndarray):
        return value.copy()
    if isinstance(value, dict):
        return {key: checkpoint_clone(child) for key, child in value.items()}
    if isinstance(value, list):
        return [checkpoint_clone(child) for child in value]
    if isinstance(value, tuple):
        return tuple(checkpoint_clone(child) for child in value)
    return copy.deepcopy(value)


def capture_rng_state() -> dict[str, Any]:
    state: dict[str, Any] = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch_cpu": torch.get_rng_state().cpu().clone(),
    }
    if torch.cuda.is_available():
        state["torch_cuda"] = [item.cpu().clone() for item in torch.cuda.get_rng_state_all()]
    else:
        state["torch_cuda"] = []
    return state


def model_state_from_vector(template: torch.nn.Module, vector: torch.Tensor) -> dict[str, torch.Tensor]:
    model = copy.deepcopy(template).cpu()
    load_vector(model, vector)
    return {name: value.detach().cpu().clone() for name, value in model.state_dict().items()}


def write_replay_checkpoint(
    *,
    output_root: Path,
    summary: dict[str, Any],
    job: dict[str, Any],
    row: dict[str, Any],
    template: torch.nn.Module,
    global_vector: torch.Tensor,
    next_vector: torch.Tensor,
    history: list[torch.Tensor],
    innovation_stack: torch.Tensor,
    received_stack: torch.Tensor,
    stale_mean: torch.Tensor,
    stale_transverse: torch.Tensor,
    weights: torch.Tensor,
    selected: np.ndarray,
    delays: list[int],
    partitions: list[np.ndarray],
    server_state_before: dict[str, Any],
    server_state_after: dict[str, Any],
    rng_before_round: dict[str, Any],
    rng_after_messages: dict[str, Any],
    data: Any,
    u_vector: torch.Tensor,
    r_vector: torch.Tensor,
    u_step: torch.Tensor,
    r_step: torch.Tensor,
) -> tuple[str, str]:
    """Persist a self-contained pre-operator state for deterministic replay."""
    checkpoint_dir = output_root / "checkpoints"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    stem = f"{summary['operator']}_{summary['scenario']}_seed{summary['seed']}_round{row['round']}"
    path = checkpoint_dir / f"{stem}.pt"
    payload = {
        "schema_version": 1,
        "checkpoint_semantics": "pre_operator_round_state",
        "job": checkpoint_clone(job),
        "summary_identity": {
            "seed": int(summary["seed"]),
            "operator": str(summary["operator"]),
            "scenario": str(summary["scenario"]),
        },
        "trace_row": checkpoint_clone(row),
        "global_vector": checkpoint_clone(global_vector),
        "next_global_vector": checkpoint_clone(next_vector),
        "model_state_dict": model_state_from_vector(template, global_vector),
        "next_model_state_dict": model_state_from_vector(template, next_vector),
        # The protocol uses at most `delay` rounds of history.  Keeping the
        # required tail is sufficient for exact continuation and avoids
        # repeating the whole training trajectory in every snapshot.
        "history_tail": checkpoint_clone(history[-(int(job["delay"]) + 1):]),
        "history_length": int(len(history)),
        "innovation_stack": checkpoint_clone(innovation_stack),
        "received_stack": checkpoint_clone(received_stack),
        "stale_mean": checkpoint_clone(stale_mean),
        "stale_transverse": checkpoint_clone(stale_transverse),
        "weights": checkpoint_clone(weights),
        "selected_clients": checkpoint_clone(np.asarray(selected, dtype=np.int64)),
        "delays": checkpoint_clone(np.asarray(delays, dtype=np.int64)),
        "partitions": checkpoint_clone(partitions),
        "server_state_before": checkpoint_clone(server_state_before),
        "server_state_after": checkpoint_clone(server_state_after),
        "rng_before_round": checkpoint_clone(rng_before_round),
        "rng_after_messages": checkpoint_clone(rng_after_messages),
        "u_vector": checkpoint_clone(u_vector),
        "r_vector": checkpoint_clone(r_vector),
        "u_step": checkpoint_clone(u_step),
        "r_step": checkpoint_clone(r_step),
        "audit_indices_hash": array_hash(data.audit_indices),
        "control_indices_hash": array_hash(data.probe_indices),
        "validation_indices_hash": array_hash(data.validation_indices),
        "train_indices_hash": array_hash(data.train_indices),
        "partition_hash": row["partition_hash"],
        "state_hashes": {
            "server_state_before": object_hash(server_state_before),
            "server_state_after": object_hash(server_state_after),
            "history_tail": object_hash(history[-(int(job["delay"]) + 1):]),
        },
    }
    torch.save(payload, path)
    return str(path), sha256_file(path)


def jsonable(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [jsonable(item) for item in value]
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        value = float(value)
    if isinstance(value, float):
        return value if np.isfinite(value) else None
    if isinstance(value, (np.bool_,)):
        return bool(value)
    return value


def code_paths() -> list[Path]:
    return [
        ROOT / "controlcore/experiment.py",
        ROOT / "controlcore/horizon_branches.py",
        ROOT / "controlcore/model.py",
        ROOT / "scripts/run_learned_state_validation.py",
    ]


def design_signature(config: dict[str, Any]) -> tuple[str, dict[str, str]]:
    hashes = {str(path.relative_to(ROOT)): sha256_file(path) for path in code_paths()}
    payload = json.dumps(
        {"config": config, "code_hashes": hashes}, sort_keys=True, default=str
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest(), hashes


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


def make_model(config: dict[str, Any]) -> torch.nn.Module:
    dataset = str(config["dataset"].get("name", "cifar10")).lower()
    if dataset != "cifar10":
        raise ValueError("The finite-step protocol currently supports CIFAR-10 only")
    train_cfg = config["training"]
    if str(train_cfg.get("model", "resnet20_gn")).lower() not in {
        "resnet20_gn", "resnet20", "cifar_resnet20"
    }:
        raise ValueError("The finite-step protocol is frozen to ResNet20GN")
    return CifarResNet20GN(
        num_classes=10,
        width=int(train_cfg.get("width", 16)),
        norm_groups=int(train_cfg.get("norm_groups", 8)),
    )


def weighted_centered_norm(stack: torch.Tensor, weights: torch.Tensor) -> float:
    mean = torch.sum(weights * stack, dim=0)
    centered = stack - mean
    return float(torch.sqrt(torch.sum(weights * centered.square())).item())


def finite_step_metrics(
    *,
    template: torch.nn.Module,
    global_vector: torch.Tensor,
    innovation_stack: torch.Tensor,
    received_stack: torch.Tensor,
    weights: torch.Tensor,
    pre_state: dict[str, Any],
    operator: str,
    server_cfg: dict[str, Any],
    data: Any,
    eval_cfg: dict[str, Any],
    scales: dict[str, float] | None,
    ell_values: list[float],
    eps: float,
    device: torch.device,
) -> dict[str, Any]:
    # Both calls are isolated copies of the same server pre-state.
    u_vector, _, u_step = _apply_stack(
        global_vector=global_vector,
        stack=innovation_stack,
        weights=weights,
        operator=operator,
        pre_state=pre_state,
        server_cfg=server_cfg,
        eps=eps,
    )
    r_vector, _, r_step = _apply_stack(
        global_vector=global_vector,
        stack=received_stack,
        weights=weights,
        operator=operator,
        pre_state=pre_state,
        server_cfg=server_cfg,
        eps=eps,
    )
    audit_cfg = {
        "batch_size": int(eval_cfg.get("audit_batch_size", eval_cfg.get("batch_size", 256))),
        "max_batches": eval_cfg.get("audit_max_batches"),
    }
    l0, _ = evaluate(
        template, global_vector, data.audit_probe,
        batch_size=audit_cfg["batch_size"], max_batches=audit_cfg["max_batches"], device=device,
    )
    lu, _ = evaluate(
        template, u_vector, data.audit_probe,
        batch_size=audit_cfg["batch_size"], max_batches=audit_cfg["max_batches"], device=device,
    )
    lr, _ = evaluate(
        template, r_vector, data.audit_probe,
        batch_size=audit_cfg["batch_size"], max_batches=audit_cfg["max_batches"], device=device,
    )
    control_l0, _ = evaluate(
        template, global_vector, data.control_probe,
        batch_size=audit_cfg["batch_size"], max_batches=audit_cfg["max_batches"], device=device,
    )
    control_lu, _ = evaluate(
        template, u_vector, data.control_probe,
        batch_size=audit_cfg["batch_size"], max_batches=audit_cfg["max_batches"], device=device,
    )
    m_u = float(l0 - lu)
    m_r = float(l0 - lr)
    delta_m = float(m_r - m_u)
    control_m_u = float(control_l0 - control_lu)
    rho = weighted_centered_norm(received_stack - innovation_stack, weights)
    sx_raw = weighted_centered_norm(innovation_stack, weights)
    sm_raw = abs(control_m_u)
    row: dict[str, Any] = {
        "l0": float(l0), "lu": float(lu), "lr": float(lr),
        "mu": m_u, "mr": m_r, "delta_m": delta_m,
        "control_l0": float(control_l0), "control_lu": float(control_lu),
        "control_mu": control_m_u,
        "rho": rho, "sx_raw": sx_raw, "sm_raw": sm_raw,
        "u_step_norm": float(torch.linalg.norm(u_step).item()),
        "r_step_norm": float(torch.linalg.norm(r_step).item()),
        "u_step_hash": tensor_hash(u_step), "r_step_hash": tensor_hash(r_step),
        "u_r_step_difference_norm": float(torch.linalg.norm(u_step - r_step).item()),
    }
    if scales is None:
        for ell in ell_values:
            row[f"b_ell_{ell:g}"] = float("nan")
            row[f"normalized_b_ell_{ell:g}"] = float("nan")
    else:
        sx = float(scales["s_x"])
        sm = float(scales["s_M"])
        row["s_x"] = sx
        row["s_M"] = sm
        for ell in ell_values:
            bound = 0.5 * max(0.0, abs(delta_m) - ell * (sm / max(sx, eps)) * rho)
            row[f"b_ell_{ell:g}"] = float(bound)
            row[f"normalized_b_ell_{ell:g}"] = float(bound / max(sm, eps))
    return row


def run_job(
    config: dict[str, Any],
    job: dict[str, Any],
    output_root: str | Path | None = None,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    seed_everything(job["seed"])
    train_cfg = config["training"]
    device = torch.device(str(train_cfg["device"]))
    configure_determinism(bool(train_cfg.get("deterministic", True)))
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(f"CUDA requested but unavailable: {device}")
    data = load_cifar(config["dataset"])
    partitions = dirichlet_partition(
        data.labels, data.train_indices,
        clients=int(config["partition"]["clients"]),
        alpha=float(job["dirichlet_alpha"]), seed=int(job["seed"]),
        min_examples=int(config["partition"].get("min_examples_per_client", 20)),
    )
    template = make_model(config)
    global_vector = flatten_parameters(template)
    history = [global_vector.clone()]
    server_state: dict[str, Any] = {}
    params = HorizonBranchParams(**job)
    operator = str(job["operator"]).lower()
    proximal_mu = float(config.get("federated", {}).get("fedprox_mu", 0.01)) if operator == "fedprox" else 0.0
    protocol_cfg = config["protocol"]
    audit_cfg = config["finite_step"]
    check_interval = int(audit_cfg.get("audit_interval", 5))
    ell_values = [float(x) for x in audit_cfg.get("ell_values", ELL_VALUES)]
    scale_file = audit_cfg.get("scale_file")
    scales = None
    if scale_file:
        path = Path(str(scale_file))
        if not path.is_absolute():
            path = Path.cwd() / path
        scales_payload = json.loads(path.read_text(encoding="utf-8"))
        scales = scales_payload.get("scales", scales_payload)[operator]
    trace: list[dict[str, Any]] = []
    audit_enabled = bool(audit_cfg.get("audit_enabled", True))
    max_decomp = 0.0
    max_sync_r_error = 0.0
    response_rounds = 0
    replay_checkpoint_count = 0
    validation_history: list[dict[str, Any]] = []
    replay_checkpoint_rounds = {
        int(x) for x in audit_cfg.get("replay_checkpoint_rounds", [])
    }
    for round_index in range(int(job["rounds"])):
        rng_before_round = capture_rng_state()
        messages = _local_messages(
            template=template, data=data, partitions=partitions,
            global_vector=global_vector, history=history, params=params,
            config=config, round_index=round_index, proximal_mu=proximal_mu,
            device=device,
        )
        rng_after_messages = capture_rng_state()
        innovation_stack = messages["innovation_stack"]
        received_stack = messages["received_stack"]
        weights = messages["weights"]
        stale_stack = messages["stale_transverse"] + messages["stale_mean"].unsqueeze(0)
        decomp_error = float(torch.linalg.norm(received_stack - innovation_stack - stale_stack).item())
        max_decomp = max(max_decomp, decomp_error)
        pre_state = json.loads(json.dumps({})) if False else server_state
        # _apply_stack deep-copies the state internally; the natural R call is the only committed call.
        next_vector, next_state, r_step = _apply_stack(
            global_vector=global_vector, stack=received_stack, weights=weights,
            operator=operator, pre_state=pre_state,
            server_cfg=config.get("server_optimizer", {}), eps=float(config.get("eps", 1e-12)),
        )
        checkpoint = ((round_index + 1) % check_interval == 0) or (round_index + 1 == int(job["rounds"]))
        save_replay_checkpoint = bool(
            audit_cfg.get("save_replay_checkpoints", False)
            and int(round_index + 1) in replay_checkpoint_rounds
        )
        row: dict[str, Any] = {
            "seed": int(job["seed"]), "operator": operator,
            "scenario": str(job["scenario"]), "round": int(round_index + 1),
            "selected_clients": ";".join(str(int(x)) for x in messages["selected"]),
            "delays": ";".join(str(int(x)) for x in messages["delays"]),
            "selection_hash": hashlib.sha256(
                ";".join(str(int(x)) for x in messages["selected"]).encode("ascii")
            ).hexdigest(),
            "schedule_hash": messages["schedule_hash"],
            "partition_hash": hashlib.sha256(
                b"".join(np.asarray(partition, dtype=np.int64).tobytes() for partition in partitions)
            ).hexdigest(),
            "innovation_stack_hash": tensor_hash(innovation_stack),
            "received_stack_hash": tensor_hash(received_stack),
            "global_before_hash": tensor_hash(global_vector),
            "r_step_hash": tensor_hash(r_step),
            "delayed_clients": int(sum(int(x) > 0 for x in messages["delays"])),
            "decomposition_error": decomp_error,
            "checkpoint": int(checkpoint),
            "audit_enabled": int(audit_enabled),
            "audit_evaluated": 0,
            "save_replay_checkpoint": int(save_replay_checkpoint),
        }
        if checkpoint:
            validation_loss, validation_accuracy = evaluate(
                template,
                global_vector,
                data.validation,
                batch_size=int(config["evaluation"].get("validation_batch_size", 256)),
                max_batches=config["evaluation"].get("validation_max_batches"),
                device=device,
            )
            validation_examples = len(data.validation)
            current_state = bool(
                validation_accuracy >= float(config["state_definition"]["primary_accuracy_threshold"])
                and validation_loss < float(config["state_definition"]["ce_threshold"])
            )
            validation_history.append({
                "round": int(round_index + 1),
                "loss": float(validation_loss),
                "accuracy": float(validation_accuracy),
                "current_state": int(current_state),
            })
            recent = validation_history[-3:]
            state_qualified_35 = int(
                len(recent) == 3 and all(bool(item["current_state"]) for item in recent)
            )
            state_qualified = {}
            for threshold in STATE_ACCURACY_THRESHOLDS:
                state_qualified[str(threshold)] = int(
                    len(recent) == 3
                    and all(
                        item["accuracy"] >= float(threshold)
                        and item["loss"] < float(config["state_definition"]["ce_threshold"])
                        for item in recent
                    )
                    )
            validation_history[-1].update({
                "state_qualified_35": int(state_qualified["0.35"]),
                "state_qualified_40": int(state_qualified["0.4"]),
                "state_qualified_50": int(state_qualified["0.5"]),
            })
            row.update({
                "validation_loss": float(validation_loss),
                "validation_accuracy": float(validation_accuracy),
                "validation_examples": int(validation_examples),
                "validation_current_state_35": int(current_state),
                "state_qualified_35": state_qualified["0.35"],
                "state_qualified_40": state_qualified["0.4"],
                "state_qualified_50": state_qualified["0.5"],
            })
        else:
            row.update({
                "validation_loss": float("nan"),
                "validation_accuracy": float("nan"),
                "validation_examples": 0,
                "validation_current_state_35": 0,
                "state_qualified_35": 0,
                "state_qualified_40": 0,
                "state_qualified_50": 0,
            })
        if checkpoint and audit_enabled:
            response_rounds += 1
            metrics = finite_step_metrics(
                template=template, global_vector=global_vector,
                innovation_stack=innovation_stack, received_stack=received_stack,
                weights=weights, pre_state=server_state, operator=operator,
                server_cfg=config.get("server_optimizer", {}), data=data,
                eval_cfg=config["evaluation"], scales=scales,
                ell_values=ell_values, eps=float(config.get("eps", 1e-12)), device=device,
            )
            row.update(metrics)
            row["audit_evaluated"] = 1
            if int(job["delay"]) == 0:
                max_sync_r_error = max(max_sync_r_error, abs(float(metrics["lr"]) - float(metrics["lu"])))
        else:
            for name in ["l0", "lu", "lr", "mu", "mr", "delta_m", "control_l0", "control_lu", "control_mu", "rho", "sx_raw", "sm_raw"]:
                row[name] = float("nan")
        if save_replay_checkpoint:
            if output_root is None:
                raise ValueError("output_root is required when replay checkpoints are enabled")
            u_vector, _, u_step = _apply_stack(
                global_vector=global_vector, stack=innovation_stack, weights=weights,
                operator=operator, pre_state=server_state,
                server_cfg=config.get("server_optimizer", {}),
                eps=float(config.get("eps", 1e-12)),
            )
            r_vector, _, replay_r_step = _apply_stack(
                global_vector=global_vector, stack=received_stack, weights=weights,
                operator=operator, pre_state=server_state,
                server_cfg=config.get("server_optimizer", {}),
                eps=float(config.get("eps", 1e-12)),
            )
            if not torch.equal(replay_r_step, r_step):
                raise RuntimeError("Replay checkpoint R-step differs from committed natural step")
            checkpoint_path, checkpoint_sha256 = write_replay_checkpoint(
                output_root=Path(output_root), summary={
                    "seed": int(job["seed"]), "operator": operator,
                    "scenario": str(job["scenario"]),
                }, job=job, row=row, template=template,
                global_vector=global_vector, next_vector=next_vector,
                history=history, innovation_stack=innovation_stack,
                received_stack=received_stack,
                stale_mean=messages["stale_mean"],
                stale_transverse=messages["stale_transverse"],
                weights=weights, selected=messages["selected"],
                delays=messages["delays"], partitions=partitions,
                server_state_before=server_state,
                server_state_after=next_state,
                rng_before_round=rng_before_round,
                rng_after_messages=rng_after_messages, data=data,
                u_vector=u_vector, r_vector=r_vector,
                u_step=u_step, r_step=replay_r_step,
            )
            row["replay_checkpoint_path"] = checkpoint_path
            row["replay_checkpoint_sha256"] = checkpoint_sha256
            replay_checkpoint_count += 1
        trace.append(row)
        global_vector = next_vector
        server_state = next_state
        history.append(global_vector.clone())
    summary = {
        "seed": int(job["seed"]), "operator": operator, "scenario": str(job["scenario"]),
        "rounds": int(job["rounds"]), "delay": int(job["delay"]),
        "audit_enabled": int(audit_enabled), "audit_checkpoints": response_rounds,
        "max_decomposition_error": max_decomp,
        "max_sync_r_loss_error": max_sync_r_error,
        "replay_checkpoint_count": replay_checkpoint_count,
        "replay_checkpoint_rounds": sorted(replay_checkpoint_rounds),
        "final_global_hash": tensor_hash(global_vector),
        "partition_hash": trace[0]["partition_hash"],
        "audit_examples": len(data.audit_probe), "control_examples": len(data.control_probe),
        "audit_indices_hash": array_hash(data.audit_indices),
        "control_indices_hash": array_hash(data.probe_indices),
        "validation_indices_hash": array_hash(data.validation_indices),
        "train_indices_hash": array_hash(data.train_indices),
        "max_batches_audit": config["evaluation"].get("audit_max_batches"),
        "validation_checkpoints": len(validation_history),
        "state_qualified_35_points": int(sum(
            int(item.get("state_qualified_35", 0))
            for item in validation_history
            if int(item["round"]) >= 85
        )),
        "state_qualified_40_points": int(sum(
            int(item.get("state_qualified_40", 0))
            for item in validation_history
            if int(item["round"]) >= 85
        )),
        "state_qualified_50_points": int(sum(
            int(item.get("state_qualified_50", 0))
            for item in validation_history
            if int(item["round"]) >= 85
        )),
        "final_validation_loss": float(validation_history[-1]["loss"]) if validation_history else float("nan"),
        "final_validation_accuracy": float(validation_history[-1]["accuracy"]) if validation_history else float("nan"),
        "best_validation_accuracy": float(max((item["accuracy"] for item in validation_history), default=float("nan"))),
    }
    return summary, trace


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--device", default=None)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--clean-output", action="store_true")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    config_path = Path(args.config).resolve()
    source_config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    signature, hashes = design_signature(source_config)
    config = json.loads(json.dumps(source_config))
    if args.device:
        config["training"]["device"] = args.device
    output = Path(args.out).resolve()
    if args.clean_output and args.resume:
        parser.error("--clean-output and --resume are mutually exclusive")
    if args.clean_output and output.exists():
        shutil.rmtree(output)
    output.mkdir(parents=True, exist_ok=True)
    (output / "traces").mkdir(exist_ok=True)
    (output / "checkpoints").mkdir(exist_ok=True)
    metadata = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "config_path": str(config_path), "config": source_config,
        "effective_config": config, "design_signature": signature,
        "code_hashes": hashes, "workers": int(args.workers),
        "replay_checkpoint_schema_version": 1,
        "replay_checkpoint_enabled": bool(source_config["finite_step"].get("save_replay_checkpoints", False)),
        "replay_checkpoint_rounds": [
            int(value) for value in source_config["finite_step"].get("replay_checkpoint_rounds", [])
        ],
    }
    metadata_path = output / "metadata.json"
    if args.resume and metadata_path.exists():
        previous_metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        if previous_metadata.get("design_signature") != signature:
            if previous_metadata.get("config") != source_config:
                parser.error("Existing output has a different frozen configuration; refusing to resume")
            metadata["resumed_from_design_signature"] = previous_metadata.get("design_signature")
            metadata["resume_design_signature"] = signature
            metadata["resume_note"] = "Runner implementation changed after the partial batch; frozen configuration matched."
            metadata_path.write_text(json.dumps(metadata, indent=2, default=str), encoding="utf-8")
    else:
        metadata_path.write_text(json.dumps(metadata, indent=2, default=str), encoding="utf-8")
    jobs = build_jobs(config)
    expected = int(source_config["protocol"]["expected_jobs"])
    if len(jobs) != expected:
        parser.error(f"Config creates {len(jobs)} jobs but expected_jobs={expected}")
    summaries: list[dict[str, Any]] = []
    completed_keys: set[tuple[int, str, str]] = set()
    summary_path = output / "summary.csv"
    if args.resume and summary_path.exists():
        with summary_path.open(newline="", encoding="utf-8") as handle:
            for previous in csv.DictReader(handle):
                previous_summary = {
                    key: (int(value) if key in {"seed", "rounds", "delay", "audit_enabled", "audit_checkpoints", "replay_checkpoint_count"} else value)
                    for key, value in previous.items()
                }
                summaries.append(previous_summary)
                completed_keys.add((
                    int(previous["seed"]), str(previous["operator"]), str(previous["scenario"])
                ))
    pending_jobs = [
        job for job in jobs
        if (int(job["seed"]), str(job["operator"]), str(job["scenario"])) not in completed_keys
    ]

    def consume(result: tuple[dict[str, Any], list[dict[str, Any]]]) -> None:
        summary, trace = result
        summaries.append(summary)
        path = output / "traces" / f"{summary['operator']}_{summary['scenario']}_seed{summary['seed']}.csv"
        with path.open("w", newline="", encoding="utf-8") as handle:
            fieldnames = list(dict.fromkeys(
                field for row in trace for field in row.keys()
            ))
            writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
            writer.writeheader(); writer.writerows(trace)
        with summary_path.open("w", newline="", encoding="utf-8") as handle:
            rows = sorted(summaries, key=lambda item: (int(item["seed"]), str(item["operator"]), str(item["scenario"])))
            writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
            writer.writeheader(); writer.writerows(rows)
        print(f"DONE {summary['operator']} {summary['scenario']} seed={summary['seed']}", flush=True)

    print(
        f"Running {len(pending_jobs)} pending jobs ({len(jobs) - len(pending_jobs)} already complete) "
        f"with workers={args.workers}",
        flush=True,
    )
    if args.workers == 1:
        for job in pending_jobs:
            consume(run_job(config, job, output))
    else:
        with ProcessPoolExecutor(max_workers=args.workers, mp_context=mp.get_context("spawn")) as executor:
            futures = [executor.submit(run_job, config, job, output) for job in pending_jobs]
            for future in as_completed(futures):
                consume(future.result())
    print(f"Wrote {output / 'summary.csv'}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
