from __future__ import annotations

from dataclasses import dataclass
import hashlib
import math
from typing import Any

import numpy as np
import torch
from torch.utils.data import Subset

from .decentralized_signed_margin import aggregate_sufficient_margin
from .experiment import CifarData, configure_determinism, evaluate, flatten_parameters, seed_everything
from .horizon_branches import _apply_stack
from .model import make_cifar_model
from .phase_performance import _tensor_hash, split_direction_safety_probe
from .selective_refresh import _local_messages, _refreshed_stack
from .shadow_commit import lower_confidence_bound, paired_loss_gain, split_probe_shards


PULSE_RESPONSE_COLUMNS = [
    "dataset", "model", "seed", "operator", "scenario", "pulse_event_id",
    "pulse_round", "horizon", "horizon_rounds", "audit_gain", "audit_se",
    "audit_lcb", "audit_ucb", "sign_positive", "half_retained",
    "control_audit_loss", "pulse_audit_loss", "control_audit_accuracy",
    "pulse_audit_accuracy", "control_model_sha256", "pulse_model_sha256",
    "schedule_pair_exact",
]


@dataclass(frozen=True)
class SufficientMarginPulseParams:
    scenario: str
    seed: int
    dirichlet_alpha: float
    learning_rate: float
    local_epochs: int
    client_fraction: float
    delay: int
    rounds: int
    operator: str
    pulse_event_id: int
    pulse_round: int
    source_schedule_hash: str
    source_response_lcb: float
    source_audit_gain: float


def _evaluate_pair(
    *,
    template: torch.nn.Module,
    control_vector: torch.Tensor,
    pulse_vector: torch.Tensor,
    dataset: torch.utils.data.Dataset[Any],
    batch_size: int,
    max_batches: int | None,
    device: torch.device,
    z_value: float,
) -> dict[str, float]:
    values = paired_loss_gain(
        template=template, natural_vector=control_vector,
        candidate_vector=pulse_vector, dataset=dataset,
        batch_size=batch_size, max_batches=max_batches, device=device,
    )
    gain, se, lcb = lower_confidence_bound(values, z_value)
    return {
        "gain": float(gain), "se": float(se), "lcb": float(lcb),
        "ucb": float(gain + z_value * se),
    }


def run_sufficient_margin_pulse_cifar(
    *,
    data: CifarData,
    partitions: list[np.ndarray],
    local_validation_indices: list[np.ndarray],
    params: SufficientMarginPulseParams,
    config: dict[str, Any],
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    seed_everything(params.seed)
    train_cfg = config["training"]
    pulse_cfg = config["sufficient_margin_pulse"]
    probe_cfg = config["probe"]
    eps = float(config.get("eps", 1e-12))
    device = torch.device(str(train_cfg["device"]))
    configure_determinism(bool(train_cfg.get("deterministic", True)))
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(f"CUDA requested but unavailable: {device}")
    operator = str(params.operator).lower()
    if operator not in {"fedavg", "fedprox", "fedadam"}:
        raise ValueError("Unsupported federated operator")
    if not 1 <= int(params.pulse_round) <= int(params.rounds):
        raise ValueError("pulse_round lies outside the training horizon")
    clients = len(partitions)
    samples = int(pulse_cfg["samples_per_client"])
    if clients != int(config["partition"]["clients"]):
        raise ValueError("Pulse client count differs from the frozen interface")
    if min(len(values) for values in local_validation_indices) < samples:
        raise ValueError("Local validation partitions are too small")
    proximal_mu = (
        float(config.get("federated", {}).get("fedprox_mu", 0.01))
        if operator == "fedprox" else 0.0
    )
    measurement_rounds = [int(value) for value in pulse_cfg["measurement_rounds"]]
    if params.pulse_round not in measurement_rounds:
        raise ValueError("Pulse round is not a frozen measurement round")
    expected_event_id = measurement_rounds.index(int(params.pulse_round)) + 1
    if int(params.pulse_event_id) != expected_event_id:
        raise ValueError("Pulse event id and communication round disagree")
    pulse_index = int(params.pulse_round) - 1
    horizons = sorted(set(int(value) for value in pulse_cfg["horizons"]))
    if not horizons or horizons[0] != 0:
        raise ValueError("Pulse horizons must include zero")
    remaining_rounds = int(params.rounds) - int(params.pulse_round)
    if max(horizons) > remaining_rounds:
        raise ValueError("Pulse horizon exceeds the remaining training rounds")
    audit_z = float(pulse_cfg.get("audit_z_value", 1.96))
    confidence = float(pulse_cfg.get("lcb_confidence", 0.95))
    minimum_lcb = float(pulse_cfg.get("minimum_lcb", 0.0))
    source_atol = float(pulse_cfg.get("source_match_atol", 2e-6))

    selection_pool, confirmation_pool = split_direction_safety_probe(
        data.control_probe,
        direction_fraction=float(probe_cfg.get("selection_fraction", 0.5)),
        seed=int(probe_cfg.get("split_seed", 2026082211)),
        labels=np.asarray(data.labels[data.probe_indices], dtype=np.int64),
    )
    selection_shards = split_probe_shards(
        selection_pool, shards=len(measurement_rounds),
        seed=int(probe_cfg.get("selection_shard_seed", 2026082212)),
    )
    confirmation_shards = split_probe_shards(
        confirmation_pool, shards=len(measurement_rounds),
        seed=int(probe_cfg.get("confirmation_shard_seed", 2026082213)),
    )
    local_train_overlap = sum(
        len(set(int(value) for value in train).intersection(
            int(value) for value in validation
        ))
        for train, validation in zip(partitions, local_validation_indices, strict=True)
    )
    population_sizes = np.asarray([
        len(train) + len(validation)
        for train, validation in zip(partitions, local_validation_indices, strict=True)
    ], dtype=float)
    local_eval_indices = [
        int(index)
        for client_id in range(clients)
        for index in local_validation_indices[client_id][:samples]
    ]
    validation_digest = hashlib.sha256()
    for client_id in range(clients):
        validation_digest.update(f"{client_id}:".encode("ascii"))
        validation_digest.update(
            np.asarray(local_validation_indices[client_id][:samples], dtype=np.int64).tobytes()
        )
    local_validation_hash = validation_digest.hexdigest()
    dataset_name = str(config["dataset"].get("name", "cifar10")).lower()
    model_name = str(train_cfg.get("model", "resnet8")).lower()
    template = make_cifar_model(
        model=model_name,
        num_classes=10 if dataset_name == "cifar10" else 100,
        width=int(train_cfg.get("width", 16)),
        norm_groups=int(train_cfg.get("norm_groups", 8)),
    )
    vector = flatten_parameters(template)
    history = [vector.clone()]
    server_state: dict[str, Any] = {}
    total_pre_steps = 0
    total_pre_examples = 0
    max_replay_error = 0.0
    source_schedule_exact = False
    source_response_error = float("nan")
    source_audit_error = float("nan")
    immediate_gain = float("nan")
    immediate_candidate_delta_norm = float("nan")
    immediate_response_lcb = float("nan")
    immediate_positive_clients = 0

    control: dict[str, Any] | None = None
    pulse: dict[str, Any] | None = None
    response_rows: list[dict[str, Any]] = []

    def record_response(horizon: str, horizon_rounds: int, schedule_exact: bool) -> None:
        if control is None or pulse is None:
            raise RuntimeError("Pulse branches have not been initialized")
        pair = _evaluate_pair(
            template=template,
            control_vector=control["vector"], pulse_vector=pulse["vector"],
            dataset=data.audit_probe,
            batch_size=int(probe_cfg.get("audit_batch_size", 256)),
            max_batches=(
                None if probe_cfg.get("audit_max_batches") is None
                else int(probe_cfg["audit_max_batches"])
            ), device=device, z_value=audit_z,
        )
        control_loss, control_accuracy = evaluate(
            template, control["vector"], data.audit_probe,
            batch_size=int(probe_cfg.get("audit_batch_size", 256)),
            max_batches=(
                None if probe_cfg.get("audit_max_batches") is None
                else int(probe_cfg["audit_max_batches"])
            ), device=device,
        )
        pulse_loss, pulse_accuracy = evaluate(
            template, pulse["vector"], data.audit_probe,
            batch_size=int(probe_cfg.get("audit_batch_size", 256)),
            max_batches=(
                None if probe_cfg.get("audit_max_batches") is None
                else int(probe_cfg["audit_max_batches"])
            ), device=device,
        )
        response_rows.append({
            "dataset": dataset_name, "model": model_name,
            "seed": int(params.seed), "operator": operator,
            "scenario": params.scenario,
            "pulse_event_id": int(params.pulse_event_id),
            "pulse_round": int(params.pulse_round),
            "horizon": str(horizon), "horizon_rounds": int(horizon_rounds),
            "audit_gain": pair["gain"], "audit_se": pair["se"],
            "audit_lcb": pair["lcb"], "audit_ucb": pair["ucb"],
            "sign_positive": int(pair["gain"] > 0.0),
            "half_retained": int(
                math.isfinite(immediate_gain)
                and pair["gain"] >= 0.5 * immediate_gain
            ),
            "control_audit_loss": float(control_loss),
            "pulse_audit_loss": float(pulse_loss),
            "control_audit_accuracy": float(control_accuracy),
            "pulse_audit_accuracy": float(pulse_accuracy),
            "control_model_sha256": _tensor_hash(control["vector"]),
            "pulse_model_sha256": _tensor_hash(pulse["vector"]),
            "schedule_pair_exact": int(schedule_exact),
        })

    for round_index in range(params.rounds):
        if round_index <= pulse_index:
            messages = _local_messages(
                template=template, data=data, partitions=partitions,
                global_vector=vector, history=history, params=params,
                config=config, round_index=round_index, proximal_mu=proximal_mu,
                device=device,
            )
            total_pre_steps += int(messages["local_steps"])
            total_pre_examples += int(messages["local_examples"])
            natural_vector, natural_state, natural_step = _apply_stack(
                global_vector=vector, stack=messages["received_stack"],
                weights=messages["weights"], operator=operator,
                pre_state=server_state, server_cfg=config.get("server_optimizer", {}),
                eps=eps,
            )
            max_replay_error = max(
                max_replay_error,
                float(torch.linalg.norm(natural_vector - (vector + natural_step)).item()),
            )
            if round_index < pulse_index:
                vector = natural_vector
                server_state = natural_state
                history.append(vector.clone())
                continue

            refreshed = _refreshed_stack(
                template=template, data=data, partitions=partitions,
                global_vector=vector, messages=messages, params=params,
                config=config, proximal_mu=proximal_mu, device=device,
            )
            refresh_vector, refresh_state, refresh_step = _apply_stack(
                global_vector=vector, stack=refreshed["stack"],
                weights=messages["weights"], operator=operator,
                pre_state=server_state, server_cfg=config.get("server_optimizer", {}),
                eps=eps,
            )
            max_replay_error = max(
                max_replay_error,
                float(torch.linalg.norm(refresh_vector - (vector + refresh_step)).item()),
            )
            local_values = paired_loss_gain(
                template=template, natural_vector=natural_vector,
                candidate_vector=refresh_vector,
                dataset=Subset(data.train_eval, local_eval_indices),
                batch_size=int(pulse_cfg.get("local_validation_batch_size", 256)),
                max_batches=None, device=device,
            ).reshape(clients, samples)
            client_means = local_values.mean(axis=1)
            client_ses = local_values.std(axis=1, ddof=1) / math.sqrt(samples)
            aggregate = aggregate_sufficient_margin(
                client_means, client_ses, population_sizes,
                samples_per_client=samples, confidence=confidence,
            )
            if not aggregate["lcb"] > minimum_lcb:
                raise ValueError("Selected pulse is no longer authorized by the frozen gate")
            immediate = _evaluate_pair(
                template=template, control_vector=natural_vector,
                pulse_vector=refresh_vector, dataset=data.audit_probe,
                batch_size=int(probe_cfg.get("audit_batch_size", 256)),
                max_batches=(
                    None if probe_cfg.get("audit_max_batches") is None
                    else int(probe_cfg["audit_max_batches"])
                ), device=device, z_value=audit_z,
            )
            immediate_gain = immediate["gain"]
            immediate_response_lcb = aggregate["lcb"]
            immediate_candidate_delta_norm = float(
                torch.linalg.norm(refresh_step - natural_step).item()
            )
            immediate_positive_clients = int((client_means > 0.0).sum())
            source_schedule_exact = messages["schedule_hash"] == params.source_schedule_hash
            source_response_error = abs(
                immediate_response_lcb - float(params.source_response_lcb)
            )
            source_audit_error = abs(immediate_gain - float(params.source_audit_gain))
            if not source_schedule_exact:
                raise ValueError("Pulse schedule does not reproduce the selected source event")
            if source_response_error > source_atol or source_audit_error > source_atol:
                raise ValueError("Pulse source event does not reproduce within tolerance")
            control = {
                "vector": natural_vector, "server_state": natural_state,
                "history": history + [natural_vector.clone()],
            }
            pulse = {
                "vector": refresh_vector, "server_state": refresh_state,
                "history": history + [refresh_vector.clone()],
            }
            record_response("h0", 0, True)
            continue

        if control is None or pulse is None:
            raise RuntimeError("Pulse branches were not initialized")
        schedules = []
        for branch in (control, pulse):
            messages = _local_messages(
                template=template, data=data, partitions=partitions,
                global_vector=branch["vector"], history=branch["history"],
                params=params, config=config, round_index=round_index,
                proximal_mu=proximal_mu, device=device,
            )
            next_vector, next_state, step = _apply_stack(
                global_vector=branch["vector"], stack=messages["received_stack"],
                weights=messages["weights"], operator=operator,
                pre_state=branch["server_state"],
                server_cfg=config.get("server_optimizer", {}), eps=eps,
            )
            max_replay_error = max(
                max_replay_error,
                float(torch.linalg.norm(next_vector - (branch["vector"] + step)).item()),
            )
            branch["vector"] = next_vector
            branch["server_state"] = next_state
            branch["history"].append(next_vector.clone())
            schedules.append(messages["schedule_hash"])
        horizon_rounds = round_index - pulse_index
        if horizon_rounds in horizons and horizon_rounds != 0:
            record_response(f"h{horizon_rounds}", horizon_rounds, schedules[0] == schedules[1])

    if control is None or pulse is None:
        raise RuntimeError("Pulse experiment did not initialize branches")
    record_response("endpoint", remaining_rounds, True)
    validation_pair = _evaluate_pair(
        template=template, control_vector=control["vector"], pulse_vector=pulse["vector"],
        dataset=data.validation,
        batch_size=int(config["evaluation"].get("batch_size", 256)),
        max_batches=(
            None if config["evaluation"].get("max_validation_batches") is None
            else int(config["evaluation"]["max_validation_batches"])
        ), device=device, z_value=audit_z,
    )
    control_validation_loss, control_validation_accuracy = evaluate(
        template, control["vector"], data.validation,
        batch_size=int(config["evaluation"].get("batch_size", 256)),
        max_batches=(
            None if config["evaluation"].get("max_validation_batches") is None
            else int(config["evaluation"]["max_validation_batches"])
        ), device=device,
    )
    pulse_validation_loss, pulse_validation_accuracy = evaluate(
        template, pulse["vector"], data.validation,
        batch_size=int(config["evaluation"].get("batch_size", 256)),
        max_batches=(
            None if config["evaluation"].get("max_validation_batches") is None
            else int(config["evaluation"]["max_validation_batches"])
        ), device=device,
    )
    horizon_map = {str(row["horizon"]): float(row["audit_gain"]) for row in response_rows}
    ordered_gains = [
        (int(row["horizon_rounds"]), float(row["audit_gain"]))
        for row in response_rows if str(row["horizon"]) != "endpoint"
    ]
    first_sign_flip = next(
        (horizon for horizon, gain in sorted(ordered_gains) if gain <= 0.0), -1
    )
    first_half_life = next(
        (
            horizon for horizon, gain in sorted(ordered_gains)
            if gain < 0.5 * immediate_gain
        ), -1,
    )
    summary = {
        "dataset": dataset_name, "model": model_name,
        "seed": int(params.seed), "operator": operator,
        "scenario": params.scenario,
        "pulse_event_id": int(params.pulse_event_id),
        "pulse_round": int(params.pulse_round),
        "remaining_rounds": remaining_rounds,
        "source_schedule_exact": int(source_schedule_exact),
        "source_response_error": source_response_error,
        "source_audit_error": source_audit_error,
        "local_train_validation_overlap": int(local_train_overlap),
        "local_validation_hash": local_validation_hash,
        "immediate_audit_gain": immediate_gain,
        "immediate_response_lcb": immediate_response_lcb,
        "immediate_candidate_delta_norm": immediate_candidate_delta_norm,
        "immediate_positive_clients": immediate_positive_clients,
        "h1_audit_gain": horizon_map.get("h1", float("nan")),
        "h5_audit_gain": horizon_map.get("h5", float("nan")),
        "h10_audit_gain": horizon_map.get("h10", float("nan")),
        "h20_audit_gain": horizon_map.get("h20", float("nan")),
        "endpoint_audit_gain": horizon_map["endpoint"],
        "endpoint_validation_gain": validation_pair["gain"],
        "endpoint_validation_lcb": validation_pair["lcb"],
        "endpoint_validation_accuracy_delta": float(
            pulse_validation_accuracy - control_validation_accuracy
        ),
        "control_validation_loss": float(control_validation_loss),
        "pulse_validation_loss": float(pulse_validation_loss),
        "control_validation_accuracy": float(control_validation_accuracy),
        "pulse_validation_accuracy": float(pulse_validation_accuracy),
        "endpoint_persistence_ratio": float(
            horizon_map["endpoint"] / max(abs(immediate_gain), eps)
        ),
        "endpoint_sign_retained": int(horizon_map["endpoint"] > 0.0),
        "endpoint_half_retained": int(
            horizon_map["endpoint"] >= 0.5 * immediate_gain
        ),
        "first_sign_flip_horizon": int(first_sign_flip),
        "first_half_life_horizon": int(first_half_life),
        "control_final_sha256": _tensor_hash(control["vector"]),
        "pulse_final_sha256": _tensor_hash(pulse["vector"]),
        "total_pre_steps": total_pre_steps,
        "total_pre_examples": total_pre_examples,
        "max_replay_error": max_replay_error,
    }
    return summary, response_rows
