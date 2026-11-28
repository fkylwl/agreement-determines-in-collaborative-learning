from __future__ import annotations

import copy
import hashlib
import math
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch

from .decentralized_signed_margin import aggregate_sufficient_margin
from .experiment import (
    CifarData,
    configure_determinism,
    evaluate,
    flatten_parameters,
    probe_loss_and_gradient,
    seed_everything,
)
from .horizon_branches import _apply_stack, _local_messages
from .phase_performance import _tensor_hash, split_direction_safety_probe
from .response_state_aggregation import _client_candidate_losses, rotating_response_indices
from .staleness_weight_headroom import staleness_adjusted_weights
from .tinyvgg import make_tiny_vgg
from .model import make_cifar_model


PROPAGATION_EVENT_COLUMNS = [
    "dataset", "model", "seed", "operator", "scenario", "event_id",
    "event_type", "event_window", "communication_round", "horizon",
    "natural_task_gain", "static_task_gain", "selected_candidate",
    "innovation_task_alignment", "natural_task_alignment",
    "selected_audit_loss", "alternative_audit_loss", "selected_audit_accuracy",
    "alternative_audit_accuracy", "selected_validation_loss",
    "alternative_validation_loss", "selected_validation_accuracy",
    "alternative_validation_accuracy", "selected_minus_alternative_loss_gain",
    "selected_minus_alternative_accuracy_gain", "selected_minus_alternative_validation_gain",
    "selected_minus_alternative_validation_accuracy_gain", "selected_test_loss",
    "alternative_test_loss", "selected_test_accuracy", "alternative_test_accuracy",
    "selected_minus_alternative_test_gain", "selected_minus_alternative_test_accuracy_gain",
    "immediate_selected_loss_gain",
    "event_schedule_match", "event_replay_error",
]


@dataclass(frozen=True)
class NaturalCrossingPropagationParams:
    scenario: str
    seed: int
    dirichlet_alpha: float
    learning_rate: float
    local_epochs: int
    client_fraction: float
    delay: int
    rounds: int
    operator: str


def classify_propagation_event(
    *,
    innovation_alignment: float,
    natural_alignment: float,
    natural_gain: float,
    static_gain: float,
    direction_alignment_floor: float,
    response_gain_floor: float,
    harmful_observed: bool,
    corrective_observed: bool,
) -> str | None:
    if not all(np.isfinite(value) for value in (
        innovation_alignment, natural_alignment, natural_gain, static_gain
    )):
        return None
    if (
        abs(natural_gain) < response_gain_floor
        or abs(static_gain) < response_gain_floor
        or natural_gain * static_gain >= 0.0
        or abs(innovation_alignment) < direction_alignment_floor
        or abs(natural_alignment) < direction_alignment_floor
    ):
        return None
    if (
        innovation_alignment > 0.0 > natural_alignment
        and natural_gain < 0.0 < static_gain
        and not harmful_observed
    ):
        return "harmful"
    if (
        innovation_alignment < 0.0 < natural_alignment
        and natural_gain > 0.0 > static_gain
        and not corrective_observed
    ):
        return "corrective"
    return None


def _model(config: dict[str, Any], dataset_name: str) -> torch.nn.Module:
    train_cfg = config["training"]
    name = str(train_cfg.get("model", "tinyvgg_bn")).lower()
    kwargs = {
        "num_classes": 10 if dataset_name == "cifar10" else 100,
        "width": int(train_cfg.get("width", 32)),
        "norm_groups": int(train_cfg.get("norm_groups", 8)),
    }
    if name in {"tinyvgg", "tinyvgg_bn", "tinyvgg_gn", "cifar_tinyvgg"}:
        return make_tiny_vgg(
            **kwargs,
            normalization="batch" if name == "tinyvgg_bn" else "group",
        )
    return make_cifar_model(model=name, **kwargs)


def _candidate(
    *,
    global_vector: torch.Tensor,
    messages: dict[str, Any],
    theta: float,
    operator: str,
    server_state: dict[str, Any],
    config: dict[str, Any],
    eps: float,
) -> tuple[torch.Tensor, dict[str, Any], torch.Tensor]:
    weights = staleness_adjusted_weights(
        messages["weights"], messages["delays"], theta, eps=eps
    )
    return _apply_stack(
        global_vector=global_vector,
        stack=messages["received_stack"],
        weights=weights,
        operator=operator,
        pre_state=server_state,
        server_cfg=config.get("server_optimizer", {}),
        eps=eps,
    )


def _response_gains(
    *,
    template: torch.nn.Module,
    data: CifarData,
    baseline: torch.Tensor,
    vectors: dict[str, torch.Tensor],
    response_indices: list[np.ndarray],
    population_sizes: np.ndarray,
    samples: int,
    confidence: float,
    device: torch.device,
) -> dict[str, float]:
    losses = {
        "baseline": _client_candidate_losses(
            template=template,
            vector=baseline,
            data=data,
            client_indices=response_indices,
            device=device,
        )
    }
    losses.update({
        name: _client_candidate_losses(
            template=template,
            vector=vector,
            data=data,
            client_indices=response_indices,
            device=device,
        )
        for name, vector in vectors.items()
    })
    baseline_losses = losses["baseline"]
    result: dict[str, float] = {}
    for name in ("natural", "static"):
        gains = baseline_losses - losses[name]
        means = gains.mean(axis=1)
        ses = gains.std(axis=1, ddof=1) / math.sqrt(samples)
        aggregate = aggregate_sufficient_margin(
            means,
            ses,
            population_sizes,
            samples_per_client=samples,
            confidence=confidence,
        )
        result[name] = float(aggregate["mean"])
    return result


def _audit(
    template: torch.nn.Module,
    vector: torch.Tensor,
    data: CifarData,
    config: dict[str, Any],
    device: torch.device,
) -> tuple[float, float]:
    cfg = config["evaluation"]
    return evaluate(
        template,
        vector,
        data.audit_probe,
        batch_size=int(cfg.get("batch_size", 256)),
        max_batches=cfg.get("max_audit_batches"),
        device=device,
    )


def _validation(
    template: torch.nn.Module,
    vector: torch.Tensor,
    data: CifarData,
    config: dict[str, Any],
    device: torch.device,
) -> tuple[float, float]:
    cfg = config["evaluation"]
    return evaluate(
        template,
        vector,
        data.validation,
        batch_size=int(cfg.get("batch_size", 256)),
        max_batches=cfg.get("max_validation_batches"),
        device=device,
    )


def _test(
    template: torch.nn.Module,
    vector: torch.Tensor,
    data: CifarData,
    config: dict[str, Any],
    device: torch.device,
) -> tuple[float, float]:
    cfg = config["evaluation"]
    return evaluate(
        template,
        vector,
        data.test,
        batch_size=int(cfg.get("batch_size", 256)),
        max_batches=cfg.get("max_test_batches"),
        device=device,
    )


def _advance(
    *,
    branch: dict[str, Any],
    template: torch.nn.Module,
    data: CifarData,
    partitions: list[np.ndarray],
    params: NaturalCrossingPropagationParams,
    config: dict[str, Any],
    round_index: int,
    proximal_mu: float,
    device: torch.device,
    eps: float,
) -> dict[str, Any]:
    messages = _local_messages(
        template=template,
        data=data,
        partitions=partitions,
        global_vector=branch["vector"],
        history=branch["history"],
        params=params,
        config=config,
        round_index=round_index,
        proximal_mu=proximal_mu,
        device=device,
    )
    next_vector, next_state, step = _apply_stack(
        global_vector=branch["vector"],
        stack=messages["received_stack"],
        weights=messages["weights"],
        operator=params.operator,
        pre_state=branch["server_state"],
        server_cfg=config.get("server_optimizer", {}),
        eps=eps,
    )
    branch["vector"] = next_vector
    branch["server_state"] = next_state
    branch["history"].append(next_vector.clone())
    return {
        "schedule_hash": messages["schedule_hash"],
        "local_steps": int(messages["local_steps"]),
        "step_hash": _tensor_hash(step),
    }


def _rollout(
    *,
    snapshot: dict[str, Any],
    template: torch.nn.Module,
    data: CifarData,
    partitions: list[np.ndarray],
    params: NaturalCrossingPropagationParams,
    config: dict[str, Any],
    device: torch.device,
    eps: float,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    prop_cfg = config["natural_crossing_propagation"]
    horizons = sorted({int(value) for value in prop_cfg["horizons"]})
    maximum = max(horizons)
    event_round = int(snapshot["round_index"])
    selected = snapshot["selected"]
    alternative = snapshot["alternative"]
    branches = {"selected": selected, "alternative": alternative}
    loss_history = {name: [] for name in branches}
    accuracy_history = {name: [] for name in branches}
    validation_loss_history = {name: [] for name in branches}
    validation_accuracy_history = {name: [] for name in branches}
    rows: list[dict[str, Any]] = []
    schedule_match = True
    replay_error = float(snapshot.get("replay_error", 0.0))
    immediate_gain = float("nan")
    for horizon in range(maximum + 1):
        if horizon > 0:
            round_index = event_round + horizon
            records = {
                name: _advance(
                    branch=branch,
                    template=template,
                    data=data,
                    partitions=partitions,
                    params=params,
                    config=config,
                    round_index=round_index,
                    proximal_mu=0.01 if params.operator == "fedprox" else 0.0,
                    device=device,
                    eps=eps,
                )
                for name, branch in branches.items()
            }
            schedule_match = schedule_match and len({r["schedule_hash"] for r in records.values()}) == 1
            schedule_match = schedule_match and len({r["local_steps"] for r in records.values()}) == 1
        for name, branch in branches.items():
            loss, accuracy = _audit(template, branch["vector"], data, config, device)
            loss_history[name].append(float(loss))
            accuracy_history[name].append(float(accuracy))
            validation_loss, validation_accuracy = _validation(
                template, branch["vector"], data, config, device
            )
            validation_loss_history[name].append(float(validation_loss))
            validation_accuracy_history[name].append(float(validation_accuracy))
        if horizon not in horizons:
            continue
        selected_loss = loss_history["selected"][-1]
        alternative_loss = loss_history["alternative"][-1]
        selected_accuracy = accuracy_history["selected"][-1]
        alternative_accuracy = accuracy_history["alternative"][-1]
        selected_validation_loss = validation_loss_history["selected"][-1]
        alternative_validation_loss = validation_loss_history["alternative"][-1]
        selected_validation_accuracy = validation_accuracy_history["selected"][-1]
        alternative_validation_accuracy = validation_accuracy_history["alternative"][-1]
        if horizon == 0:
            immediate_gain = alternative_loss - selected_loss
        rows.append({
            **snapshot["identity"],
            "horizon": int(horizon),
            "selected_audit_loss": selected_loss,
            "alternative_audit_loss": alternative_loss,
            "selected_audit_accuracy": selected_accuracy,
            "alternative_audit_accuracy": alternative_accuracy,
            "selected_validation_loss": selected_validation_loss,
            "alternative_validation_loss": alternative_validation_loss,
            "selected_validation_accuracy": selected_validation_accuracy,
            "alternative_validation_accuracy": alternative_validation_accuracy,
            "selected_minus_alternative_loss_gain": alternative_loss - selected_loss,
            "selected_minus_alternative_accuracy_gain": selected_accuracy - alternative_accuracy,
            "selected_minus_alternative_validation_gain": alternative_validation_loss - selected_validation_loss,
            "selected_minus_alternative_validation_accuracy_gain": selected_validation_accuracy - alternative_validation_accuracy,
            "selected_test_loss": float("nan"),
            "alternative_test_loss": float("nan"),
            "selected_test_accuracy": float("nan"),
            "alternative_test_accuracy": float("nan"),
            "selected_minus_alternative_test_gain": float("nan"),
            "selected_minus_alternative_test_accuracy_gain": float("nan"),
            "immediate_selected_loss_gain": immediate_gain,
            "event_schedule_match": int(schedule_match),
            "event_replay_error": replay_error,
        })
    if bool(prop_cfg.get("include_endpoint", True)):
        endpoint_horizon = params.rounds - event_round - 1
        if endpoint_horizon > maximum:
            for horizon in range(maximum + 1, endpoint_horizon + 1):
                records = {
                    name: _advance(
                        branch=branch,
                        template=template,
                        data=data,
                        partitions=partitions,
                        params=params,
                        config=config,
                        round_index=event_round + horizon,
                        proximal_mu=0.01 if params.operator == "fedprox" else 0.0,
                        device=device,
                        eps=eps,
                    )
                    for name, branch in branches.items()
                }
                schedule_match = schedule_match and len({r["schedule_hash"] for r in records.values()}) == 1
                schedule_match = schedule_match and len({r["local_steps"] for r in records.values()}) == 1
        endpoint_values: dict[str, tuple[float, float, float, float]] = {}
        for name, branch in branches.items():
            audit_loss, audit_accuracy = _audit(template, branch["vector"], data, config, device)
            validation_loss, validation_accuracy = _validation(
                template, branch["vector"], data, config, device
            )
            endpoint_values[name] = (
                float(audit_loss), float(audit_accuracy),
                float(validation_loss), float(validation_accuracy),
            )
        selected_loss, selected_accuracy, selected_validation_loss, selected_validation_accuracy = endpoint_values["selected"]
        alternative_loss, alternative_accuracy, alternative_validation_loss, alternative_validation_accuracy = endpoint_values["alternative"]
        selected_test_loss, selected_test_accuracy = _test(
            template, branches["selected"]["vector"], data, config, device
        )
        alternative_test_loss, alternative_test_accuracy = _test(
            template, branches["alternative"]["vector"], data, config, device
        )
        rows.append({
            **snapshot["identity"], "horizon": "endpoint",
            "selected_audit_loss": selected_loss,
            "alternative_audit_loss": alternative_loss,
            "selected_audit_accuracy": selected_accuracy,
            "alternative_audit_accuracy": alternative_accuracy,
            "selected_validation_loss": selected_validation_loss,
            "alternative_validation_loss": alternative_validation_loss,
            "selected_validation_accuracy": selected_validation_accuracy,
            "alternative_validation_accuracy": alternative_validation_accuracy,
            "selected_minus_alternative_loss_gain": alternative_loss - selected_loss,
            "selected_minus_alternative_accuracy_gain": selected_accuracy - alternative_accuracy,
            "selected_minus_alternative_validation_gain": alternative_validation_loss - selected_validation_loss,
            "selected_minus_alternative_validation_accuracy_gain": selected_validation_accuracy - alternative_validation_accuracy,
            "selected_test_loss": selected_test_loss,
            "alternative_test_loss": alternative_test_loss,
            "selected_test_accuracy": selected_test_accuracy,
            "alternative_test_accuracy": alternative_test_accuracy,
            "selected_minus_alternative_test_gain": alternative_test_loss - selected_test_loss,
            "selected_minus_alternative_test_accuracy_gain": selected_test_accuracy - alternative_test_accuracy,
            "immediate_selected_loss_gain": immediate_gain,
            "event_schedule_match": int(schedule_match),
            "event_replay_error": replay_error,
        })
    return rows, {"schedule_match": int(schedule_match), "replay_error": replay_error}


def run_natural_crossing_propagation_cifar(
    *,
    data: CifarData,
    partitions: list[np.ndarray],
    params: NaturalCrossingPropagationParams,
    config: dict[str, Any],
) -> tuple[dict[str, Any], list[dict[str, Any]], list[dict[str, Any]]]:
    seed_everything(params.seed)
    configure_determinism(bool(config["training"].get("deterministic", True)))
    device = torch.device(str(config["training"]["device"]))
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(f"CUDA requested but unavailable: {device}")
    operator = params.operator.lower()
    if operator not in {"fedavg", "fedprox", "fedadam"}:
        raise ValueError(f"Unsupported operator: {operator}")
    dataset_name = str(config["dataset"].get("name", "cifar10")).lower()
    template = _model(config, dataset_name)
    vector = flatten_parameters(template)
    history = [vector.clone()]
    server_state: dict[str, Any] = {}
    prop_cfg = config["natural_crossing_propagation"]
    samples = int(prop_cfg["response_examples_per_client"])
    response_pool = config["response_pool"]
    probe_cfg = config["probe"]
    direction_probe, _ = split_direction_safety_probe(
        data.control_probe,
        direction_fraction=float(probe_cfg.get("direction_fraction", 0.5)),
        seed=int(probe_cfg.get("direction_split_seed", 20260816)),
        labels=np.asarray(data.labels[data.probe_indices], dtype=np.int64),
    )
    population_sizes = np.asarray(
        [len(train) + len(response) for train, response in zip(partitions, response_pool, strict=True)],
        dtype=float,
    )
    response_seed = int(prop_cfg["response_seed"]) + params.seed * 101
    event_types = {"harmful": False, "corrective": False}
    snapshots: list[dict[str, Any]] = []
    trace: list[dict[str, Any]] = []
    total_local_examples = 0
    response_evaluations = 0
    max_decomposition_error = 0.0
    eps = float(config.get("eps", 1e-12))
    fixed_theta = float(prop_cfg["fixed_theta"])
    proximal_mu = float(config.get("federated", {}).get("fedprox_mu", 0.01)) if operator == "fedprox" else 0.0
    for round_index in range(params.rounds):
        messages = _local_messages(
            template=template,
            data=data,
            partitions=partitions,
            global_vector=vector,
            history=history,
            params=params,
            config=config,
            round_index=round_index,
            proximal_mu=proximal_mu,
            device=device,
        )
        total_local_examples += int(messages["local_examples"])
        natural_vector, natural_state, natural_step = _candidate(
            global_vector=vector, messages=messages, theta=0.0,
            operator=operator, server_state=server_state, config=config, eps=eps,
        )
        static_vector, static_state, static_step = _candidate(
            global_vector=vector, messages=messages, theta=fixed_theta,
            operator=operator, server_state=server_state, config=config, eps=eps,
        )
        eligible = round_index + max(int(x) for x in prop_cfg["horizons"]) < params.rounds
        gains = {"natural": float("nan"), "static": float("nan")}
        event_type: str | None = None
        innovation_alignment = float("nan")
        natural_alignment = float("nan")
        if eligible and messages["delays"] and any(int(x) > 0 for x in messages["delays"]):
            _, gradient = probe_loss_and_gradient(
                template,
                vector,
                direction_probe,
                batch_size=int(probe_cfg.get("direction_batch_size", 256)),
                max_batches=(
                    len(direction_probe)
                    if probe_cfg.get("direction_max_batches") is None
                    else int(probe_cfg["direction_max_batches"])
                ),
                device=device,
            )
            reference = -gradient
            reference_norm = float(torch.linalg.norm(reference).item())
            innovation_alignment = float(
                torch.dot(messages["innovation_mean"], reference).item()
                / ((float(torch.linalg.norm(messages["innovation_mean"]).item()) + eps) * (reference_norm + eps))
            )
            natural_alignment = float(
                torch.dot(natural_step, reference).item()
                / ((float(torch.linalg.norm(natural_step).item()) + eps) * (reference_norm + eps))
            )
            response_indices = [
                rotating_response_indices(
                    np.asarray(values, dtype=np.int64), samples=samples,
                    round_index=round_index, seed=response_seed + client_id * 10_007,
                )
                for client_id, values in enumerate(response_pool)
            ]
            gains = _response_gains(
                template=template, data=data,
                baseline=vector,
                vectors={"natural": natural_vector, "static": static_vector},
                response_indices=response_indices,
                population_sizes=population_sizes, samples=samples,
                confidence=float(prop_cfg.get("response_confidence", 0.95)),
                device=device,
            )
            response_evaluations += len(partitions) * samples * 3
            floor = float(prop_cfg["response_gain_floor"])
            alignment_floor = float(prop_cfg.get("direction_alignment_floor", 0.02))
            event_type = classify_propagation_event(
                innovation_alignment=innovation_alignment,
                natural_alignment=natural_alignment,
                natural_gain=gains["natural"],
                static_gain=gains["static"],
                direction_alignment_floor=alignment_floor,
                response_gain_floor=floor,
                harmful_observed=event_types["harmful"],
                corrective_observed=event_types["corrective"],
            )
        if event_type is not None:
            selected_name = "natural" if gains["natural"] >= gains["static"] else "static"
            selected_vector, selected_state = (
                (natural_vector, natural_state) if selected_name == "natural" else (static_vector, static_state)
            )
            alternative_vector, alternative_state = (
                (static_vector, static_state) if selected_name == "natural" else (natural_vector, natural_state)
            )
            identity = {
                "dataset": dataset_name,
                "model": str(config["training"].get("model", "tinyvgg_bn")),
                "seed": int(params.seed), "operator": operator,
                "scenario": params.scenario, "event_id": len(snapshots) + 1,
                "event_type": event_type,
                "event_window": "early" if round_index < params.rounds // 2 else "late",
                "communication_round": round_index + 1,
                "natural_task_gain": gains["natural"],
                "static_task_gain": gains["static"],
                "selected_candidate": selected_name,
                "innovation_task_alignment": innovation_alignment,
                "natural_task_alignment": natural_alignment,
            }
            snapshots.append({
                "identity": identity,
                "round_index": round_index,
                "immediate_selected_loss_gain": float("nan"),
                "replay_error": max(
                    float(torch.linalg.norm(natural_vector - (vector + natural_step)).item()),
                    float(torch.linalg.norm(static_vector - (vector + static_step)).item()),
                ),
                "selected": {"vector": selected_vector.clone(), "server_state": copy.deepcopy(selected_state), "history": [x.clone() for x in history] + [selected_vector.clone()]},
                "alternative": {"vector": alternative_vector.clone(), "server_state": copy.deepcopy(alternative_state), "history": [x.clone() for x in history] + [alternative_vector.clone()]},
            })
            event_types[event_type] = True
        trace.append({
            "round": round_index, "schedule_hash": messages["schedule_hash"],
            "natural_task_gain": gains["natural"], "static_task_gain": gains["static"],
            "selected_event_type": event_type or "none",
        })
        vector, server_state = natural_vector, natural_state
        history.append(vector.clone())
    events: list[dict[str, Any]] = []
    rollout_checks: list[dict[str, Any]] = []
    for snapshot in snapshots:
        rows, check = _rollout(
            snapshot=snapshot, template=template, data=data,
            partitions=partitions, params=params, config=config,
            device=device, eps=eps,
        )
        events.extend(rows)
        check["replay_error"] = max(
            float(check["replay_error"]), float(snapshot["replay_error"])
        )
        rollout_checks.append(check)
    summary = {
        "dataset": dataset_name,
        "model": str(config["training"].get("model", "tinyvgg_bn")),
        "seed": int(params.seed), "operator": operator,
        "scenario": params.scenario, "rounds": int(params.rounds),
        "events_selected": len(snapshots),
        "harmful_events": int(sum(x["identity"]["event_type"] == "harmful" for x in snapshots)),
        "corrective_events": int(sum(x["identity"]["event_type"] == "corrective" for x in snapshots)),
        "total_local_examples": total_local_examples,
        "response_evaluations": response_evaluations,
        "response_example_ratio": response_evaluations / max(total_local_examples, 1),
        "schedule_match": int(all(x["schedule_match"] for x in rollout_checks)),
        "max_replay_error": float(max((x["replay_error"] for x in rollout_checks), default=0.0)),
        "both_event_types_observed": int(all(event_types.values())),
    }
    return summary, trace, events
