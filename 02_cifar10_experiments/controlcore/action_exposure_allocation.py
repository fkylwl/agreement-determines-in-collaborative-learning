from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import torch

from .experiment import CifarData, configure_determinism, flatten_parameters, seed_everything
from .horizon_branches import _apply_stack, _audit_loss_accuracy
from .model import make_cifar_model
from .phase_performance import _tensor_hash, _weighted_frobenius, split_direction_safety_probe
from .selective_refresh import _local_messages, _refreshed_stack
from .shadow_commit import paired_loss_gain, lower_confidence_bound, split_probe_shards
from .task_step_routing_v2 import compatibility_risk_score


ACTION_EXPOSURE_EVENT_COLUMNS = [
    "dataset", "model", "seed", "operator", "scenario", "event_id",
    "communication_round", "compatibility_risk", "common_dominance",
    "operator_gain", "dispersion_score", "weighted_delay",
    "delayed_fraction", "delayed_clients", "selection_mean_gain",
    "selection_se", "selection_lcb", "confirmation_mean_gain",
    "confirmation_se", "confirmation_lcb", "control_authorized",
    "audit_natural_loss", "audit_refresh_loss", "audit_gain",
    "audit_beneficial", "audit_harmful", "refresh_examples",
    "refresh_steps", "refresh_uploads", "natural_step_norm",
    "refresh_step_norm", "action_exposure", "relative_action_exposure",
    "angular_action_exposure", "affected_client_weight",
    "propagated_dispersion", "exposure_weighted_compatibility",
    "control_query_examples",
    "control_query_forward_examples", "schedule_hash",
]


@dataclass(frozen=True)
class ActionExposureAllocationParams:
    scenario: str
    seed: int
    dirichlet_alpha: float
    learning_rate: float
    local_epochs: int
    client_fraction: float
    delay: int
    rounds: int
    operator: str


def action_exposure_scores(
    *,
    natural_step: torch.Tensor,
    refresh_step: torch.Tensor,
    compatibility_risk: float,
    operator_gain: float,
    dispersion_score: float,
    eps: float,
) -> dict[str, float]:
    natural_step_norm = float(torch.linalg.norm(natural_step).item())
    refresh_step_norm = float(torch.linalg.norm(refresh_step).item())
    action_exposure = float(torch.linalg.norm(refresh_step - natural_step).item())
    relative_action_exposure = action_exposure / (natural_step_norm + float(eps))
    step_cosine = float(
        torch.dot(natural_step, refresh_step).item()
        / (natural_step_norm * refresh_step_norm + float(eps))
    )
    step_cosine = min(1.0, max(-1.0, step_cosine))
    return {
        "natural_step_norm": natural_step_norm,
        "refresh_step_norm": refresh_step_norm,
        "action_exposure": action_exposure,
        "relative_action_exposure": relative_action_exposure,
        "angular_action_exposure": 1.0 - step_cosine,
        "propagated_dispersion": float(dispersion_score) * float(operator_gain),
        "exposure_weighted_compatibility": action_exposure * (
            1.0 + float(np.log1p(float(compatibility_risk)))
        ),
    }


def run_action_exposure_allocation_cifar(
    *,
    data: CifarData,
    partitions: list[np.ndarray],
    params: ActionExposureAllocationParams,
    config: dict[str, Any],
) -> tuple[dict[str, Any], list[dict[str, Any]], list[dict[str, Any]]]:
    seed_everything(params.seed)
    train_cfg = config["training"]
    query_cfg = config["action_exposure_allocation"]
    probe_cfg = config["probe"]
    eps = float(config.get("eps", 1e-12))
    device = torch.device(str(train_cfg["device"]))
    configure_determinism(bool(train_cfg.get("deterministic", True)))
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(f"CUDA requested but unavailable: {device}")
    operator = str(params.operator).lower()
    if operator not in {"fedavg", "fedprox", "fedadam"}:
        raise ValueError("Query allocation supports FedAvg, FedProx, and FedAdam")
    proximal_mu = (
        float(config.get("federated", {}).get("fedprox_mu", 0.01))
        if operator == "fedprox" else 0.0
    )
    measurement_rounds = [int(value) for value in query_cfg["measurement_rounds"]]
    if measurement_rounds != sorted(set(measurement_rounds)):
        raise ValueError("measurement_rounds must be sorted and unique")
    if not measurement_rounds or measurement_rounds[0] < 1 or measurement_rounds[-1] > params.rounds:
        raise ValueError("measurement_rounds are outside the training trajectory")
    measurement_indices = {value - 1 for value in measurement_rounds}
    budget = len(measurement_rounds)
    selection_pool, confirmation_pool = split_direction_safety_probe(
        data.control_probe,
        direction_fraction=float(probe_cfg.get("selection_fraction", 0.5)),
        seed=int(probe_cfg.get("split_seed", 2026082131)),
        labels=np.asarray(data.labels[data.probe_indices], dtype=np.int64),
    )
    selection_shards = split_probe_shards(
        selection_pool, shards=budget,
        seed=int(probe_cfg.get("selection_shard_seed", 2026082132)),
    )
    confirmation_shards = split_probe_shards(
        confirmation_pool, shards=budget,
        seed=int(probe_cfg.get("confirmation_shard_seed", 2026082133)),
    )
    control_split_overlap = len(
        set(int(value) for value in selection_pool.indices).intersection(
            int(value) for value in confirmation_pool.indices
        )
    )
    control_audit_overlap = len(
        set(int(value) for value in data.probe_indices).intersection(
            int(value) for value in data.audit_indices
        )
    )
    dataset_name = str(config["dataset"].get("name", "cifar10")).lower()
    model_name = str(train_cfg.get("model", "resnet8")).lower()
    template = make_cifar_model(
        model=model_name,
        num_classes=10 if dataset_name == "cifar10" else 100,
        width=int(train_cfg.get("width", 16)),
        norm_groups=int(train_cfg.get("norm_groups", 8)),
    )
    global_vector = flatten_parameters(template)
    history = [global_vector.clone()]
    server_state: dict[str, Any] = {}
    trace: list[dict[str, Any]] = []
    events: list[dict[str, Any]] = []
    total_local_steps = 0
    total_local_examples = 0
    refresh_steps = 0
    refresh_examples = 0
    refresh_uploads = 0
    zero_delay_integrity = True
    max_natural_replay_error = 0.0
    max_refresh_replay_error = 0.0
    z_value = float(query_cfg.get("z_value", 1.645))
    minimum_lcb = float(query_cfg.get("minimum_lcb", 0.0))

    for round_index in range(params.rounds):
        messages = _local_messages(
            template=template, data=data, partitions=partitions,
            global_vector=global_vector, history=history, params=params,
            config=config, round_index=round_index, proximal_mu=proximal_mu,
            device=device,
        )
        total_local_steps += int(messages["local_steps"])
        total_local_examples += int(messages["local_examples"])
        natural_vector, natural_state, natural_step = _apply_stack(
            global_vector=global_vector, stack=messages["received_stack"],
            weights=messages["weights"], operator=operator,
            pre_state=server_state, server_cfg=config.get("server_optimizer", {}),
            eps=eps,
        )
        max_natural_replay_error = max(
            max_natural_replay_error,
            float(torch.linalg.norm(natural_vector - (global_vector + natural_step)).item()),
        )
        risk = compatibility_risk_score(
            innovation_stack=messages["innovation_stack"],
            received_stack=messages["received_stack"],
            innovation_mean=messages["innovation_mean"],
            received_mean=messages["received_mean"],
            stale_mean=messages["stale_mean"],
            stale_transverse=messages["stale_transverse"],
            weights=messages["weights"], natural_step=natural_step,
            observer_noise_relative=float(query_cfg["observer_noise_relative"]),
            eps=eps,
        )
        measured = round_index in measurement_indices
        if measured:
            event_index = len(events)
            refreshed = _refreshed_stack(
                template=template, data=data, partitions=partitions,
                global_vector=global_vector, messages=messages, params=params,
                config=config, proximal_mu=proximal_mu, device=device,
            )
            zero_delay_integrity = zero_delay_integrity and bool(
                refreshed["zero_delay_rows_unchanged"]
            )
            refresh_steps += int(refreshed["extra_steps"])
            refresh_examples += int(refreshed["extra_examples"])
            refresh_uploads += int(refreshed["refreshed_clients"])
            refresh_vector, _, refresh_step = _apply_stack(
                global_vector=global_vector, stack=refreshed["stack"],
                weights=messages["weights"], operator=operator,
                pre_state=server_state, server_cfg=config.get("server_optimizer", {}),
                eps=eps,
            )
            max_refresh_replay_error = max(
                max_refresh_replay_error,
                float(torch.linalg.norm(refresh_vector - (global_vector + refresh_step)).item()),
            )
            selection_values = paired_loss_gain(
                template=template, natural_vector=natural_vector,
                candidate_vector=refresh_vector,
                dataset=selection_shards[event_index],
                batch_size=int(probe_cfg.get("selection_batch_size", 128)),
                max_batches=(
                    None if probe_cfg.get("selection_max_batches") is None
                    else int(probe_cfg["selection_max_batches"])
                ), device=device,
            )
            confirmation_values = paired_loss_gain(
                template=template, natural_vector=natural_vector,
                candidate_vector=refresh_vector,
                dataset=confirmation_shards[event_index],
                batch_size=int(probe_cfg.get("confirmation_batch_size", 128)),
                max_batches=(
                    None if probe_cfg.get("confirmation_max_batches") is None
                    else int(probe_cfg["confirmation_max_batches"])
                ), device=device,
            )
            selection_mean, selection_se, selection_lcb = lower_confidence_bound(
                selection_values, z_value
            )
            confirmation_mean, confirmation_se, confirmation_lcb = lower_confidence_bound(
                confirmation_values, z_value
            )
            authorized = bool(
                selection_lcb > minimum_lcb and confirmation_lcb > minimum_lcb
            )
            audit_natural_loss, _ = _audit_loss_accuracy(
                template, natural_vector, data, config, device
            )
            audit_refresh_loss, _ = _audit_loss_accuracy(
                template, refresh_vector, data, config, device
            )
            audit_gain = float(audit_natural_loss - audit_refresh_loss)
            received_centered = messages["received_stack"] - messages["received_mean"]
            delays = torch.as_tensor(
                messages["delays"], dtype=messages["weights"].dtype
            ).view(-1, 1)
            weighted_delay = float(torch.sum(messages["weights"] * delays).item())
            delayed_mask = delays > 0
            affected_client_weight = float(
                torch.sum(messages["weights"] * delayed_mask).item()
            )
            dispersion_score = _weighted_frobenius(
                received_centered, messages["weights"]
            )
            exposure = action_exposure_scores(
                natural_step=natural_step,
                refresh_step=refresh_step,
                compatibility_risk=float(risk["compatibility_risk"]),
                operator_gain=float(risk["operator_gain"]),
                dispersion_score=dispersion_score,
                eps=eps,
            )
            events.append({
                "dataset": dataset_name, "model": model_name,
                "seed": int(params.seed), "operator": operator,
                "scenario": params.scenario, "event_id": event_index + 1,
                "communication_round": round_index + 1,
                "compatibility_risk": float(risk["compatibility_risk"]),
                "common_dominance": float(risk["common_dominance"]),
                "operator_gain": float(risk["operator_gain"]),
                "dispersion_score": dispersion_score,
                "weighted_delay": weighted_delay,
                "delayed_fraction": float(np.mean(np.asarray(messages["delays"]) > 0)),
                "delayed_clients": int(sum(int(value) > 0 for value in messages["delays"])),
                "selection_mean_gain": selection_mean,
                "selection_se": selection_se,
                "selection_lcb": selection_lcb,
                "confirmation_mean_gain": confirmation_mean,
                "confirmation_se": confirmation_se,
                "confirmation_lcb": confirmation_lcb,
                "control_authorized": int(authorized),
                "audit_natural_loss": float(audit_natural_loss),
                "audit_refresh_loss": float(audit_refresh_loss),
                "audit_gain": audit_gain,
                "audit_beneficial": int(audit_gain > 0.0),
                "audit_harmful": int(audit_gain < 0.0),
                "refresh_examples": int(refreshed["extra_examples"]),
                "refresh_steps": int(refreshed["extra_steps"]),
                "refresh_uploads": int(refreshed["refreshed_clients"]),
                "natural_step_norm": exposure["natural_step_norm"],
                "refresh_step_norm": exposure["refresh_step_norm"],
                "action_exposure": exposure["action_exposure"],
                "relative_action_exposure": exposure["relative_action_exposure"],
                "angular_action_exposure": exposure["angular_action_exposure"],
                "affected_client_weight": affected_client_weight,
                "propagated_dispersion": exposure["propagated_dispersion"],
                "exposure_weighted_compatibility": (
                    exposure["exposure_weighted_compatibility"]
                ),
                "control_query_examples": int(
                    len(selection_shards[event_index])
                    + len(confirmation_shards[event_index])
                ),
                "control_query_forward_examples": int(
                    2 * (
                        len(selection_shards[event_index])
                        + len(confirmation_shards[event_index])
                    )
                ),
                "schedule_hash": messages["schedule_hash"],
            })
        global_vector = natural_vector
        server_state = natural_state
        history.append(global_vector.clone())
        trace.append({
            "dataset": dataset_name, "model": model_name,
            "seed": int(params.seed), "operator": operator,
            "scenario": params.scenario, "round": round_index,
            "communication_round": round_index + 1,
            "schedule_hash": messages["schedule_hash"],
            "measured": int(measured),
            "compatibility_risk": float(risk["compatibility_risk"]),
            "global_sha256": _tensor_hash(global_vector),
        })

    final_loss, final_accuracy = _audit_loss_accuracy(
        template, global_vector, data, config, device
    )
    summary = {
        "dataset": dataset_name, "model": model_name,
        "seed": int(params.seed), "operator": operator,
        "scenario": params.scenario, "rounds": int(params.rounds),
        "measurement_events": len(events),
        "total_local_steps": total_local_steps,
        "total_local_examples": total_local_examples,
        "refresh_steps": refresh_steps,
        "refresh_examples": refresh_examples,
        "refresh_uploads": refresh_uploads,
        "control_split_overlap": control_split_overlap,
        "control_audit_overlap": control_audit_overlap,
        "zero_delay_rows_unchanged": int(zero_delay_integrity),
        "max_natural_replay_error": max_natural_replay_error,
        "max_refresh_replay_error": max_refresh_replay_error,
        "harmful_candidates": int(sum(row["audit_harmful"] for row in events)),
        "beneficial_candidates": int(sum(row["audit_beneficial"] for row in events)),
        "authorized_candidates": int(sum(row["control_authorized"] for row in events)),
        "measurement_is_observational": 1,
        "final_audit_loss": float(final_loss),
        "final_audit_accuracy": float(final_accuracy),
        "final_model_sha256": _tensor_hash(global_vector),
    }
    return summary, trace, events
