from __future__ import annotations

from dataclasses import dataclass
import hashlib
import math
from typing import Any

import numpy as np
import torch
from torch.utils.data import Subset

from .decentralized_signed_margin import aggregate_sufficient_margin
from .decentralized_task_bit import classify_audit_interval
from .experiment import CifarData, configure_determinism, evaluate, flatten_parameters, seed_everything
from .horizon_branches import _apply_stack
from .model import make_cifar_model
from .phase_performance import _tensor_hash, split_direction_safety_probe
from .selective_refresh import _local_messages, _refreshed_stack
from .shadow_commit import lower_confidence_bound, paired_loss_gain, split_probe_shards


STATE_ISOLATED_ENDPOINT_ARMS = {
    "natural",
    "sufficient_full_commit",
    "sufficient_model_commit",
}

STATE_ISOLATED_ENDPOINT_EVENT_COLUMNS = [
    "dataset", "model", "seed", "operator", "scenario", "arm", "event_id",
    "communication_round", "selected_action", "refresh_applied",
    "model_commit_applied", "optimizer_state_commit_applied",
    "central_authorized", "sufficient_authorized", "response_mean",
    "response_se", "response_lcb", "critical_value", "effective_clients",
    "positive_clients", "negative_clients", "zero_clients", "selection_lcb",
    "confirmation_lcb", "audit_gain", "audit_se", "audit_lcb", "audit_ucb",
    "audit_confident_beneficial", "audit_confident_harmful",
    "audit_indeterminate", "chosen_audit_gain", "uploaded_bits",
    "local_validation_examples", "refresh_examples", "refresh_uploads",
    "natural_step_norm", "refresh_step_norm", "candidate_delta_norm",
    "schedule_hash", "local_validation_hash", "natural_replay_error",
    "refresh_replay_error",
]


@dataclass(frozen=True)
class StateIsolatedEndpointParams:
    arm: str
    scenario: str
    seed: int
    dirichlet_alpha: float
    learning_rate: float
    local_epochs: int
    client_fraction: float
    delay: int
    rounds: int
    operator: str


def choose_state_isolated_commit(
    *,
    arm: str,
    authorized: bool,
    natural_vector: torch.Tensor,
    natural_state: dict[str, Any],
    refresh_vector: torch.Tensor,
    refresh_state: dict[str, Any],
) -> tuple[torch.Tensor, dict[str, Any], str, bool, bool]:
    if arm not in STATE_ISOLATED_ENDPOINT_ARMS:
        raise ValueError(f"Unsupported state-isolated endpoint arm: {arm}")
    if arm == "natural" or not authorized:
        return natural_vector, natural_state, "natural", False, False
    if arm == "sufficient_full_commit":
        return refresh_vector, refresh_state, "full_commit", True, True
    return refresh_vector, natural_state, "model_commit", True, False


def endpoint_outcomes_recorded(config: dict[str, Any]) -> bool:
    stage = str(config.get("protocol", {}).get("stage", "")).lower()
    if stage in {"smoke", "formal_holdout"}:
        return True
    if stage == "development":
        return False
    raise ValueError(f"Unsupported sufficient-margin endpoint stage: {stage!r}")


def run_state_isolated_endpoint_cifar(
    *,
    data: CifarData,
    partitions: list[np.ndarray],
    local_validation_indices: list[np.ndarray],
    params: StateIsolatedEndpointParams,
    config: dict[str, Any],
) -> tuple[dict[str, Any], list[dict[str, Any]], list[dict[str, Any]]]:
    seed_everything(params.seed)
    if params.arm not in STATE_ISOLATED_ENDPOINT_ARMS:
        raise ValueError(f"Unsupported state-isolated endpoint arm: {params.arm}")
    train_cfg = config["training"]
    probe_cfg = config["probe"]
    endpoint_cfg = config["sufficient_margin_endpoint"]
    evaluation_cfg = config["evaluation"]
    eps = float(config.get("eps", 1e-12))
    device = torch.device(str(train_cfg["device"]))
    configure_determinism(bool(train_cfg.get("deterministic", True)))
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(f"CUDA requested but unavailable: {device}")
    operator = str(params.operator).lower()
    if operator not in {"fedavg", "fedprox", "fedadam"}:
        raise ValueError("Unsupported federated operator")
    if len(partitions) != len(local_validation_indices):
        raise ValueError("Training and local-validation partition counts differ")
    clients = len(partitions)
    if clients != int(config["partition"]["clients"]):
        raise ValueError("Partition count does not match configured parties")
    samples = int(endpoint_cfg["samples_per_client"])
    if samples < 2 or min(len(values) for values in local_validation_indices) < samples:
        raise ValueError("Local validation partitions do not support the frozen interface")
    if str(endpoint_cfg["weighting"]) != "population":
        raise ValueError("Endpoint development requires frozen population weighting")
    proximal_mu = (
        float(config.get("federated", {}).get("fedprox_mu", 0.01))
        if operator == "fedprox" else 0.0
    )
    measurement_rounds = [int(value) for value in endpoint_cfg["measurement_rounds"]]
    if measurement_rounds != sorted(set(measurement_rounds)):
        raise ValueError("measurement_rounds must be sorted and unique")
    measurement_indices = {value - 1 for value in measurement_rounds}
    central_z = float(endpoint_cfg.get("central_z_value", 1.645))
    audit_z = float(endpoint_cfg.get("audit_z_value", 1.96))
    confidence = float(endpoint_cfg.get("lcb_confidence", 0.95))
    minimum_lcb = float(endpoint_cfg.get("minimum_lcb", 0.0))
    scalar_bits = int(endpoint_cfg.get("scalar_bits", 32))
    record_test = endpoint_outcomes_recorded(config)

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
    local_train_overlap = sum(
        len(set(int(value) for value in train).intersection(
            int(value) for value in validation
        ))
        for train, validation in zip(partitions, local_validation_indices, strict=True)
    )
    validation_payload = hashlib.sha256()
    for client_id, indices in enumerate(local_validation_indices):
        validation_payload.update(f"{client_id}:".encode("ascii"))
        validation_payload.update(np.asarray(indices[:samples], dtype=np.int64).tobytes())
    local_validation_hash = validation_payload.hexdigest()
    population_sizes = np.asarray([
        len(train) + len(validation)
        for train, validation in zip(partitions, local_validation_indices, strict=True)
    ], dtype=float)
    local_eval_indices = [
        int(index)
        for client_id in range(clients)
        for index in local_validation_indices[client_id][:samples]
    ]
    dataset_name = str(config["dataset"].get("name", "cifar10")).lower()
    model_name = str(train_cfg.get("model", "resnet8")).lower()
    template = make_cifar_model(
        model=model_name,
        num_classes=10 if dataset_name == "cifar10" else 100,
        width=int(train_cfg.get("width", 16)),
        norm_groups=int(train_cfg.get("norm_groups", 8)),
    )
    global_vector = flatten_parameters(template)
    initial_hash = _tensor_hash(global_vector)
    history = [global_vector.clone()]
    server_state: dict[str, Any] = {}
    trace: list[dict[str, Any]] = []
    events: list[dict[str, Any]] = []
    validation_points: list[tuple[int, float, float]] = []
    total_local_steps = 0
    total_local_examples = 0
    total_refresh_steps = 0
    total_refresh_examples = 0
    total_refresh_uploads = 0
    total_local_validation_examples = 0
    total_control_examples = 0
    total_audit_examples = 0
    applied_actions = 0
    model_commits = 0
    optimizer_state_commits = 0
    applied_confident_benefit = 0
    applied_confident_harm = 0
    applied_indeterminate = 0
    applied_exact_negative = 0
    cumulative_online_audit_gain = 0.0
    max_natural_replay_error = 0.0
    max_refresh_replay_error = 0.0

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
        natural_error = float(
            torch.linalg.norm(natural_vector - (global_vector + natural_step)).item()
        )
        max_natural_replay_error = max(max_natural_replay_error, natural_error)
        measured = round_index in measurement_indices
        chosen_vector = natural_vector
        chosen_state = natural_state
        selected_action = "natural"
        if measured:
            event_index = len(events)
            refreshed = _refreshed_stack(
                template=template, data=data, partitions=partitions,
                global_vector=global_vector, messages=messages, params=params,
                config=config, proximal_mu=proximal_mu, device=device,
            )
            total_refresh_steps += int(refreshed["extra_steps"])
            total_refresh_examples += int(refreshed["extra_examples"])
            total_refresh_uploads += int(refreshed["refreshed_clients"])
            refresh_vector, refresh_state, refresh_step = _apply_stack(
                global_vector=global_vector, stack=refreshed["stack"],
                weights=messages["weights"], operator=operator,
                pre_state=server_state, server_cfg=config.get("server_optimizer", {}),
                eps=eps,
            )
            refresh_error = float(
                torch.linalg.norm(refresh_vector - (global_vector + refresh_step)).item()
            )
            max_refresh_replay_error = max(max_refresh_replay_error, refresh_error)
            selection_values = paired_loss_gain(
                template=template, natural_vector=natural_vector,
                candidate_vector=refresh_vector, dataset=selection_shards[event_index],
                batch_size=int(probe_cfg.get("selection_batch_size", 128)),
                max_batches=None, device=device,
            )
            confirmation_values = paired_loss_gain(
                template=template, natural_vector=natural_vector,
                candidate_vector=refresh_vector,
                dataset=confirmation_shards[event_index],
                batch_size=int(probe_cfg.get("confirmation_batch_size", 128)),
                max_batches=None, device=device,
            )
            _, _, selection_lcb = lower_confidence_bound(selection_values, central_z)
            _, _, confirmation_lcb = lower_confidence_bound(
                confirmation_values, central_z
            )
            central_authorized = bool(
                selection_lcb > minimum_lcb and confirmation_lcb > minimum_lcb
            )
            local_values = paired_loss_gain(
                template=template, natural_vector=natural_vector,
                candidate_vector=refresh_vector,
                dataset=Subset(data.train_eval, local_eval_indices),
                batch_size=int(endpoint_cfg.get("local_validation_batch_size", 256)),
                max_batches=None, device=device,
            ).reshape(clients, samples)
            client_means = local_values.mean(axis=1)
            client_ses = local_values.std(axis=1, ddof=1) / math.sqrt(samples)
            aggregate = aggregate_sufficient_margin(
                client_means, client_ses, population_sizes,
                samples_per_client=samples, confidence=confidence,
            )
            sufficient_authorized = bool(aggregate["lcb"] > minimum_lcb)
            audit_values = paired_loss_gain(
                template=template, natural_vector=natural_vector,
                candidate_vector=refresh_vector, dataset=data.audit_probe,
                batch_size=int(probe_cfg.get("audit_batch_size", 256)),
                max_batches=(
                    None if probe_cfg.get("audit_max_batches") is None
                    else int(probe_cfg["audit_max_batches"])
                ), device=device,
            )
            audit_gain, audit_se, audit_lcb = lower_confidence_bound(
                audit_values, audit_z
            )
            audit_ucb = float(audit_gain + audit_z * audit_se)
            audit_benefit, audit_harm, audit_indeterminate = classify_audit_interval(
                audit_lcb, audit_ucb
            )
            (
                chosen_vector,
                chosen_state,
                selected_action,
                model_commit_applied,
                optimizer_state_commit_applied,
            ) = choose_state_isolated_commit(
                arm=params.arm,
                authorized=sufficient_authorized,
                natural_vector=natural_vector,
                natural_state=natural_state,
                refresh_vector=refresh_vector,
                refresh_state=refresh_state,
            )
            refresh_applied = model_commit_applied
            if refresh_applied:
                applied_actions += 1
                model_commits += 1
                optimizer_state_commits += int(optimizer_state_commit_applied)
                applied_confident_benefit += int(audit_benefit)
                applied_confident_harm += int(audit_harm)
                applied_indeterminate += int(audit_indeterminate)
                applied_exact_negative += int(audit_gain < 0.0)
                cumulative_online_audit_gain += float(audit_gain)
            total_local_validation_examples += clients * samples
            total_control_examples += len(selection_values) + len(confirmation_values)
            total_audit_examples += len(audit_values)
            events.append({
                "dataset": dataset_name, "model": model_name,
                "seed": int(params.seed), "operator": operator,
                "scenario": params.scenario, "arm": params.arm,
                "event_id": event_index + 1,
                "communication_round": round_index + 1,
                "selected_action": selected_action,
                "refresh_applied": int(refresh_applied),
                "model_commit_applied": int(model_commit_applied),
                "optimizer_state_commit_applied": int(
                    optimizer_state_commit_applied
                ),
                "central_authorized": int(central_authorized),
                "sufficient_authorized": int(sufficient_authorized),
                "response_mean": aggregate["mean"],
                "response_se": aggregate["se"],
                "response_lcb": aggregate["lcb"],
                "critical_value": aggregate["critical_value"],
                "effective_clients": aggregate["effective_clients"],
                "positive_clients": int((client_means > 0.0).sum()),
                "negative_clients": int((client_means < 0.0).sum()),
                "zero_clients": int((client_means == 0.0).sum()),
                "selection_lcb": selection_lcb,
                "confirmation_lcb": confirmation_lcb,
                "audit_gain": audit_gain, "audit_se": audit_se,
                "audit_lcb": audit_lcb, "audit_ucb": audit_ucb,
                "audit_confident_beneficial": audit_benefit,
                "audit_confident_harmful": audit_harm,
                "audit_indeterminate": audit_indeterminate,
                "chosen_audit_gain": float(audit_gain if refresh_applied else 0.0),
                "uploaded_bits": int(2 * clients * scalar_bits),
                "local_validation_examples": int(clients * samples),
                "refresh_examples": int(refreshed["extra_examples"]),
                "refresh_uploads": int(refreshed["refreshed_clients"]),
                "natural_step_norm": float(torch.linalg.norm(natural_step).item()),
                "refresh_step_norm": float(torch.linalg.norm(refresh_step).item()),
                "candidate_delta_norm": float(
                    torch.linalg.norm(refresh_step - natural_step).item()
                ),
                "schedule_hash": messages["schedule_hash"],
                "local_validation_hash": local_validation_hash,
                "natural_replay_error": natural_error,
                "refresh_replay_error": refresh_error,
            })
        global_vector = chosen_vector
        server_state = chosen_state
        history.append(global_vector.clone())
        validation_loss = float("nan")
        validation_accuracy = float("nan")
        if (
            round_index % max(1, int(evaluation_cfg.get("interval", 5))) == 0
            or round_index == params.rounds - 1
        ):
            validation_loss, validation_accuracy = evaluate(
                template, global_vector, data.validation,
                batch_size=int(evaluation_cfg.get("batch_size", 256)),
                max_batches=(
                    None if evaluation_cfg.get("max_validation_batches") is None
                    else int(evaluation_cfg["max_validation_batches"])
                ), device=device,
            )
            validation_points.append(
                (round_index, float(validation_loss), float(validation_accuracy))
            )
        trace.append({
            "dataset": dataset_name, "model": model_name,
            "seed": int(params.seed), "operator": operator,
            "scenario": params.scenario, "arm": params.arm,
            "round": round_index, "communication_round": round_index + 1,
            "measured": int(measured), "selected_action": selected_action,
            "schedule_hash": messages["schedule_hash"],
            "global_sha256": _tensor_hash(global_vector),
            "validation_loss": validation_loss,
            "validation_accuracy": validation_accuracy,
        })

    final_validation_loss, final_validation_accuracy = evaluate(
        template, global_vector, data.validation,
        batch_size=int(evaluation_cfg.get("batch_size", 256)),
        max_batches=(
            None if evaluation_cfg.get("max_validation_batches") is None
            else int(evaluation_cfg["max_validation_batches"])
        ), device=device,
    )
    if record_test:
        final_test_loss, final_test_accuracy = evaluate(
            template, global_vector, data.test,
            batch_size=int(evaluation_cfg.get("batch_size", 256)),
            max_batches=(
                None if evaluation_cfg.get("max_test_batches") is None
                else int(evaluation_cfg["max_test_batches"])
            ), device=device,
        )
    else:
        final_test_loss = float("nan")
        final_test_accuracy = float("nan")
    rounds_eval = np.asarray([value[0] for value in validation_points], dtype=float)
    loss_eval = np.asarray([value[1] for value in validation_points], dtype=float)
    accuracy_eval = np.asarray([value[2] for value in validation_points], dtype=float)
    if len(rounds_eval) >= 2 and rounds_eval[-1] > rounds_eval[0]:
        validation_loss_auc = float(
            np.trapezoid(loss_eval, rounds_eval) / (rounds_eval[-1] - rounds_eval[0])
        )
        validation_accuracy_auc = float(
            np.trapezoid(accuracy_eval, rounds_eval)
            / (rounds_eval[-1] - rounds_eval[0])
        )
    else:
        validation_loss_auc = float(loss_eval.mean())
        validation_accuracy_auc = float(accuracy_eval.mean())
    summary = {
        "dataset": dataset_name, "model": model_name,
        "seed": int(params.seed), "operator": operator,
        "scenario": params.scenario, "arm": params.arm,
        "rounds": int(params.rounds), "events": len(events),
        "initial_model_sha256": initial_hash,
        "final_model_sha256": _tensor_hash(global_vector),
        "total_local_steps": total_local_steps,
        "total_local_examples": total_local_examples,
        "total_refresh_steps": total_refresh_steps,
        "total_refresh_examples": total_refresh_examples,
        "total_refresh_uploads": total_refresh_uploads,
        "total_local_validation_examples": total_local_validation_examples,
        "total_control_examples": total_control_examples,
        "total_audit_examples": total_audit_examples,
        "applied_actions": applied_actions,
        "model_commits": model_commits,
        "optimizer_state_commits": optimizer_state_commits,
        "applied_confident_benefit": applied_confident_benefit,
        "applied_confident_harm": applied_confident_harm,
        "applied_indeterminate": applied_indeterminate,
        "applied_exact_negative": applied_exact_negative,
        "cumulative_online_audit_gain": cumulative_online_audit_gain,
        "final_validation_loss": float(final_validation_loss),
        "final_validation_accuracy": float(final_validation_accuracy),
        "validation_loss_auc": validation_loss_auc,
        "validation_accuracy_auc": validation_accuracy_auc,
        "final_test_loss": float(final_test_loss),
        "final_test_accuracy": float(final_test_accuracy),
        "test_outcomes_recorded": int(record_test),
        "local_train_validation_overlap": int(local_train_overlap),
        "control_split_overlap": int(control_split_overlap),
        "control_audit_overlap": int(control_audit_overlap),
        "local_validation_hash": local_validation_hash,
        "max_natural_replay_error": max_natural_replay_error,
        "max_refresh_replay_error": max_refresh_replay_error,
    }
    return summary, trace, events
