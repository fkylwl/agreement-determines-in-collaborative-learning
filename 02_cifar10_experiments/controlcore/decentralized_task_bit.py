from __future__ import annotations

from dataclasses import dataclass
import hashlib
from typing import Any

import numpy as np
import torch
from torch.utils.data import Subset

from .action_exposure_allocation import action_exposure_scores
from .experiment import CifarData, configure_determinism, flatten_parameters, seed_everything
from .horizon_branches import _apply_stack, _audit_loss_accuracy
from .model import make_cifar_model
from .phase_performance import _tensor_hash, _weighted_frobenius, split_direction_safety_probe
from .selective_refresh import _local_messages, _refreshed_stack
from .shadow_commit import paired_loss_gain, lower_confidence_bound, split_probe_shards
from .task_step_routing_v2 import compatibility_risk_score


DECENTRALIZED_BIT_EVENT_COLUMNS = [
    "dataset", "model", "seed", "operator", "scenario", "event_id",
    "communication_round", "policy", "committee_size", "samples_per_client",
    "vote_rule", "positive_votes", "negative_votes", "zero_votes",
    "local_authorized", "local_bits", "local_validation_examples",
    "committee_hash", "committee_training_overlap", "central_authorized",
    "selection_lcb", "confirmation_lcb", "audit_gain", "audit_beneficial",
    "audit_harmful", "audit_se", "audit_lcb", "audit_ucb",
    "audit_confident_beneficial", "audit_confident_harmful",
    "audit_indeterminate", "action_exposure", "compatibility_risk",
    "dispersion_score", "schedule_hash",
]


@dataclass(frozen=True)
class DecentralizedTaskBitParams:
    scenario: str
    seed: int
    dirichlet_alpha: float
    learning_rate: float
    local_epochs: int
    client_fraction: float
    delay: int
    rounds: int
    operator: str


def local_bit_policies(config: dict[str, Any]) -> list[tuple[str, int, int, str]]:
    local_cfg = config["decentralized_task_bit"]
    policies: list[tuple[str, int, int, str]] = []
    for committee_size in [int(value) for value in local_cfg["committee_sizes"]]:
        for samples in [int(value) for value in local_cfg["samples_per_client"]]:
            for rule in [str(value) for value in local_cfg["vote_rules"]]:
                if committee_size == 1 and rule == "unanimous":
                    continue
                name = f"{rule}_k{committee_size}_n{samples}"
                policies.append((name, committee_size, samples, rule))
    if not policies or len({item[0] for item in policies}) != len(policies):
        raise ValueError("Decentralized task-bit policy grid is invalid")
    return policies


def split_client_validation_partitions(
    partitions: list[np.ndarray],
    *,
    validation_examples: int,
    seed: int,
) -> tuple[list[np.ndarray], list[np.ndarray]]:
    if int(validation_examples) < 1:
        raise ValueError("validation_examples must be positive")
    train_partitions: list[np.ndarray] = []
    validation_partitions: list[np.ndarray] = []
    for client_id, partition in enumerate(partitions):
        values = np.asarray(partition, dtype=np.int64)
        if len(values) <= int(validation_examples):
            raise ValueError(
                f"Client {client_id} has insufficient data for local validation"
            )
        rng = np.random.default_rng(int(seed) + client_id * 1_000_003)
        order = rng.permutation(values)
        validation = order[: int(validation_examples)].astype(np.int64)
        training = np.sort(order[int(validation_examples):]).astype(np.int64)
        train_partitions.append(training)
        validation_partitions.append(validation)
    return train_partitions, validation_partitions


def deterministic_validation_committee(
    *,
    clients: int,
    excluded: np.ndarray,
    committee_size: int,
    seed: int,
    round_index: int,
) -> np.ndarray:
    eligible = np.asarray(
        sorted(set(range(int(clients))) - set(int(value) for value in excluded)),
        dtype=np.int64,
    )
    if len(eligible) < int(committee_size):
        raise ValueError("Not enough nontraining clients for the validation committee")
    payload = f"{seed}:{round_index}:decentralized-task-bit"
    offset = int.from_bytes(hashlib.sha256(payload.encode("ascii")).digest()[:8], "little")
    rng = np.random.default_rng(offset)
    return eligible[rng.permutation(len(eligible))[: int(committee_size)]]


def authorize_local_bits(bits: np.ndarray, rule: str) -> bool:
    values = np.asarray(bits, dtype=int)
    if values.ndim != 1 or len(values) == 0 or not np.isin(values, [-1, 0, 1]).all():
        raise ValueError("Local task bits must be a nonempty vector in {-1,0,1}")
    positive = int((values > 0).sum())
    if rule == "strict_majority":
        return bool(positive > len(values) / 2.0)
    if rule == "unanimous":
        return bool(positive == len(values))
    raise ValueError(f"Unsupported local vote rule: {rule}")


def classify_audit_interval(lcb: float, ucb: float) -> tuple[int, int, int]:
    if not np.isfinite([lcb, ucb]).all() or float(lcb) > float(ucb):
        raise ValueError("Audit interval must be finite and ordered")
    beneficial = int(float(lcb) > 0.0)
    harmful = int(float(ucb) < 0.0)
    indeterminate = int(not beneficial and not harmful)
    return beneficial, harmful, indeterminate


def run_decentralized_task_bit_cifar(
    *,
    data: CifarData,
    partitions: list[np.ndarray],
    local_validation_indices: list[np.ndarray],
    params: DecentralizedTaskBitParams,
    config: dict[str, Any],
) -> tuple[dict[str, Any], list[dict[str, Any]], list[dict[str, Any]]]:
    seed_everything(params.seed)
    train_cfg = config["training"]
    local_cfg = config["decentralized_task_bit"]
    probe_cfg = config["probe"]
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
    proximal_mu = (
        float(config.get("federated", {}).get("fedprox_mu", 0.01))
        if operator == "fedprox" else 0.0
    )
    measurement_rounds = [int(value) for value in local_cfg["measurement_rounds"]]
    if measurement_rounds != sorted(set(measurement_rounds)):
        raise ValueError("measurement_rounds must be sorted and unique")
    measurement_indices = {value - 1 for value in measurement_rounds}
    policies = local_bit_policies(config)
    max_committee = max(item[1] for item in policies)
    max_samples = max(item[2] for item in policies)
    if min(len(values) for values in local_validation_indices) < max_samples:
        raise ValueError("Local validation partitions do not support the policy grid")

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
    event_outcomes: list[dict[str, int]] = []
    total_local_steps = 0
    total_local_examples = 0
    refresh_steps = 0
    refresh_examples = 0
    refresh_uploads = 0
    zero_delay_integrity = True
    max_natural_replay_error = 0.0
    max_refresh_replay_error = 0.0
    z_value = float(local_cfg.get("z_value", 1.645))
    audit_z_value = float(local_cfg.get("audit_z_value", 1.96))
    minimum_lcb = float(local_cfg.get("minimum_lcb", 0.0))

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
            observer_noise_relative=float(local_cfg["observer_noise_relative"]),
            eps=eps,
        )
        measured = round_index in measurement_indices
        if measured:
            event_index = len(event_outcomes)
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
                candidate_vector=refresh_vector, dataset=selection_shards[event_index],
                batch_size=int(probe_cfg.get("selection_batch_size", 128)),
                max_batches=None, device=device,
            )
            confirmation_values = paired_loss_gain(
                template=template, natural_vector=natural_vector,
                candidate_vector=refresh_vector, dataset=confirmation_shards[event_index],
                batch_size=int(probe_cfg.get("confirmation_batch_size", 128)),
                max_batches=None, device=device,
            )
            _, _, selection_lcb = lower_confidence_bound(selection_values, z_value)
            _, _, confirmation_lcb = lower_confidence_bound(confirmation_values, z_value)
            central_authorized = bool(
                selection_lcb > minimum_lcb and confirmation_lcb > minimum_lcb
            )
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
                audit_values, audit_z_value
            )
            audit_ucb = float(audit_gain + audit_z_value * audit_se)
            (
                audit_confident_beneficial,
                audit_confident_harmful,
                audit_indeterminate,
            ) = classify_audit_interval(audit_lcb, audit_ucb)
            committee = deterministic_validation_committee(
                clients=len(partitions), excluded=messages["selected"],
                committee_size=max_committee, seed=params.seed,
                round_index=round_index,
            )
            committee_overlap = len(
                set(int(value) for value in committee).intersection(
                    int(value) for value in messages["selected"]
                )
            )
            validation_indices = [
                int(index)
                for client_id in committee
                for index in local_validation_indices[int(client_id)][:max_samples]
            ]
            local_values = paired_loss_gain(
                template=template, natural_vector=natural_vector,
                candidate_vector=refresh_vector,
                dataset=Subset(data.train_eval, validation_indices),
                batch_size=int(local_cfg.get("local_validation_batch_size", 256)),
                max_batches=None, device=device,
            ).reshape(max_committee, max_samples)
            received_centered = messages["received_stack"] - messages["received_mean"]
            dispersion_score = _weighted_frobenius(
                received_centered, messages["weights"]
            )
            exposure = action_exposure_scores(
                natural_step=natural_step, refresh_step=refresh_step,
                compatibility_risk=float(risk["compatibility_risk"]),
                operator_gain=float(risk["operator_gain"]),
                dispersion_score=dispersion_score, eps=eps,
            )
            committee_hash = hashlib.sha256(
                ";".join(str(int(value)) for value in committee).encode("ascii")
            ).hexdigest()
            for policy, committee_size, samples, rule in policies:
                client_means = local_values[:committee_size, :samples].mean(axis=1)
                bits = np.sign(client_means).astype(int)
                local_authorized = authorize_local_bits(bits, rule)
                events.append({
                    "dataset": dataset_name, "model": model_name,
                    "seed": int(params.seed), "operator": operator,
                    "scenario": params.scenario, "event_id": event_index + 1,
                    "communication_round": round_index + 1, "policy": policy,
                    "committee_size": committee_size,
                    "samples_per_client": samples, "vote_rule": rule,
                    "positive_votes": int((bits > 0).sum()),
                    "negative_votes": int((bits < 0).sum()),
                    "zero_votes": int((bits == 0).sum()),
                    "local_authorized": int(local_authorized),
                    "local_bits": committee_size,
                    "local_validation_examples": committee_size * samples,
                    "committee_hash": committee_hash,
                    "committee_training_overlap": committee_overlap,
                    "central_authorized": int(central_authorized),
                    "selection_lcb": selection_lcb,
                    "confirmation_lcb": confirmation_lcb,
                    "audit_gain": audit_gain,
                    "audit_beneficial": int(audit_gain > 0.0),
                    "audit_harmful": int(audit_gain < 0.0),
                    "audit_se": audit_se,
                    "audit_lcb": audit_lcb,
                    "audit_ucb": audit_ucb,
                    "audit_confident_beneficial": audit_confident_beneficial,
                    "audit_confident_harmful": audit_confident_harmful,
                    "audit_indeterminate": audit_indeterminate,
                    "action_exposure": exposure["action_exposure"],
                    "compatibility_risk": float(risk["compatibility_risk"]),
                    "dispersion_score": dispersion_score,
                    "schedule_hash": messages["schedule_hash"],
                })
            event_outcomes.append({
                "harmful": int(audit_gain < 0.0),
                "beneficial": int(audit_gain > 0.0),
                "central_authorized": int(central_authorized),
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
            "global_sha256": _tensor_hash(global_vector),
        })

    final_loss, final_accuracy = _audit_loss_accuracy(
        template, global_vector, data, config, device
    )
    summary = {
        "dataset": dataset_name, "model": model_name,
        "seed": int(params.seed), "operator": operator,
        "scenario": params.scenario, "rounds": int(params.rounds),
        "measurement_events": len(event_outcomes),
        "policy_rows": len(events), "policies": len(policies),
        "total_local_steps": total_local_steps,
        "total_local_examples": total_local_examples,
        "refresh_steps": refresh_steps, "refresh_examples": refresh_examples,
        "refresh_uploads": refresh_uploads,
        "local_validation_examples_per_client": int(
            min(len(values) for values in local_validation_indices)
        ),
        "local_train_validation_overlap": int(local_train_overlap),
        "control_split_overlap": control_split_overlap,
        "control_audit_overlap": control_audit_overlap,
        "zero_delay_rows_unchanged": int(zero_delay_integrity),
        "max_natural_replay_error": max_natural_replay_error,
        "max_refresh_replay_error": max_refresh_replay_error,
        "harmful_candidates": int(sum(row["harmful"] for row in event_outcomes)),
        "beneficial_candidates": int(sum(row["beneficial"] for row in event_outcomes)),
        "central_authorized_candidates": int(
            sum(row["central_authorized"] for row in event_outcomes)
        ),
        "measurement_is_observational": 1,
        "final_audit_loss": float(final_loss),
        "final_audit_accuracy": float(final_accuracy),
        "final_model_sha256": _tensor_hash(global_vector),
    }
    return summary, trace, events
