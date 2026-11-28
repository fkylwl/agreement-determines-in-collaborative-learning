from __future__ import annotations

from dataclasses import dataclass
import hashlib
import math
from typing import Any

import numpy as np
import torch
from scipy import stats
from torch.utils.data import Subset

from .action_exposure_allocation import action_exposure_scores
from .decentralized_task_bit import (
    classify_audit_interval,
    deterministic_validation_committee,
)
from .experiment import CifarData, configure_determinism, flatten_parameters, seed_everything
from .horizon_branches import _apply_stack, _audit_loss_accuracy
from .model import make_cifar_model
from .phase_performance import _tensor_hash, _weighted_frobenius, split_direction_safety_probe
from .selective_refresh import _local_messages, _refreshed_stack
from .shadow_commit import lower_confidence_bound, paired_loss_gain, split_probe_shards
from .task_step_routing_v2 import compatibility_risk_score


SIGNED_MARGIN_EVENT_COLUMNS = [
    "dataset", "model", "seed", "operator", "scenario", "event_id",
    "communication_round", "policy", "committee_size", "samples_per_client",
    "weighting", "coverage_mode", "uncertainty_mode", "response_mean",
    "response_se_between", "response_se_within",
    "response_se", "response_lcb", "critical_value", "effective_clients",
    "client_response_min", "client_response_max", "positive_clients",
    "negative_clients", "zero_clients", "local_authorized", "uploaded_scalars",
    "uploaded_bits", "local_validation_examples", "committee_hash",
    "committee_training_overlap", "central_authorized", "selection_lcb",
    "confirmation_lcb", "audit_gain", "audit_beneficial", "audit_harmful",
    "audit_se", "audit_lcb", "audit_ucb", "audit_confident_beneficial",
    "audit_confident_harmful", "audit_indeterminate", "action_exposure",
    "compatibility_risk", "dispersion_score", "schedule_hash",
]


@dataclass(frozen=True)
class DecentralizedSignedMarginParams:
    scenario: str
    seed: int
    dirichlet_alpha: float
    learning_rate: float
    local_epochs: int
    client_fraction: float
    delay: int
    rounds: int
    operator: str


def signed_margin_policies(config: dict[str, Any]) -> list[tuple[str, int, int, str]]:
    margin_cfg = config["decentralized_signed_margin"]
    policy_family = str(margin_cfg.get("policy_family", "margin"))
    policies: list[tuple[str, int, int, str]] = []
    for committee_size in [int(value) for value in margin_cfg["committee_sizes"]]:
        for samples in [int(value) for value in margin_cfg["samples_per_client"]]:
            for weighting in [str(value) for value in margin_cfg["weightings"]]:
                if committee_size < 2 or samples < 2:
                    raise ValueError("Signed-margin policies require at least two clients and samples")
                if weighting not in {"uniform", "population"}:
                    raise ValueError(f"Unsupported signed-margin weighting: {weighting}")
                name = f"{policy_family}_{weighting}_k{committee_size}_n{samples}"
                policies.append((name, committee_size, samples, weighting))
    if not policies or len({item[0] for item in policies}) != len(policies):
        raise ValueError("Decentralized signed-margin policy grid is invalid")
    return policies


def aggregate_signed_margin(
    client_means: np.ndarray,
    client_ses: np.ndarray,
    client_weights: np.ndarray,
    *,
    confidence: float,
) -> dict[str, float]:
    means = np.asarray(client_means, dtype=float)
    ses = np.asarray(client_ses, dtype=float)
    weights = np.asarray(client_weights, dtype=float)
    if means.ndim != 1 or len(means) < 2:
        raise ValueError("At least two client means are required")
    if ses.shape != means.shape or weights.shape != means.shape:
        raise ValueError("Client means, standard errors, and weights must align")
    if not np.isfinite(np.concatenate([means, ses, weights])).all():
        raise ValueError("Signed-margin inputs must be finite")
    if (ses < 0.0).any() or (weights <= 0.0).any():
        raise ValueError("Client standard errors must be nonnegative and weights positive")
    if not 0.5 < float(confidence) < 1.0:
        raise ValueError("confidence must lie in (0.5, 1)")

    normalized = weights / weights.sum()
    mean = float(np.dot(normalized, means))
    sum_sq = float(np.dot(normalized, normalized))
    effective_clients = float(1.0 / sum_sq)
    variance_denom = max(1e-12, 1.0 - sum_sq)
    between_variance = float(
        np.dot(normalized, np.square(means - mean)) / variance_denom
    )
    se_between = float(math.sqrt(max(0.0, between_variance / effective_clients)))
    se_within = float(math.sqrt(np.sum(np.square(normalized * ses))))
    response_se = max(se_between, se_within)
    degrees_freedom = max(1, int(math.floor(effective_clients)) - 1)
    critical = float(stats.t.ppf(float(confidence), degrees_freedom))
    lcb = float(mean - critical * response_se)
    return {
        "mean": mean,
        "se_between": se_between,
        "se_within": se_within,
        "se": response_se,
        "critical_value": critical,
        "effective_clients": effective_clients,
        "lcb": lcb,
    }


def aggregate_sufficient_margin(
    client_means: np.ndarray,
    client_ses: np.ndarray,
    client_weights: np.ndarray,
    *,
    samples_per_client: int,
    confidence: float,
) -> dict[str, float]:
    means = np.asarray(client_means, dtype=float)
    ses = np.asarray(client_ses, dtype=float)
    weights = np.asarray(client_weights, dtype=float)
    if means.ndim != 1 or len(means) < 2:
        raise ValueError("At least two client means are required")
    if ses.shape != means.shape or weights.shape != means.shape:
        raise ValueError("Client means, standard errors, and weights must align")
    if not np.isfinite(np.concatenate([means, ses, weights])).all():
        raise ValueError("Sufficient-margin inputs must be finite")
    if (ses < 0.0).any() or (weights <= 0.0).any():
        raise ValueError("Client standard errors must be nonnegative and weights positive")
    if int(samples_per_client) < 2:
        raise ValueError("samples_per_client must be at least two")
    if not 0.5 < float(confidence) < 1.0:
        raise ValueError("confidence must lie in (0.5, 1)")

    normalized = weights / weights.sum()
    mean = float(np.dot(normalized, means))
    sum_sq = float(np.dot(normalized, normalized))
    effective_clients = float(1.0 / sum_sq)
    variance_denom = max(1e-12, 1.0 - sum_sq)
    between_variance = float(
        np.dot(normalized, np.square(means - mean)) / variance_denom
    )
    se_between = float(math.sqrt(max(0.0, between_variance / effective_clients)))
    variance_terms = np.square(normalized * ses)
    within_variance = float(variance_terms.sum())
    se_within = float(math.sqrt(max(0.0, within_variance)))
    if within_variance <= 0.0:
        degrees_freedom = float(len(means) * (int(samples_per_client) - 1))
    else:
        denominator = float(
            np.square(variance_terms).sum() / (int(samples_per_client) - 1)
        )
        degrees_freedom = float(
            within_variance * within_variance / max(1e-12, denominator)
        )
    critical = float(stats.t.ppf(float(confidence), max(1.0, degrees_freedom)))
    lcb = float(mean - critical * se_within)
    return {
        "mean": mean,
        "se_between": se_between,
        "se_within": se_within,
        "se": se_within,
        "critical_value": critical,
        "effective_clients": effective_clients,
        "degrees_freedom": degrees_freedom,
        "lcb": lcb,
    }


def run_decentralized_signed_margin_cifar(
    *,
    data: CifarData,
    partitions: list[np.ndarray],
    local_validation_indices: list[np.ndarray],
    params: DecentralizedSignedMarginParams,
    config: dict[str, Any],
) -> tuple[dict[str, Any], list[dict[str, Any]], list[dict[str, Any]]]:
    seed_everything(params.seed)
    train_cfg = config["training"]
    margin_cfg = config["decentralized_signed_margin"]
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
    measurement_rounds = [int(value) for value in margin_cfg["measurement_rounds"]]
    if measurement_rounds != sorted(set(measurement_rounds)):
        raise ValueError("measurement_rounds must be sorted and unique")
    measurement_indices = {value - 1 for value in measurement_rounds}
    policies = signed_margin_policies(config)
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
    population_sizes = np.asarray([
        len(train) + len(validation)
        for train, validation in zip(partitions, local_validation_indices, strict=True)
    ], dtype=float)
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
    central_z = float(margin_cfg.get("central_z_value", 1.645))
    audit_z = float(margin_cfg.get("audit_z_value", 1.96))
    confidence = float(margin_cfg.get("lcb_confidence", 0.95))
    minimum_lcb = float(margin_cfg.get("minimum_lcb", 0.0))
    scalar_bits = int(margin_cfg.get("scalar_bits", 32))
    coverage_mode = str(margin_cfg.get("coverage_mode", "nontraining_committee"))
    uncertainty_mode = str(margin_cfg.get("uncertainty_mode", "hierarchical_max"))
    if coverage_mode not in {"nontraining_committee", "all_parties"}:
        raise ValueError(f"Unsupported coverage mode: {coverage_mode}")
    if uncertainty_mode not in {"hierarchical_max", "finite_population_sufficient"}:
        raise ValueError(f"Unsupported uncertainty mode: {uncertainty_mode}")
    if coverage_mode == "all_parties" and uncertainty_mode != "finite_population_sufficient":
        raise ValueError("All-party coverage requires finite-population uncertainty")
    if coverage_mode == "all_parties" and any(
        item[1] != len(partitions) for item in policies
    ):
        raise ValueError("All-party policies must include every client")
    if scalar_bits < 1:
        raise ValueError("scalar_bits must be positive")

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
            observer_noise_relative=float(margin_cfg["observer_noise_relative"]),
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
            _, _, selection_lcb = lower_confidence_bound(selection_values, central_z)
            _, _, confirmation_lcb = lower_confidence_bound(confirmation_values, central_z)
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
                audit_values, audit_z
            )
            audit_ucb = float(audit_gain + audit_z * audit_se)
            audit_benefit, audit_harm, audit_indeterminate = classify_audit_interval(
                audit_lcb, audit_ucb
            )
            if coverage_mode == "all_parties":
                committee = np.arange(len(partitions), dtype=np.int64)
            else:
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
                batch_size=int(margin_cfg.get("local_validation_batch_size", 256)),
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
            for policy, committee_size, samples, weighting in policies:
                values = local_values[:committee_size, :samples]
                client_means = values.mean(axis=1)
                client_ses = values.std(axis=1, ddof=1) / math.sqrt(samples)
                if weighting == "population":
                    client_weights = population_sizes[committee[:committee_size]]
                else:
                    client_weights = np.ones(committee_size, dtype=float)
                if uncertainty_mode == "finite_population_sufficient":
                    aggregate = aggregate_sufficient_margin(
                        client_means, client_ses, client_weights,
                        samples_per_client=samples,
                        confidence=confidence,
                    )
                else:
                    aggregate = aggregate_signed_margin(
                        client_means, client_ses, client_weights,
                        confidence=confidence,
                    )
                local_authorized = bool(aggregate["lcb"] > minimum_lcb)
                events.append({
                    "dataset": dataset_name, "model": model_name,
                    "seed": int(params.seed), "operator": operator,
                    "scenario": params.scenario, "event_id": event_index + 1,
                    "communication_round": round_index + 1, "policy": policy,
                    "committee_size": committee_size,
                    "samples_per_client": samples, "weighting": weighting,
                    "coverage_mode": coverage_mode,
                    "uncertainty_mode": uncertainty_mode,
                    "response_mean": aggregate["mean"],
                    "response_se_between": aggregate["se_between"],
                    "response_se_within": aggregate["se_within"],
                    "response_se": aggregate["se"],
                    "response_lcb": aggregate["lcb"],
                    "critical_value": aggregate["critical_value"],
                    "effective_clients": aggregate["effective_clients"],
                    "client_response_min": float(client_means.min()),
                    "client_response_max": float(client_means.max()),
                    "positive_clients": int((client_means > 0.0).sum()),
                    "negative_clients": int((client_means < 0.0).sum()),
                    "zero_clients": int((client_means == 0.0).sum()),
                    "local_authorized": int(local_authorized),
                    "uploaded_scalars": int(2 * committee_size),
                    "uploaded_bits": int(2 * committee_size * scalar_bits),
                    "local_validation_examples": int(committee_size * samples),
                    "committee_hash": committee_hash,
                    "committee_training_overlap": committee_overlap,
                    "central_authorized": int(central_authorized),
                    "selection_lcb": selection_lcb,
                    "confirmation_lcb": confirmation_lcb,
                    "audit_gain": audit_gain,
                    "audit_beneficial": int(audit_gain > 0.0),
                    "audit_harmful": int(audit_gain < 0.0),
                    "audit_se": audit_se, "audit_lcb": audit_lcb,
                    "audit_ucb": audit_ucb,
                    "audit_confident_beneficial": audit_benefit,
                    "audit_confident_harmful": audit_harm,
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
