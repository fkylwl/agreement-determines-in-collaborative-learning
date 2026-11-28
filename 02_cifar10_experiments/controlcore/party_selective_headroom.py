from __future__ import annotations

from dataclasses import dataclass
import hashlib
from typing import Any

import numpy as np
import torch

from .accuracy_aligned_aggregation import _client_candidate_responses, _make_model
from .decentralized_signed_margin import aggregate_sufficient_margin
from .experiment import (
    CifarData,
    configure_determinism,
    flatten_parameters,
    seed_everything,
)
from .horizon_branches import _apply_stack, _local_messages
from .phase_performance import _tensor_hash
from .response_state_aggregation import rotating_response_indices


@dataclass(frozen=True)
class PartySelectiveHeadroomParams:
    scenario: str
    seed: int
    dirichlet_alpha: float
    learning_rate: float
    local_epochs: int
    client_fraction: float
    delay: int
    rounds: int
    operator: str


def party_selective_weights(
    base_weights: torch.Tensor,
    *,
    slot: int,
    mode: str,
    downweight_factor: float,
) -> torch.Tensor:
    values = base_weights.view(-1).clone()
    if not 0 <= int(slot) < len(values):
        raise ValueError("Party-selective slot is out of range")
    if mode == "downweight":
        if not 0.0 < float(downweight_factor) < 1.0:
            raise ValueError("downweight_factor must lie in (0, 1)")
        values[int(slot)] *= float(downweight_factor)
    elif mode == "exclude":
        if len(values) < 2:
            raise ValueError("Cannot exclude the only active party")
        values[int(slot)] = 0.0
    else:
        raise ValueError(f"Unsupported party-selective mode: {mode!r}")
    total = float(values.sum().item())
    if total <= 0.0:
        raise ValueError("Party-selective weights have zero mass")
    return (values / total).view(-1, 1)


def select_one_se_candidate(
    correctness_means: list[float],
    correctness_ses: list[float],
    loss_means: list[float],
    *,
    one_se_multiplier: float,
) -> tuple[int, list[bool]]:
    if not (
        len(correctness_means) == len(correctness_ses) == len(loss_means)
        and correctness_means
    ):
        raise ValueError("Party-selective response vectors are incompatible")
    top = int(np.argmax(np.asarray(correctness_means, dtype=float)))
    threshold = (
        float(correctness_means[top])
        - float(one_se_multiplier) * float(correctness_ses[top])
    )
    near_best = [float(value) >= threshold for value in correctness_means]
    supported = [index for index, value in enumerate(near_best) if value]
    best_loss = max(float(loss_means[index]) for index in supported)
    tied = [index for index in supported if float(loss_means[index]) == best_loss]
    return min(tied), near_best


def deterministic_nonidentity_permutation(
    count: int, *, seed: int, round_index: int
) -> np.ndarray:
    if int(count) < 2:
        raise ValueError("A shuffled candidate control requires two candidates")
    rng = np.random.default_rng(
        int(seed) * 1_000_003 + int(round_index) * 9_176 + 20260824
    )
    permutation = rng.permutation(int(count))
    if np.array_equal(permutation, np.arange(int(count))):
        permutation = np.roll(permutation, 1)
    return permutation


def _aggregate_gains(
    natural_losses: np.ndarray,
    natural_correct: np.ndarray,
    candidate_losses: np.ndarray,
    candidate_correct: np.ndarray,
    population_sizes: np.ndarray,
    *,
    samples: int,
    confidence: float,
) -> dict[str, float]:
    loss_gains = natural_losses - candidate_losses
    correctness_gains = candidate_correct - natural_correct
    output: dict[str, float] = {}
    for prefix, gains in [("loss", loss_gains), ("correctness", correctness_gains)]:
        client_means = gains.mean(axis=1)
        client_ses = gains.std(axis=1, ddof=1) / np.sqrt(int(samples))
        aggregate = aggregate_sufficient_margin(
            client_means,
            client_ses,
            population_sizes,
            samples_per_client=int(samples),
            confidence=float(confidence),
        )
        output[f"{prefix}_mean"] = float(aggregate["mean"])
        output[f"{prefix}_se"] = float(aggregate["se"])
        output[f"{prefix}_lcb"] = float(aggregate["lcb"])
    output["repair_rate"] = float(np.mean(
        (natural_correct == 0.0) & (candidate_correct == 1.0)
    ))
    output["harm_rate"] = float(np.mean(
        (natural_correct == 1.0) & (candidate_correct == 0.0)
    ))
    return output


def run_party_selective_headroom_cifar(
    *,
    data: CifarData,
    partitions: list[np.ndarray],
    selection_indices: list[np.ndarray],
    audit_indices: list[np.ndarray],
    params: PartySelectiveHeadroomParams,
    config: dict[str, Any],
) -> tuple[dict[str, Any], list[dict[str, Any]], list[dict[str, Any]]]:
    seed_everything(params.seed)
    cfg = config["party_selective_headroom"]
    train_cfg = config["training"]
    eps = float(config.get("eps", 1e-12))
    device = torch.device(str(train_cfg["device"]))
    configure_determinism(bool(train_cfg.get("deterministic", True)))
    if str(params.operator).lower() != "fedadam":
        raise ValueError("Party-selective headroom is initially FedAdam-only")
    if not (len(partitions) == len(selection_indices) == len(audit_indices)):
        raise ValueError("Training, selection, and audit partition counts differ")
    samples = int(cfg["samples_per_client"])
    confidence = float(cfg.get("response_confidence", 0.95))
    one_se_multiplier = float(cfg.get("one_se_multiplier", 1.0))
    downweight_factor = float(cfg.get("downweight_factor", 0.5))
    interval = int(cfg.get("measurement_interval", 5))
    first_round = int(cfg.get("first_measurement_round", 5))
    maximum_events = int(cfg.get("maximum_events", params.rounds))
    response_seed = int(cfg.get("response_seed", 2026082411))
    margin_temperature = float(cfg.get("margin_temperature", 1.0))
    population_sizes = np.asarray([
        len(train) + len(selection) + len(audit)
        for train, selection, audit in zip(
            partitions, selection_indices, audit_indices, strict=True
        )
    ], dtype=float)
    selection_hash = hashlib.sha256()
    audit_hash = hashlib.sha256()
    training_selection_overlap = 0
    training_audit_overlap = 0
    selection_audit_overlap = 0
    for client_id, (selection, audit) in enumerate(
        zip(selection_indices, audit_indices, strict=True)
    ):
        selection_hash.update(f"{client_id}:".encode("ascii"))
        selection_hash.update(np.asarray(selection, dtype=np.int64).tobytes())
        audit_hash.update(f"{client_id}:".encode("ascii"))
        audit_hash.update(np.asarray(audit, dtype=np.int64).tobytes())
        training = set(int(value) for value in partitions[client_id])
        selection_set = set(int(value) for value in selection)
        audit_set = set(int(value) for value in audit)
        training_selection_overlap += len(training.intersection(selection_set))
        training_audit_overlap += len(training.intersection(audit_set))
        selection_audit_overlap += len(selection_set.intersection(audit_set))
    template = _make_model(config)
    global_vector = flatten_parameters(template)
    initial_hash = _tensor_hash(global_vector)
    history = [global_vector.clone()]
    server_state: dict[str, Any] = {}
    trace: list[dict[str, Any]] = []
    events: list[dict[str, Any]] = []
    total_local_steps = 0
    total_local_examples = 0
    total_candidate_models = 0
    total_selection_examples = 0
    total_audit_examples = 0
    max_natural_replay_error = 0.0
    measured = 0

    for round_index in range(params.rounds):
        messages = _local_messages(
            template=template,
            data=data,
            partitions=partitions,
            global_vector=global_vector,
            history=history,
            params=params,
            config=config,
            round_index=round_index,
            proximal_mu=0.0,
            device=device,
        )
        total_local_steps += int(messages["local_steps"])
        total_local_examples += int(messages["local_examples"])
        natural_vector, natural_state, natural_step = _apply_stack(
            global_vector=global_vector,
            stack=messages["received_stack"],
            weights=messages["weights"],
            operator=params.operator,
            pre_state=server_state,
            server_cfg=config.get("server_optimizer", {}),
            eps=eps,
        )
        max_natural_replay_error = max(
            max_natural_replay_error,
            float(torch.linalg.norm(
                natural_vector - (global_vector + natural_step)
            ).item()),
        )
        should_measure = (
            round_index >= first_round
            and (round_index - first_round) % interval == 0
            and measured < maximum_events
        )
        if should_measure:
            selected_clients = [int(value) for value in messages["selected"]]
            candidate_specs: list[dict[str, Any]] = [{
                "candidate_id": "natural",
                "action": "natural",
                "slot": -1,
                "client_id": -1,
                "weights": messages["weights"],
                "vector": natural_vector,
            }]
            for slot, client_id in enumerate(selected_clients):
                for action in ["downweight", "exclude"]:
                    weights = party_selective_weights(
                        messages["weights"],
                        slot=slot,
                        mode=action,
                        downweight_factor=downweight_factor,
                    )
                    vector, _, _ = _apply_stack(
                        global_vector=global_vector,
                        stack=messages["received_stack"],
                        weights=weights,
                        operator=params.operator,
                        pre_state=server_state,
                        server_cfg=config.get("server_optimizer", {}),
                        eps=eps,
                    )
                    candidate_specs.append({
                        "candidate_id": f"{action}_slot{slot}",
                        "action": action,
                        "slot": slot,
                        "client_id": client_id,
                        "weights": weights,
                        "vector": vector,
                    })
            selection_round_indices = [
                rotating_response_indices(
                    values,
                    samples=samples,
                    round_index=round_index,
                    seed=response_seed + params.seed * 101 + client_id * 10_007,
                )
                for client_id, values in enumerate(selection_indices)
            ]
            audit_round_indices = [
                rotating_response_indices(
                    values,
                    samples=samples,
                    round_index=round_index,
                    seed=response_seed + 999_983 + params.seed * 103
                    + client_id * 10_009,
                )
                for client_id, values in enumerate(audit_indices)
            ]
            selection_responses = []
            audit_responses = []
            for candidate in candidate_specs:
                selection_responses.append(_client_candidate_responses(
                    template=template,
                    vector=candidate["vector"],
                    data=data,
                    client_indices=selection_round_indices,
                    margin_temperature=margin_temperature,
                    device=device,
                ))
                audit_responses.append(_client_candidate_responses(
                    template=template,
                    vector=candidate["vector"],
                    data=data,
                    client_indices=audit_round_indices,
                    margin_temperature=margin_temperature,
                    device=device,
                ))
            natural_selection = selection_responses[0]
            natural_audit = audit_responses[0]
            selection_metrics: list[dict[str, float]] = []
            audit_metrics: list[dict[str, float]] = []
            for selection_response, audit_response in zip(
                selection_responses, audit_responses, strict=True
            ):
                selection_metrics.append(_aggregate_gains(
                    natural_selection[0], natural_selection[2],
                    selection_response[0], selection_response[2],
                    population_sizes, samples=samples, confidence=confidence,
                ))
                audit_metrics.append(_aggregate_gains(
                    natural_audit[0], natural_audit[2],
                    audit_response[0], audit_response[2],
                    population_sizes, samples=samples, confidence=confidence,
                ))
            correctness_means = [value["correctness_mean"] for value in selection_metrics]
            correctness_ses = [value["correctness_se"] for value in selection_metrics]
            loss_means = [value["loss_mean"] for value in selection_metrics]
            selected_index, near_best = select_one_se_candidate(
                correctness_means,
                correctness_ses,
                loss_means,
                one_se_multiplier=one_se_multiplier,
            )
            nonnatural_count = len(candidate_specs) - 1
            permutation = deterministic_nonidentity_permutation(
                nonnatural_count, seed=params.seed, round_index=round_index
            )
            shuffled_correctness = list(correctness_means)
            shuffled_ses = list(correctness_ses)
            shuffled_loss = list(loss_means)
            shuffled_sources = list(range(len(candidate_specs)))
            for destination, source_offset in enumerate(permutation, start=1):
                source = int(source_offset) + 1
                shuffled_correctness[destination] = correctness_means[source]
                shuffled_ses[destination] = correctness_ses[source]
                shuffled_loss[destination] = loss_means[source]
                shuffled_sources[destination] = source
            shuffled_index, _ = select_one_se_candidate(
                shuffled_correctness,
                shuffled_ses,
                shuffled_loss,
                one_se_multiplier=one_se_multiplier,
            )
            random_rng = np.random.default_rng(
                params.seed * 2_000_003 + round_index * 7_919 + 20260824
            )
            random_index = int(random_rng.integers(0, len(candidate_specs)))
            oracle_index = max(
                range(len(candidate_specs)),
                key=lambda index: (
                    selection_metrics[index]["correctness_mean"],
                    selection_metrics[index]["loss_mean"],
                    -index,
                ),
            )
            policy_indices = {
                "response_selected": selected_index,
                "shuffled_selected": shuffled_index,
                "random_selected": random_index,
                "selection_oracle": oracle_index,
            }
            event_id = measured + 1
            for index, (candidate, selection, audit) in enumerate(zip(
                candidate_specs, selection_metrics, audit_metrics, strict=True
            )):
                events.append({
                    "dataset": str(config["dataset"].get("name", "cifar10")),
                    "model": str(train_cfg.get("model", "resnet8")),
                    "seed": int(params.seed),
                    "operator": str(params.operator),
                    "scenario": params.scenario,
                    "event_id": event_id,
                    "round": round_index,
                    "communication_round": round_index + 1,
                    "candidate_index": index,
                    "candidate_id": candidate["candidate_id"],
                    "action": candidate["action"],
                    "slot": int(candidate["slot"]),
                    "client_id": int(candidate["client_id"]),
                    "client_delay": (
                        -1 if int(candidate["slot"]) < 0
                        else int(messages["delays"][int(candidate["slot"])])
                    ),
                    "selection_correctness_gain": selection["correctness_mean"],
                    "selection_correctness_se": selection["correctness_se"],
                    "selection_loss_gain": selection["loss_mean"],
                    "selection_repair_rate": selection["repair_rate"],
                    "selection_harm_rate": selection["harm_rate"],
                    "audit_correctness_gain": audit["correctness_mean"],
                    "audit_correctness_se": audit["correctness_se"],
                    "audit_loss_gain": audit["loss_mean"],
                    "audit_repair_rate": audit["repair_rate"],
                    "audit_harm_rate": audit["harm_rate"],
                    "near_best": int(near_best[index]),
                    "response_selected": int(index == selected_index),
                    "shuffled_selected": int(index == shuffled_index),
                    "random_selected": int(index == random_index),
                    "selection_oracle": int(index == oracle_index),
                    "shuffled_response_source_index": shuffled_sources[index],
                })
            chosen = {
                name: {
                    "index": index,
                    "candidate_id": candidate_specs[index]["candidate_id"],
                    "audit_correctness_gain": audit_metrics[index]["correctness_mean"],
                    "audit_loss_gain": audit_metrics[index]["loss_mean"],
                }
                for name, index in policy_indices.items()
            }
            trace.append({
                "dataset": str(config["dataset"].get("name", "cifar10")),
                "model": str(train_cfg.get("model", "resnet8")),
                "seed": int(params.seed),
                "operator": str(params.operator),
                "scenario": params.scenario,
                "round": round_index,
                "communication_round": round_index + 1,
                "schedule_hash": messages["schedule_hash"],
                "measured": 1,
                "event_id": event_id,
                "active_clients": len(selected_clients),
                "candidate_count": len(candidate_specs),
                "near_best_count": int(sum(near_best)),
                **{
                    f"{name}_{field}": value
                    for name, record in chosen.items()
                    for field, value in record.items()
                },
            })
            total_candidate_models += len(candidate_specs)
            total_selection_examples += (
                len(candidate_specs) * len(partitions) * samples
            )
            total_audit_examples += len(candidate_specs) * len(partitions) * samples
            measured += 1
        else:
            trace.append({
                "dataset": str(config["dataset"].get("name", "cifar10")),
                "model": str(train_cfg.get("model", "resnet8")),
                "seed": int(params.seed),
                "operator": str(params.operator),
                "scenario": params.scenario,
                "round": round_index,
                "communication_round": round_index + 1,
                "schedule_hash": messages["schedule_hash"],
                "measured": 0,
                "event_id": 0,
                "active_clients": len(messages["selected"]),
                "candidate_count": 0,
                "near_best_count": 0,
            })
        global_vector = natural_vector
        server_state = natural_state
        history.append(global_vector.clone())

    summary = {
        "dataset": str(config["dataset"].get("name", "cifar10")),
        "model": str(train_cfg.get("model", "resnet8")),
        "seed": int(params.seed),
        "operator": str(params.operator),
        "scenario": params.scenario,
        "rounds": int(params.rounds),
        "events": measured,
        "initial_model_sha256": initial_hash,
        "final_model_sha256": _tensor_hash(global_vector),
        "selection_partition_sha256": selection_hash.hexdigest(),
        "audit_partition_sha256": audit_hash.hexdigest(),
        "training_selection_overlap": training_selection_overlap,
        "training_audit_overlap": training_audit_overlap,
        "selection_audit_overlap": selection_audit_overlap,
        "total_local_steps": total_local_steps,
        "total_local_examples": total_local_examples,
        "total_candidate_models": total_candidate_models,
        "total_selection_examples": total_selection_examples,
        "total_audit_examples": total_audit_examples,
        "max_natural_replay_error": max_natural_replay_error,
    }
    return summary, trace, events
