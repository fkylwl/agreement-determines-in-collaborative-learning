from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import math
from typing import Any

import numpy as np
import torch

from .accuracy_aligned_aggregation import _make_model
from .decentralized_signed_margin import aggregate_sufficient_margin
from .experiment import (
    CifarData,
    configure_determinism,
    evaluate,
    flatten_parameters,
    seed_everything,
)
from .horizon_branches import _apply_stack, _local_messages
from .phase_performance import _tensor_hash
from .response_state_aggregation import (
    _client_candidate_losses,
    rotating_response_indices,
    select_response_theta,
    shuffled_response_mapping,
)
from .staleness_weight_headroom import staleness_adjusted_weights


MINIMAL_TASK_RESPONSE_ARMS = {
    "natural",
    "fixed_theta",
    "full_ce_response",
    "minimal_binary_response",
    "shuffled_minimal_response",
}


@dataclass(frozen=True)
class MinimalTaskResponseParams:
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


def arm_design(
    arm: str, config: dict[str, Any]
) -> tuple[list[float], int, bool]:
    cfg = config["minimal_task_response"]
    full = [float(value) for value in cfg["full_candidate_thetas"]]
    minimal = [float(value) for value in cfg["minimal_candidate_thetas"]]
    fixed = float(cfg["fixed_theta"])
    if arm == "natural":
        return [0.0], 0, False
    if arm == "fixed_theta":
        return [fixed], 0, False
    if arm == "full_ce_response":
        return full, int(cfg["full_samples_per_client"]), False
    if arm == "minimal_binary_response":
        return minimal, int(cfg["minimal_samples_per_client"]), False
    if arm == "shuffled_minimal_response":
        return minimal, int(cfg["minimal_samples_per_client"]), True
    raise ValueError(f"Unsupported minimal task-response arm: {arm!r}")


def endpoint_outcomes_recorded(config: dict[str, Any]) -> bool:
    stage = str(config.get("protocol", {}).get("stage", "")).lower()
    if stage in {"smoke", "formal_holdout"}:
        return True
    if stage == "development":
        return False
    raise ValueError(f"Unsupported minimal task-response stage: {stage!r}")


def nested_response_indices(
    indices: np.ndarray,
    *,
    samples: int,
    full_samples: int,
    round_index: int,
    seed: int,
) -> np.ndarray:
    if int(samples) > int(full_samples):
        raise ValueError("Nested response sample count exceeds the full budget")
    full = rotating_response_indices(
        indices,
        samples=int(full_samples),
        round_index=int(round_index),
        seed=int(seed),
    )
    return full[:int(samples)]


def response_indices_hash(indices: list[np.ndarray]) -> str:
    digest = hashlib.sha256()
    for client_id, values in enumerate(indices):
        digest.update(f"{client_id}:".encode("ascii"))
        digest.update(np.asarray(values, dtype=np.int64).tobytes())
    return digest.hexdigest()


def run_minimal_task_response_cifar(
    *,
    data: CifarData,
    partitions: list[np.ndarray],
    local_response_indices: list[np.ndarray],
    params: MinimalTaskResponseParams,
    config: dict[str, Any],
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    seed_everything(params.seed)
    if params.arm not in MINIMAL_TASK_RESPONSE_ARMS:
        raise ValueError(f"Unsupported minimal task-response arm: {params.arm}")
    train_cfg = config["training"]
    eval_cfg = config["evaluation"]
    cfg = config["minimal_task_response"]
    eps = float(config.get("eps", 1e-12))
    device = torch.device(str(train_cfg["device"]))
    configure_determinism(bool(train_cfg.get("deterministic", True)))
    operator = str(params.operator).lower()
    if operator != "fedadam":
        raise ValueError("Minimal task response is initially FedAdam-only")
    if len(partitions) != len(local_response_indices):
        raise ValueError("Training and response partition counts differ")

    full_thetas = [float(value) for value in cfg["full_candidate_thetas"]]
    minimal_thetas = [float(value) for value in cfg["minimal_candidate_thetas"]]
    fixed_theta = float(cfg["fixed_theta"])
    if full_thetas != [0.0, 0.25, 0.5]:
        raise ValueError("Full CE comparator requires the frozen three-point grid")
    if minimal_thetas != [0.0, 0.5]:
        raise ValueError("Minimal response requires the frozen binary grid")
    if fixed_theta != 0.5:
        raise ValueError("Fixed comparator requires theta=0.5")
    if int(cfg["full_samples_per_client"]) != 8:
        raise ValueError("Full CE comparator requires eight samples per candidate")
    if int(cfg["minimal_samples_per_client"]) != 4:
        raise ValueError("Minimal response requires four samples per candidate")

    switch_penalty = float(cfg.get("switch_penalty", 0.001))
    confidence = float(cfg.get("response_confidence", 0.95))
    scalar_bits = int(cfg.get("scalar_bits", 32))
    response_seed = int(cfg.get("response_seed", 2026082511))
    clients = len(partitions)
    population_sizes = np.asarray([
        len(train) + len(response)
        for train, response in zip(
            partitions, local_response_indices, strict=True
        )
    ], dtype=float)
    response_hash = hashlib.sha256()
    overlap = 0
    for client_id, (train, response) in enumerate(zip(
        partitions, local_response_indices, strict=True
    )):
        response_hash.update(f"{client_id}:".encode("ascii"))
        response_hash.update(np.asarray(response, dtype=np.int64).tobytes())
        overlap += len(set(int(value) for value in train) & set(
            int(value) for value in response
        ))

    dataset_name = str(config["dataset"].get("name", "cifar10")).lower()
    model_name = str(train_cfg.get("model", "resnet8")).lower()
    template = _make_model(config)
    global_vector = flatten_parameters(template)
    initial_hash = _tensor_hash(global_vector)
    history = [global_vector.clone()]
    server_state: dict[str, Any] = {}
    previous_theta = 0.0
    trace: list[dict[str, Any]] = []
    validation_points: list[tuple[int, float, float]] = []
    selected_thetas: list[float] = []
    total_local_steps = 0
    total_local_examples = 0
    total_response_examples = 0
    total_response_upload_bits = 0
    total_candidate_operator_calls = 0
    theta_switches = 0
    max_step_replay_error = 0.0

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
        active_thetas, samples, shuffle = arm_design(params.arm, config)
        candidates: dict[
            float, tuple[torch.Tensor, dict[str, Any], torch.Tensor]
        ] = {}
        for theta in active_thetas:
            weights = staleness_adjusted_weights(
                messages["weights"], messages["delays"], theta, eps=eps
            )
            candidates[theta] = _apply_stack(
                global_vector=global_vector,
                stack=messages["received_stack"],
                weights=weights,
                operator=operator,
                pre_state=server_state,
                server_cfg=config.get("server_optimizer", {}),
                eps=eps,
            )
        total_candidate_operator_calls += len(active_thetas)
        response_means = [float("nan")] * len(active_thetas)
        response_ses = [float("nan")] * len(active_thetas)
        response_sources = list(range(len(active_thetas)))
        scores = [float("nan")] * len(active_thetas)
        response_full_block_sha256 = ""
        response_used_block_sha256 = ""

        if samples == 0:
            selected_theta = active_thetas[0]
            source_theta = active_thetas[0]
        else:
            full_round_indices = [
                rotating_response_indices(
                    values,
                    samples=int(cfg["full_samples_per_client"]),
                    round_index=round_index,
                    seed=response_seed + params.seed * 101 + client_id * 10_007,
                )
                for client_id, values in enumerate(local_response_indices)
            ]
            round_indices = [
                np.asarray(values[:samples], dtype=np.int64)
                for values in full_round_indices
            ]
            response_full_block_sha256 = response_indices_hash(full_round_indices)
            response_used_block_sha256 = response_indices_hash(round_indices)
            losses = {
                theta: _client_candidate_losses(
                    template=template,
                    vector=candidates[theta][0],
                    data=data,
                    client_indices=round_indices,
                    device=device,
                )
                for theta in active_thetas
            }
            natural_losses = losses[0.0]
            for index, theta in enumerate(active_thetas):
                gains = natural_losses - losses[theta]
                client_means = gains.mean(axis=1)
                client_ses = gains.std(axis=1, ddof=1) / math.sqrt(samples)
                aggregate = aggregate_sufficient_margin(
                    client_means,
                    client_ses,
                    population_sizes,
                    samples_per_client=samples,
                    confidence=confidence,
                )
                response_means[index] = float(aggregate["mean"])
                response_ses[index] = float(aggregate["se"])
            decision_means = list(response_means)
            if shuffle:
                permutation = shuffled_response_mapping(
                    len(active_thetas), seed=params.seed, round_index=round_index
                )
                decision_means = [
                    response_means[int(index)] for index in permutation
                ]
                response_sources = [int(index) for index in permutation]
            selected_index, scores = select_response_theta(
                active_thetas,
                decision_means,
                previous_theta=previous_theta,
                switch_penalty=switch_penalty,
            )
            selected_theta = active_thetas[selected_index]
            source_theta = active_thetas[response_sources[selected_index]]
            total_response_examples += clients * samples * len(active_thetas)
            total_response_upload_bits += (
                clients * len(active_thetas) * 2 * scalar_bits
            )

        chosen_vector, chosen_state, chosen_step = candidates[selected_theta]
        replay_error = float(torch.linalg.norm(
            chosen_vector - (global_vector + chosen_step)
        ).item())
        max_step_replay_error = max(max_step_replay_error, replay_error)
        switched = bool(round_index > 0 and selected_theta != previous_theta)
        theta_switches += int(switched)
        previous_theta = float(selected_theta)
        selected_thetas.append(float(selected_theta))
        global_vector = chosen_vector
        server_state = chosen_state
        history.append(global_vector.clone())

        validation_loss = float("nan")
        validation_accuracy = float("nan")
        if (
            round_index % max(1, int(eval_cfg.get("interval", 5))) == 0
            or round_index == params.rounds - 1
        ):
            validation_loss, validation_accuracy = evaluate(
                template,
                global_vector,
                data.validation,
                batch_size=int(eval_cfg.get("batch_size", 256)),
                max_batches=(
                    None if eval_cfg.get("max_validation_batches") is None
                    else int(eval_cfg["max_validation_batches"])
                ),
                device=device,
            )
            validation_points.append((
                round_index, float(validation_loss), float(validation_accuracy)
            ))
        trace.append({
            "dataset": dataset_name,
            "model": model_name,
            "seed": int(params.seed),
            "operator": operator,
            "scenario": params.scenario,
            "arm": params.arm,
            "round": round_index,
            "communication_round": round_index + 1,
            "schedule_hash": messages["schedule_hash"],
            "selected_theta": float(selected_theta),
            "response_source_theta": float(source_theta),
            "theta_switched": int(switched),
            "active_thetas_json": json.dumps(active_thetas),
            "response_source_indices_json": json.dumps(response_sources),
            "response_means_json": json.dumps(response_means),
            "response_ses_json": json.dumps(response_ses),
            "decision_scores_json": json.dumps(scores),
            "response_samples_per_client": int(samples),
            "response_full_block_sha256": response_full_block_sha256,
            "response_used_block_sha256": response_used_block_sha256,
            "candidate_count": len(active_thetas),
            "validation_loss": validation_loss,
            "validation_accuracy": validation_accuracy,
        })

    final_validation_loss, final_validation_accuracy = evaluate(
        template,
        global_vector,
        data.validation,
        batch_size=int(eval_cfg.get("batch_size", 256)),
        max_batches=(
            None if eval_cfg.get("max_validation_batches") is None
            else int(eval_cfg["max_validation_batches"])
        ),
        device=device,
    )
    if endpoint_outcomes_recorded(config):
        final_test_loss, final_test_accuracy = evaluate(
            template,
            global_vector,
            data.test,
            batch_size=int(eval_cfg.get("batch_size", 256)),
            max_batches=(
                None if eval_cfg.get("max_test_batches") is None
                else int(eval_cfg["max_test_batches"])
            ),
            device=device,
        )
    else:
        final_test_loss = float("nan")
        final_test_accuracy = float("nan")
    rounds_eval = np.asarray([value[0] for value in validation_points], dtype=float)
    losses = np.asarray([value[1] for value in validation_points], dtype=float)
    accuracies = np.asarray([value[2] for value in validation_points], dtype=float)
    span = float(rounds_eval[-1] - rounds_eval[0])
    summary = {
        "dataset": dataset_name,
        "model": model_name,
        "seed": int(params.seed),
        "operator": operator,
        "scenario": params.scenario,
        "arm": params.arm,
        "rounds": int(params.rounds),
        "initial_model_sha256": initial_hash,
        "final_model_sha256": _tensor_hash(global_vector),
        "response_partition_sha256": response_hash.hexdigest(),
        "response_overlap": overlap,
        "total_local_steps": total_local_steps,
        "total_local_examples": total_local_examples,
        "total_response_examples": total_response_examples,
        "total_response_upload_bits": total_response_upload_bits,
        "total_candidate_operator_calls": total_candidate_operator_calls,
        "mean_selected_theta": float(np.mean(selected_thetas)),
        "nonzero_theta_rounds": int(sum(
            value != 0.0 for value in selected_thetas
        )),
        "theta_switches": theta_switches,
        "final_validation_loss": float(final_validation_loss),
        "final_validation_accuracy": float(final_validation_accuracy),
        "validation_loss_auc": float(np.trapezoid(losses, rounds_eval) / span),
        "validation_accuracy_auc": float(
            np.trapezoid(accuracies, rounds_eval) / span
        ),
        "final_test_loss": float(final_test_loss),
        "final_test_accuracy": float(final_test_accuracy),
        "test_outcomes_recorded": int(endpoint_outcomes_recorded(config)),
        "max_step_replay_error": max_step_replay_error,
    }
    return summary, trace
