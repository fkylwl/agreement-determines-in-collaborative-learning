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
from .minimal_task_response import response_indices_hash
from .phase_performance import _tensor_hash
from .response_state_aggregation import (
    _client_candidate_losses,
    rotating_response_indices,
    select_response_theta,
    shuffled_response_mapping,
)
from .staleness_weight_headroom import staleness_adjusted_weights


SEQUENTIAL_TASK_RESPONSE_ARMS = {
    "natural",
    "full_ce_response",
    "minimal_binary_response",
    "sequential_response",
    "shuffled_sequential_response",
}


@dataclass(frozen=True)
class SequentialTaskResponseParams:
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


def should_escalate(
    *,
    previous_theta: float,
    proposed_theta: float,
    candidate_thetas: list[float],
    decision_scores: list[float],
    response_ses: list[float],
    z_value: float,
) -> tuple[bool, float, float]:
    if float(z_value) < 0.0:
        raise ValueError("switch_z_value must be nonnegative")
    if float(previous_theta) not in candidate_thetas:
        return True, float("nan"), float("nan")
    if float(proposed_theta) == float(previous_theta):
        return False, 0.0, 0.0
    proposed = candidate_thetas.index(float(proposed_theta))
    previous = candidate_thetas.index(float(previous_theta))
    advantage = float(decision_scores[proposed]) - float(decision_scores[previous])
    se = math.sqrt(
        float(response_ses[proposed]) ** 2 + float(response_ses[previous]) ** 2
    )
    return bool(advantage <= float(z_value) * se), advantage, se


def _aggregate_responses(
    losses: dict[float, np.ndarray],
    candidate_thetas: list[float],
    population_sizes: np.ndarray,
    *,
    samples: int,
    confidence: float,
) -> tuple[list[float], list[float]]:
    natural = losses[0.0]
    means: list[float] = []
    ses: list[float] = []
    for theta in candidate_thetas:
        gains = natural - losses[theta]
        client_means = gains.mean(axis=1)
        client_ses = gains.std(axis=1, ddof=1) / math.sqrt(int(samples))
        aggregate = aggregate_sufficient_margin(
            client_means,
            client_ses,
            population_sizes,
            samples_per_client=int(samples),
            confidence=float(confidence),
        )
        means.append(float(aggregate["mean"]))
        ses.append(float(aggregate["se"]))
    return means, ses


def endpoint_outcomes_recorded(config: dict[str, Any]) -> bool:
    stage = str(config.get("protocol", {}).get("stage", "")).lower()
    if stage == "smoke":
        return True
    if stage == "development":
        return False
    raise ValueError(f"Unsupported sequential task-response stage: {stage!r}")


def run_sequential_task_response_cifar(
    *,
    data: CifarData,
    partitions: list[np.ndarray],
    local_response_indices: list[np.ndarray],
    params: SequentialTaskResponseParams,
    config: dict[str, Any],
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    seed_everything(params.seed)
    if params.arm not in SEQUENTIAL_TASK_RESPONSE_ARMS:
        raise ValueError(f"Unsupported sequential task-response arm: {params.arm}")
    train_cfg = config["training"]
    eval_cfg = config["evaluation"]
    cfg = config["sequential_task_response"]
    eps = float(config.get("eps", 1e-12))
    device = torch.device(str(train_cfg["device"]))
    configure_determinism(bool(train_cfg.get("deterministic", True)))
    operator = str(params.operator).lower()
    if operator != "fedadam":
        raise ValueError("Sequential task response is initially FedAdam-only")
    if len(partitions) != len(local_response_indices):
        raise ValueError("Training and response partition counts differ")
    full_thetas = [float(value) for value in cfg["full_candidate_thetas"]]
    binary_thetas = [float(value) for value in cfg["binary_candidate_thetas"]]
    if full_thetas != [0.0, 0.25, 0.5] or binary_thetas != [0.0, 0.5]:
        raise ValueError("Sequential response requires the frozen candidate grids")
    first_samples = int(cfg["first_stage_samples_per_client"])
    full_samples = int(cfg["full_samples_per_client"])
    if first_samples != 4 or full_samples != 8:
        raise ValueError("Sequential response requires the frozen 4-to-8 sample rule")
    z_value = float(cfg.get("switch_z_value", 1.0))
    if z_value != 1.0:
        raise ValueError("Sequential response requires the frozen one-SE rule")
    switch_penalty = float(cfg.get("switch_penalty", 0.001))
    confidence = float(cfg.get("response_confidence", 0.95))
    scalar_bits = int(cfg.get("scalar_bits", 32))
    response_seed = int(cfg.get("response_seed", 2026082611))
    clients = len(partitions)
    population_sizes = np.asarray([
        len(train) + len(response)
        for train, response in zip(partitions, local_response_indices, strict=True)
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
    escalation_rounds = 0
    confident_switches = 0
    hold_rounds = 0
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
        full_blocks = [
            rotating_response_indices(
                values,
                samples=full_samples,
                round_index=round_index,
                seed=response_seed + params.seed * 101 + client_id * 10_007,
            )
            for client_id, values in enumerate(local_response_indices)
        ]
        first_blocks = [
            np.asarray(values[:first_samples], dtype=np.int64)
            for values in full_blocks
        ]
        remaining_blocks = [
            np.asarray(values[first_samples:], dtype=np.int64)
            for values in full_blocks
        ]
        full_block_hash = response_indices_hash(full_blocks)
        first_block_hash = response_indices_hash(first_blocks)

        if params.arm == "natural":
            active_thetas = [0.0]
        elif params.arm == "full_ce_response":
            active_thetas = full_thetas
        else:
            active_thetas = binary_thetas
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
        escalated = False
        stage1_proposed_theta = active_thetas[0]
        stage1_advantage = 0.0
        stage1_advantage_se = 0.0
        stage1_sources = list(range(len(active_thetas)))
        final_sources = list(range(len(active_thetas)))
        response_means = [float("nan")] * len(active_thetas)
        response_ses = [float("nan")] * len(active_thetas)
        scores = [float("nan")] * len(active_thetas)

        if params.arm == "natural":
            selected_theta = 0.0
            source_theta = 0.0
        elif params.arm == "full_ce_response":
            losses = {
                theta: _client_candidate_losses(
                    template=template, vector=candidates[theta][0], data=data,
                    client_indices=full_blocks, device=device,
                )
                for theta in full_thetas
            }
            response_means, response_ses = _aggregate_responses(
                losses, full_thetas, population_sizes,
                samples=full_samples, confidence=confidence,
            )
            selected_index, scores = select_response_theta(
                full_thetas, response_means,
                previous_theta=previous_theta, switch_penalty=switch_penalty,
            )
            selected_theta = full_thetas[selected_index]
            source_theta = selected_theta
            total_response_examples += clients * full_samples * len(full_thetas)
            total_response_upload_bits += clients * len(full_thetas) * 2 * scalar_bits
        else:
            first_losses = {
                theta: _client_candidate_losses(
                    template=template, vector=candidates[theta][0], data=data,
                    client_indices=first_blocks, device=device,
                )
                for theta in binary_thetas
            }
            response_means, response_ses = _aggregate_responses(
                first_losses, binary_thetas, population_sizes,
                samples=first_samples, confidence=confidence,
            )
            decision_means = list(response_means)
            decision_ses = list(response_ses)
            shuffled = params.arm == "shuffled_sequential_response"
            if shuffled:
                permutation = shuffled_response_mapping(
                    len(binary_thetas), seed=params.seed, round_index=round_index
                )
                decision_means = [response_means[int(index)] for index in permutation]
                decision_ses = [response_ses[int(index)] for index in permutation]
                stage1_sources = [int(index) for index in permutation]
            proposed_index, scores = select_response_theta(
                binary_thetas, decision_means,
                previous_theta=previous_theta, switch_penalty=switch_penalty,
            )
            stage1_proposed_theta = binary_thetas[proposed_index]
            if params.arm in {"sequential_response", "shuffled_sequential_response"}:
                escalated, stage1_advantage, stage1_advantage_se = should_escalate(
                    previous_theta=previous_theta,
                    proposed_theta=stage1_proposed_theta,
                    candidate_thetas=binary_thetas,
                    decision_scores=scores,
                    response_ses=decision_ses,
                    z_value=z_value,
                )
            total_response_examples += clients * first_samples * len(binary_thetas)
            total_response_upload_bits += clients * len(binary_thetas) * 2 * scalar_bits
            if escalated:
                escalation_rounds += 1
                theta = 0.25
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
                total_candidate_operator_calls += 1
                full_losses: dict[float, np.ndarray] = {}
                for theta in binary_thetas:
                    remaining = _client_candidate_losses(
                        template=template, vector=candidates[theta][0], data=data,
                        client_indices=remaining_blocks, device=device,
                    )
                    full_losses[theta] = np.concatenate(
                        [first_losses[theta], remaining], axis=1
                    )
                full_losses[0.25] = _client_candidate_losses(
                    template=template, vector=candidates[0.25][0], data=data,
                    client_indices=full_blocks, device=device,
                )
                response_means, response_ses = _aggregate_responses(
                    full_losses, full_thetas, population_sizes,
                    samples=full_samples, confidence=confidence,
                )
                decision_means = list(response_means)
                if shuffled:
                    permutation = shuffled_response_mapping(
                        len(full_thetas), seed=params.seed + 1_000_003,
                        round_index=round_index,
                    )
                    decision_means = [
                        response_means[int(index)] for index in permutation
                    ]
                    final_sources = [int(index) for index in permutation]
                else:
                    final_sources = list(range(len(full_thetas)))
                selected_index, scores = select_response_theta(
                    full_thetas, decision_means,
                    previous_theta=previous_theta, switch_penalty=switch_penalty,
                )
                selected_theta = full_thetas[selected_index]
                source_theta = full_thetas[final_sources[selected_index]]
                total_response_examples += clients * (
                    2 * (full_samples - first_samples) + full_samples
                )
                total_response_upload_bits += (
                    clients * len(full_thetas) * 2 * scalar_bits
                )
            else:
                selected_theta = stage1_proposed_theta
                source_theta = binary_thetas[stage1_sources[proposed_index]]
                confident_switches += int(selected_theta != previous_theta)
                hold_rounds += int(selected_theta == previous_theta)

        chosen_vector, chosen_state, chosen_step = candidates[selected_theta]
        replay_error = float(torch.linalg.norm(
            chosen_vector - (global_vector + chosen_step)
        ).item())
        max_step_replay_error = max(max_step_replay_error, replay_error)
        switched = bool(round_index > 0 and selected_theta != previous_theta)
        theta_switches += int(switched)
        previous_before = float(previous_theta)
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
                template, global_vector, data.validation,
                batch_size=int(eval_cfg.get("batch_size", 256)),
                max_batches=(
                    None if eval_cfg.get("max_validation_batches") is None
                    else int(eval_cfg["max_validation_batches"])
                ), device=device,
            )
            validation_points.append((
                round_index, float(validation_loss), float(validation_accuracy)
            ))
        trace.append({
            "dataset": dataset_name, "model": model_name,
            "seed": int(params.seed), "operator": operator,
            "scenario": params.scenario, "arm": params.arm,
            "round": round_index, "communication_round": round_index + 1,
            "schedule_hash": messages["schedule_hash"],
            "previous_theta": previous_before,
            "stage1_proposed_theta": float(stage1_proposed_theta),
            "stage1_advantage": stage1_advantage,
            "stage1_advantage_se": stage1_advantage_se,
            "escalated": int(escalated),
            "selected_theta": float(selected_theta),
            "response_source_theta": float(source_theta),
            "theta_switched": int(switched),
            "stage1_response_source_indices_json": json.dumps(stage1_sources),
            "final_response_source_indices_json": json.dumps(final_sources),
            "response_means_json": json.dumps(response_means),
            "response_ses_json": json.dumps(response_ses),
            "decision_scores_json": json.dumps(scores),
            "response_full_block_sha256": full_block_hash,
            "response_first_block_sha256": first_block_hash,
            "candidate_count": len(candidates),
            "validation_loss": validation_loss,
            "validation_accuracy": validation_accuracy,
        })

    final_validation_loss, final_validation_accuracy = evaluate(
        template, global_vector, data.validation,
        batch_size=int(eval_cfg.get("batch_size", 256)),
        max_batches=(
            None if eval_cfg.get("max_validation_batches") is None
            else int(eval_cfg["max_validation_batches"])
        ), device=device,
    )
    if endpoint_outcomes_recorded(config):
        final_test_loss, final_test_accuracy = evaluate(
            template, global_vector, data.test,
            batch_size=int(eval_cfg.get("batch_size", 256)),
            max_batches=(
                None if eval_cfg.get("max_test_batches") is None
                else int(eval_cfg["max_test_batches"])
            ), device=device,
        )
    else:
        final_test_loss = float("nan")
        final_test_accuracy = float("nan")
    rounds_eval = np.asarray([value[0] for value in validation_points], dtype=float)
    losses = np.asarray([value[1] for value in validation_points], dtype=float)
    accuracies = np.asarray([value[2] for value in validation_points], dtype=float)
    span = float(rounds_eval[-1] - rounds_eval[0])
    summary = {
        "dataset": dataset_name, "model": model_name,
        "seed": int(params.seed), "operator": operator,
        "scenario": params.scenario, "arm": params.arm,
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
        "nonzero_theta_rounds": int(sum(value != 0.0 for value in selected_thetas)),
        "theta_switches": theta_switches,
        "escalation_rounds": escalation_rounds,
        "escalation_fraction": escalation_rounds / int(params.rounds),
        "confident_switches": confident_switches,
        "hold_rounds": hold_rounds,
        "final_validation_loss": float(final_validation_loss),
        "final_validation_accuracy": float(final_validation_accuracy),
        "validation_loss_auc": float(np.trapezoid(losses, rounds_eval) / span),
        "validation_accuracy_auc": float(np.trapezoid(accuracies, rounds_eval) / span),
        "final_test_loss": float(final_test_loss),
        "final_test_accuracy": float(final_test_accuracy),
        "test_outcomes_recorded": int(endpoint_outcomes_recorded(config)),
        "max_step_replay_error": max_step_replay_error,
    }
    return summary, trace
