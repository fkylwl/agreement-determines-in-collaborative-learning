from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import math
import time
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
)
from .staleness_weight_headroom import staleness_adjusted_weights


DEVELOPMENT_ARMS = {"natural", "task_response"}
FORMAL_ARMS = {
    "natural",
    "static_dose_matched",
    "task_blind_schedule",
    "task_response",
}
RESPONSE_ARMS = {"task_blind_schedule", "task_response"}


@dataclass(frozen=True)
class FedProxTaskInformationEndpointParams:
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


def _sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def markov_task_blind_theta(
    previous_theta: float,
    *,
    p01: float,
    p10: float,
    seed: int,
    round_index: int,
) -> float:
    if previous_theta not in {0.0, 0.5}:
        raise ValueError("Task-blind Markov state must be 0 or 0.5")
    if not (0.0 <= float(p01) <= 1.0 and 0.0 <= float(p10) <= 1.0):
        raise ValueError("Task-blind transition probabilities must lie in [0, 1]")
    rng = np.random.default_rng(
        int(seed) * 1_000_003 + int(round_index) * 9_176 + 20260825
    )
    draw = float(rng.random())
    if previous_theta == 0.0:
        return 0.5 if draw < float(p01) else 0.0
    return 0.0 if draw < float(p10) else 0.5


def transition_counts(values: list[float]) -> dict[str, int]:
    counts = {"n00": 0, "n01": 0, "n10": 0, "n11": 0}
    for left, right in zip(values[:-1], values[1:], strict=True):
        if left not in {0.0, 0.5} or right not in {0.0, 0.5}:
            raise ValueError("Transition counts require binary theta values")
        key = f"n{int(left > 0)}{int(right > 0)}"
        counts[key] += 1
    return counts


def endpoint_outcomes_recorded(config: dict[str, Any]) -> bool:
    stage = str(config.get("protocol", {}).get("stage", "")).lower()
    if stage in {"smoke", "formal_holdout"}:
        return True
    if stage == "development":
        return False
    raise ValueError(f"Unsupported task-information stage: {stage!r}")


def response_indices_hash(indices: list[np.ndarray]) -> str:
    digest = hashlib.sha256()
    for client_id, values in enumerate(indices):
        digest.update(f"{client_id}:".encode("ascii"))
        digest.update(np.asarray(values, dtype=np.int64).tobytes())
    return digest.hexdigest()


def fedprox_proximal_mu(config: dict[str, Any]) -> float:
    proximal_mu = float(config.get("federated", {}).get("fedprox_mu", 0.01))
    if proximal_mu <= 0.0:
        raise ValueError("FedProx confirmation requires a positive fedprox_mu")
    return proximal_mu


def run_fedprox_task_information_endpoint_cifar(
    *,
    data: CifarData,
    partitions: list[np.ndarray],
    local_response_indices: list[np.ndarray],
    params: FedProxTaskInformationEndpointParams,
    config: dict[str, Any],
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    total_start = time.perf_counter()
    seed_everything(params.seed)
    stage = str(config["protocol"]["stage"]).lower()
    allowed = DEVELOPMENT_ARMS if stage == "development" else FORMAL_ARMS
    if stage == "smoke":
        allowed = FORMAL_ARMS
    if params.arm not in allowed:
        raise ValueError(f"Arm {params.arm!r} is not valid for stage {stage!r}")
    if len(partitions) != len(local_response_indices):
        raise ValueError("Training and response partition counts differ")

    train_cfg = config["training"]
    eval_cfg = config["evaluation"]
    cfg = config["task_information_endpoint"]
    eps = float(config.get("eps", 1e-12))
    device = torch.device(str(train_cfg["device"]))
    configure_determinism(bool(train_cfg.get("deterministic", True)))
    operator = str(params.operator).lower()
    if operator != "fedprox":
        raise ValueError("This task-information endpoint confirmation is FedProx-only")
    proximal_mu = fedprox_proximal_mu(config)

    candidate_thetas = [float(value) for value in cfg["candidate_thetas"]]
    if candidate_thetas != [0.0, 0.5]:
        raise ValueError("The confirmatory candidate grid must be [0, 0.5]")
    samples = int(cfg["samples_per_client"])
    if samples != 4:
        raise ValueError("The confirmatory response budget is four examples")
    switch_penalty = float(cfg.get("switch_penalty", 0.001))
    confidence = float(cfg.get("response_confidence", 0.95))
    scalar_bits = int(cfg.get("scalar_bits", 32))
    response_seed = int(cfg.get("response_seed", 2026082511))
    static_theta = cfg.get("static_theta")
    blind_p01 = cfg.get("blind_p01")
    blind_p10 = cfg.get("blind_p10")
    if params.arm == "static_dose_matched" and static_theta is None:
        raise ValueError("static_theta must be frozen before the static arm runs")
    if params.arm == "task_blind_schedule" and (
        blind_p01 is None or blind_p10 is None
    ):
        raise ValueError("Task-blind transition probabilities are not frozen")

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
    model_name = str(train_cfg.get("model", "tinyvgg_bn")).lower()
    template = _make_model(config)
    parameter_count = int(sum(value.numel() for value in template.parameters()))
    global_vector = flatten_parameters(template)
    initial_hash = _tensor_hash(global_vector)
    history = [global_vector.clone()]
    server_state: dict[str, Any] = {}
    previous_theta = 0.0
    selected_thetas: list[float] = []
    trace: list[dict[str, Any]] = []
    validation_points: list[tuple[int, float, float]] = []

    total_local_steps = 0
    total_local_examples = 0
    total_response_examples = 0
    total_response_upload_bits = 0
    total_candidate_operator_calls = 0
    total_candidate_payload_bits = 0
    incremental_candidate_payload_bits = 0
    theta_switches = 0
    max_step_replay_error = 0.0
    local_training_seconds = 0.0
    candidate_seconds = 0.0
    response_seconds = 0.0
    evaluation_seconds = 0.0

    for round_index in range(params.rounds):
        _sync(device)
        start = time.perf_counter()
        messages = _local_messages(
            template=template,
            data=data,
            partitions=partitions,
            global_vector=global_vector,
            history=history,
            params=params,
            config=config,
            round_index=round_index,
            proximal_mu=proximal_mu,
            device=device,
        )
        _sync(device)
        local_training_seconds += time.perf_counter() - start
        total_local_steps += int(messages["local_steps"])
        total_local_examples += int(messages["local_examples"])

        if params.arm == "natural":
            active_thetas = [0.0]
        elif params.arm == "static_dose_matched":
            active_thetas = [float(static_theta)]
        else:
            active_thetas = candidate_thetas

        _sync(device)
        start = time.perf_counter()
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
        _sync(device)
        candidate_seconds += time.perf_counter() - start
        total_candidate_operator_calls += len(active_thetas)

        response_means = [float("nan")] * len(active_thetas)
        response_ses = [float("nan")] * len(active_thetas)
        decision_scores = [float("nan")] * len(active_thetas)
        response_block_sha256 = ""
        selection_used_response = 0

        if params.arm in RESPONSE_ARMS:
            _sync(device)
            start = time.perf_counter()
            round_indices = [
                rotating_response_indices(
                    values,
                    samples=samples,
                    round_index=round_index,
                    seed=response_seed + params.seed * 101 + client_id * 10_007,
                )
                for client_id, values in enumerate(local_response_indices)
            ]
            response_block_sha256 = response_indices_hash(round_indices)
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
                loss_reductions = natural_losses - losses[theta]
                client_means = loss_reductions.mean(axis=1)
                client_ses = loss_reductions.std(axis=1, ddof=1) / math.sqrt(samples)
                aggregate = aggregate_sufficient_margin(
                    client_means,
                    client_ses,
                    population_sizes,
                    samples_per_client=samples,
                    confidence=confidence,
                )
                response_means[index] = float(aggregate["mean"])
                response_ses[index] = float(aggregate["se"])
            if params.arm == "task_response":
                selected_index, decision_scores = select_response_theta(
                    active_thetas,
                    response_means,
                    previous_theta=previous_theta,
                    switch_penalty=switch_penalty,
                )
                selected_theta = float(active_thetas[selected_index])
                selection_used_response = 1
            else:
                selected_theta = markov_task_blind_theta(
                    previous_theta,
                    p01=float(blind_p01),
                    p10=float(blind_p10),
                    seed=params.seed,
                    round_index=round_index,
                )
            _sync(device)
            response_seconds += time.perf_counter() - start
            total_response_examples += clients * samples * len(active_thetas)
            total_response_upload_bits += clients * len(active_thetas) * 2 * scalar_bits
            total_candidate_payload_bits += (
                clients * len(active_thetas) * parameter_count * scalar_bits
            )
            incremental_candidate_payload_bits += (
                clients * max(0, len(active_thetas) - 1)
                * parameter_count * scalar_bits
            )
        else:
            selected_theta = float(active_thetas[0])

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
            _sync(device)
            start = time.perf_counter()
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
            _sync(device)
            evaluation_seconds += time.perf_counter() - start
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
            "theta_switched": int(switched),
            "selection_used_response": int(selection_used_response),
            "active_thetas_json": json.dumps(active_thetas),
            "loss_reduction_means_json": json.dumps(response_means),
            "loss_reduction_ses_json": json.dumps(response_ses),
            "decision_scores_json": json.dumps(decision_scores),
            "response_samples_per_client": samples if params.arm in RESPONSE_ARMS else 0,
            "response_block_sha256": response_block_sha256,
            "validation_loss": validation_loss,
            "validation_accuracy": validation_accuracy,
        })

    _sync(device)
    start = time.perf_counter()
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
    _sync(device)
    evaluation_seconds += time.perf_counter() - start

    rounds_eval = np.asarray([item[0] for item in validation_points], dtype=float)
    losses = np.asarray([item[1] for item in validation_points], dtype=float)
    accuracies = np.asarray([item[2] for item in validation_points], dtype=float)
    span = float(rounds_eval[-1] - rounds_eval[0])
    counts = (
        transition_counts(selected_thetas)
        if all(value in {0.0, 0.5} for value in selected_thetas)
        else {"n00": 0, "n01": 0, "n10": 0, "n11": 0}
    )
    total_seconds = time.perf_counter() - total_start
    response_pool_size = min(len(value) for value in local_response_indices)
    return {
        "dataset": dataset_name,
        "model": model_name,
        "seed": int(params.seed),
        "operator": operator,
        "fedprox_mu": proximal_mu,
        "scenario": params.scenario,
        "arm": params.arm,
        "rounds": int(params.rounds),
        "initial_model_sha256": initial_hash,
        "final_model_sha256": _tensor_hash(global_vector),
        "response_partition_sha256": response_hash.hexdigest(),
        "response_overlap": overlap,
        "response_pool_size_per_client": int(response_pool_size),
        "response_reuse_cycles": float(params.rounds * samples / response_pool_size),
        "response_clients_per_round": clients if params.arm in RESPONSE_ARMS else 0,
        "parameter_count": parameter_count,
        "total_local_steps": total_local_steps,
        "total_local_examples": total_local_examples,
        "total_response_examples": total_response_examples,
        "total_response_upload_bits": total_response_upload_bits,
        "total_response_upload_bytes": total_response_upload_bits // 8,
        "total_candidate_operator_calls": total_candidate_operator_calls,
        "total_candidate_payload_bits": total_candidate_payload_bits,
        "total_candidate_payload_bytes": total_candidate_payload_bits // 8,
        "incremental_candidate_payload_bits": incremental_candidate_payload_bits,
        "incremental_candidate_payload_bytes": incremental_candidate_payload_bits // 8,
        "candidate_payload_model": "dense_fp32_parameter_vector_per_client_candidate",
        "mean_selected_theta": float(np.mean(selected_thetas)),
        "nonzero_theta_rounds": int(sum(value != 0.0 for value in selected_thetas)),
        "theta_switches": theta_switches,
        **counts,
        "final_validation_loss": float(final_validation_loss),
        "final_validation_accuracy": float(final_validation_accuracy),
        "validation_loss_auc": float(np.trapezoid(losses, rounds_eval) / span),
        "validation_accuracy_auc": float(np.trapezoid(accuracies, rounds_eval) / span),
        "final_test_loss": float(final_test_loss),
        "final_test_accuracy": float(final_test_accuracy),
        "test_outcomes_recorded": int(endpoint_outcomes_recorded(config)),
        "local_training_seconds": float(local_training_seconds),
        "candidate_seconds": float(candidate_seconds),
        "response_seconds": float(response_seconds),
        "evaluation_seconds": float(evaluation_seconds),
        "total_wall_seconds": float(total_seconds),
        "max_step_replay_error": max_step_replay_error,
    }, trace
