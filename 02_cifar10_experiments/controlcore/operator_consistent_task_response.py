from __future__ import annotations

import copy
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
    load_vector,
    seed_everything,
)
from .horizon_branches import _apply_stack, _local_messages
from .longitudinal_rebased_aggregation import (
    longitudinal_rebased_stack,
)
from .phase_performance import _tensor_hash
from .response_state_aggregation import (
    _client_candidate_losses,
    rotating_response_indices,
)


ARMS = {
    "natural",
    "static_longitudinal",
    "task_blind_longitudinal",
    "task_response_longitudinal",
    "task_blind_safe_longitudinal",
    "task_response_safe_longitudinal",
}
RESPONSE_ARMS = {
    "task_blind_longitudinal", "task_response_longitudinal",
    "task_blind_safe_longitudinal", "task_response_safe_longitudinal",
}


@dataclass(frozen=True)
class OperatorConsistentResponseParams:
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


def response_indices_hash(indices: list[np.ndarray]) -> str:
    digest = hashlib.sha256()
    for client_id, values in enumerate(indices):
        digest.update(f"{client_id}:".encode("ascii"))
        digest.update(np.asarray(values, dtype=np.int64).tobytes())
    return digest.hexdigest()


def markov_blind_alpha(
    previous: float,
    *,
    alpha: float,
    p01: float,
    p10: float,
    seed: int,
    round_index: int,
) -> float:
    if previous not in {0.0, float(alpha)}:
        raise ValueError("Task-blind state is inconsistent with the frozen alpha")
    if not 0.0 <= float(p01) <= 1.0 or not 0.0 <= float(p10) <= 1.0:
        raise ValueError("Task-blind transition probabilities must lie in [0, 1]")
    rng = np.random.default_rng(
        int(seed) * 1_000_003 + int(round_index) * 9_176 + 20260826
    )
    draw = float(rng.random())
    if previous == 0.0:
        return float(alpha) if draw < float(p01) else 0.0
    return 0.0 if draw < float(p10) else float(alpha)


def select_response_alpha(
    alpha: float,
    response_means: list[float],
    *,
    previous: float,
    switch_penalty: float,
) -> tuple[float, list[float]]:
    candidates = [0.0, float(alpha)]
    scores = [
        float(gain) - float(switch_penalty) * (theta - float(previous)) ** 2
        for theta, gain in zip(candidates, response_means, strict=True)
    ]
    best = max(scores)
    eligible = [index for index, score in enumerate(scores) if score == best]
    index = min(
        eligible,
        key=lambda item: (
            abs(candidates[item] - float(previous)),
            candidates[item],
        ),
    )
    return candidates[index], scores


def _partition_hash(partitions: list[np.ndarray]) -> str:
    digest = hashlib.sha256()
    for client_id, indices in enumerate(partitions):
        digest.update(f"{client_id}:".encode("ascii"))
        digest.update(np.asarray(indices, dtype=np.int64).tobytes())
    return digest.hexdigest()


def endpoint_outcomes_recorded(config: dict[str, Any]) -> bool:
    stage = str(config.get("protocol", {}).get("stage", "")).lower()
    if stage in {"smoke", "formal_holdout"}:
        return True
    if stage == "development":
        return False
    raise ValueError(f"Unsupported operator-consistent response stage: {stage!r}")


def _cosine(left: torch.Tensor, right: torch.Tensor, eps: float) -> float:
    denominator = float(torch.linalg.norm(left) * torch.linalg.norm(right))
    if denominator <= eps:
        return 0.0
    return float(np.clip(torch.dot(left, right).item() / denominator, -1.0, 1.0))


def run_operator_consistent_task_response_cifar(
    *,
    data: CifarData,
    partitions: list[np.ndarray],
    local_response_indices: list[np.ndarray],
    params: OperatorConsistentResponseParams,
    config: dict[str, Any],
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    seed_everything(params.seed)
    if params.arm not in ARMS:
        raise ValueError(f"Unsupported operator-consistent response arm: {params.arm}")
    train_cfg = config["training"]
    eval_cfg = config["evaluation"]
    response_cfg = config["operator_consistent_task_response"]
    eps = float(config.get("eps", 1e-12))
    device = torch.device(str(train_cfg["device"]))
    configure_determinism(bool(train_cfg.get("deterministic", True)))
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(f"CUDA requested but unavailable: {device}")
    operator = str(params.operator).lower()
    if operator not in {"fedavg", "fedprox", "fedadam"}:
        raise ValueError(f"Unsupported operator: {operator}")
    if len(partitions) != len(local_response_indices):
        raise ValueError("Training and response partitions differ")
    alpha = float(response_cfg["fixed_alpha"])
    samples = int(response_cfg["samples_per_client"])
    confidence = float(response_cfg.get("response_confidence", 0.95))
    switch_penalty = float(response_cfg.get("switch_penalty", 0.001))
    response_seed = int(response_cfg.get("response_seed", 2026082611))
    scalar_bits = int(response_cfg.get("scalar_bits", 32))
    p01 = float(response_cfg.get("blind_p01", 0.5))
    p10 = float(response_cfg.get("blind_p10", 0.5))
    if not 0.0 < alpha < 1.0:
        raise ValueError("fixed_alpha must lie strictly between zero and one")
    if samples < 2:
        raise ValueError("samples_per_client must be at least two")
    proximal_mu = (
        float(config.get("federated", {}).get("fedprox_mu", 0.01))
        if operator == "fedprox" else 0.0
    )
    dataset_name = str(config["dataset"].get("name", "cifar10")).lower()
    model_name = str(train_cfg.get("model", "tinyvgg_bn")).lower()
    template = _make_model(config)
    parameter_count = int(sum(value.numel() for value in template.parameters()))
    global_vector = flatten_parameters(template)
    initial_hash = _tensor_hash(global_vector)
    partition_hash = _partition_hash(partitions)
    response_hash = response_indices_hash(local_response_indices)
    population_sizes = np.asarray([
        len(train) + len(response)
        for train, response in zip(partitions, local_response_indices, strict=True)
    ], dtype=float)
    overlap = sum(
        len(set(map(int, train)) & set(map(int, response)))
        for train, response in zip(partitions, local_response_indices, strict=True)
    )
    history = [global_vector.clone()]
    server_state: dict[str, Any] = {}
    previous_alpha = 0.0
    trace: list[dict[str, Any]] = []
    validation_points: list[tuple[int, float, float]] = []
    selected_alphas: list[float] = []
    total_local_steps = 0
    total_local_examples = 0
    total_response_examples = 0
    total_response_upload_bits = 0
    total_candidate_operator_calls = 0
    total_candidate_payload_bits = 0
    max_step_replay_error = 0.0
    max_centered_geometry_error = 0.0
    max_common_shift_spread = 0.0
    max_target_mean_error = 0.0
    response_seconds = 0.0
    candidate_seconds = 0.0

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
            proximal_mu=proximal_mu,
            device=device,
        )
        total_local_steps += int(messages["local_steps"])
        total_local_examples += int(messages["local_examples"])
        candidates: dict[float, tuple[torch.Tensor, dict[str, Any], torch.Tensor]] = {}
        candidate_geometry: dict[float, tuple[float, float, float]] = {}
        candidate_stack: dict[float, torch.Tensor] = {}
        for theta in [0.0, alpha]:
            if theta == 0.0:
                stack = messages["received_stack"]
                target_mean = messages["received_mean"]
                shift = torch.zeros_like(target_mean)
            else:
                stack, target_mean, shift = longitudinal_rebased_stack(
                    messages["received_stack"],
                    messages["weights"],
                    messages["innovation_mean"],
                    theta,
                    eps=eps,
                )
            candidate_stack[theta] = stack
            candidate_geometry[theta] = (
                float(torch.linalg.norm(target_mean).item()),
                float(torch.linalg.norm(shift).item()),
                _cosine(messages["received_mean"], target_mean, eps),
            )
            candidates[theta] = _apply_stack(
                global_vector=global_vector,
                stack=stack,
                weights=messages["weights"],
                operator=operator,
                pre_state=server_state,
                server_cfg=config.get("server_optimizer", {}),
                eps=eps,
            )
        total_candidate_operator_calls += 2
        response_means = [float("nan"), float("nan")]
        response_ses = [float("nan"), float("nan")]
        response_lcbs = [float("nan"), float("nan")]
        response_block_hash = ""
        selection_used_response = 0
        decision_scores = [float("nan"), float("nan")]
        if params.arm == "natural":
            selected_alpha = 0.0
        elif params.arm == "static_longitudinal":
            selected_alpha = alpha
        else:
            round_indices = [
                rotating_response_indices(
                    values,
                    samples=samples,
                    round_index=round_index,
                    seed=response_seed + params.seed * 101 + client_id * 10_007,
                )
                for client_id, values in enumerate(local_response_indices)
            ]
            response_block_hash = response_indices_hash(round_indices)
            losses = {
                theta: _client_candidate_losses(
                    template=template,
                    vector=candidates[theta][0],
                    data=data,
                    client_indices=round_indices,
                    device=device,
                )
                for theta in [0.0, alpha]
            }
            natural_losses = losses[0.0]
            for index, theta in enumerate([0.0, alpha]):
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
                response_lcbs[index] = float(aggregate["lcb"])
            if params.arm in {"task_response_longitudinal", "task_response_safe_longitudinal"}:
                selected_alpha, decision_scores = select_response_alpha(
                    alpha,
                    response_means,
                    previous=previous_alpha,
                    switch_penalty=switch_penalty,
                )
                selection_used_response = 1
                if (
                    params.arm == "task_response_safe_longitudinal"
                    and selected_alpha != 0.0
                    and response_lcbs[1] < 0.0
                ):
                    selected_alpha = 0.0
            else:
                blind_means = [response_means[1], response_means[0]]
                selected_alpha, decision_scores = select_response_alpha(
                    alpha,
                    blind_means,
                    previous=previous_alpha,
                    switch_penalty=switch_penalty,
                )
                if (
                    params.arm == "task_blind_safe_longitudinal"
                    and selected_alpha != 0.0
                    and response_lcbs[0] < 0.0
                ):
                    selected_alpha = 0.0
            response_seconds += 0.0
            total_response_examples += len(partitions) * samples * 2
            total_response_upload_bits += len(partitions) * 2 * 2 * scalar_bits
            total_candidate_payload_bits += (
                len(partitions) * 2 * parameter_count * scalar_bits
            )
        chosen_vector, chosen_state, chosen_step = candidates[selected_alpha]
        replay_error = float(torch.linalg.norm(
            chosen_vector - (global_vector + chosen_step)
        ).item())
        max_step_replay_error = max(max_step_replay_error, replay_error)
        switched = int(round_index > 0 and selected_alpha != previous_alpha)
        previous_alpha = selected_alpha
        selected_alphas.append(selected_alpha)
        global_vector = chosen_vector
        server_state = chosen_state
        history.append(global_vector.clone())
        geometry = candidate_geometry[selected_alpha]
        chosen_stack = candidate_stack[selected_alpha]
        centered_error = float(torch.linalg.norm(
            (chosen_stack - torch.sum(messages["weights"] * chosen_stack, dim=0))
            - (messages["received_stack"] - messages["received_mean"])
        ).item())
        chosen_shift = chosen_stack - messages["received_stack"]
        common_shift = chosen_shift[0]
        shift_spread = float(torch.linalg.norm(
            chosen_shift - common_shift.unsqueeze(0)
        ).item())
        max_centered_geometry_error = max(max_centered_geometry_error, centered_error)
        max_common_shift_spread = max(max_common_shift_spread, shift_spread)
        max_target_mean_error = max(
            max_target_mean_error,
            abs(geometry[0] - float(torch.linalg.norm(
                torch.sum(messages["weights"] * chosen_stack, dim=0)
            ).item())),
        )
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
            validation_points.append((round_index, validation_loss, validation_accuracy))
        trace.append({
            "dataset": dataset_name,
            "model": model_name,
            "seed": int(params.seed),
            "operator": operator,
            "scenario": params.scenario,
            "arm": params.arm,
            "round": round_index,
            "communication_round": round_index + 1,
            "partition_hash": partition_hash,
            "schedule_hash": messages["schedule_hash"],
            "response_partition_sha256": response_hash,
            "response_block_sha256": response_block_hash,
            "selected_alpha": selected_alpha,
            "alpha_switched": switched,
            "selection_used_response": selection_used_response,
            "response_means_json": json.dumps(response_means),
            "response_ses_json": json.dumps(response_ses),
            "response_lcbs_json": json.dumps(response_lcbs),
            "decision_scores_json": json.dumps(decision_scores),
            "response_samples_per_client": samples if params.arm in RESPONSE_ARMS else 0,
            "received_target_cosine": geometry[2],
            "common_shift_norm": geometry[1],
            "centered_geometry_error": centered_error,
            "common_shift_spread": shift_spread,
            "step_replay_error": replay_error,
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
    rounds_eval = np.asarray([item[0] for item in validation_points], dtype=float)
    losses = np.asarray([item[1] for item in validation_points], dtype=float)
    accuracies = np.asarray([item[2] for item in validation_points], dtype=float)
    span = float(rounds_eval[-1] - rounds_eval[0])
    if span <= 0.0:
        raise ValueError("At least two validation measurements are required")
    return {
        "dataset": dataset_name,
        "model": model_name,
        "seed": int(params.seed),
        "operator": operator,
        "scenario": params.scenario,
        "arm": params.arm,
        "rounds": int(params.rounds),
        "partition_hash": partition_hash,
        "response_partition_sha256": response_hash,
        "response_overlap": int(overlap),
        "initial_model_sha256": initial_hash,
        "final_model_sha256": _tensor_hash(global_vector),
        "total_local_steps": total_local_steps,
        "total_local_examples": total_local_examples,
        "total_response_examples": total_response_examples,
        "total_response_upload_bits": total_response_upload_bits,
        "total_response_upload_bytes": total_response_upload_bits // 8,
        "total_candidate_operator_calls": total_candidate_operator_calls,
        "total_candidate_payload_bits": total_candidate_payload_bits,
        "total_candidate_payload_bytes": total_candidate_payload_bits // 8,
        "incremental_candidate_payload_bits": 0,
        "incremental_candidate_payload_bytes": 0,
        "extra_local_steps": 0,
        "extra_local_examples": 0,
        "final_validation_loss": float(final_validation_loss),
        "final_validation_accuracy": float(final_validation_accuracy),
        "validation_loss_auc": float(np.trapezoid(losses, rounds_eval) / span),
        "validation_accuracy_auc": float(np.trapezoid(accuracies, rounds_eval) / span),
        "final_test_loss": float(final_test_loss),
        "final_test_accuracy": float(final_test_accuracy),
        "test_outcomes_recorded": int(endpoint_outcomes_recorded(config)),
        "mean_selected_alpha": float(np.mean(selected_alphas)),
        "nonzero_alpha_rounds": int(sum(value != 0.0 for value in selected_alphas)),
        "alpha_switches": int(sum(
            left != right for left, right in zip(selected_alphas[:-1], selected_alphas[1:], strict=True)
        )),
        "max_centered_geometry_error": max_centered_geometry_error,
        "max_common_shift_spread": max_common_shift_spread,
        "max_target_mean_error": max_target_mean_error,
        "max_step_replay_error": max_step_replay_error,
    }, trace
