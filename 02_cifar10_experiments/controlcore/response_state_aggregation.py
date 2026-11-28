from __future__ import annotations

import copy
from dataclasses import dataclass
import hashlib
import math
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset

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
from .phase_performance import _tensor_hash
from .staleness_weight_headroom import staleness_adjusted_weights
from .tinyvgg import make_tiny_vgg


RESPONSE_STATE_ARMS = {
    "natural",
    "fixed_theta",
    "instantaneous_response",
    "shuffled_instantaneous",
    "response_state",
    "shuffled_state",
}


@dataclass(frozen=True)
class ResponseStateParams:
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


def rotating_response_indices(
    indices: np.ndarray,
    *,
    samples: int,
    round_index: int,
    seed: int,
) -> np.ndarray:
    values = np.asarray(indices, dtype=np.int64)
    if int(samples) < 2 or len(values) < int(samples):
        raise ValueError("Local response partition is too small")
    rng = np.random.default_rng(int(seed))
    order = rng.permutation(values)
    start = (int(round_index) * int(samples)) % len(order)
    positions = (start + np.arange(int(samples))) % len(order)
    return order[positions]


def select_response_theta(
    candidate_thetas: list[float],
    response_means: list[float],
    *,
    previous_theta: float,
    switch_penalty: float,
) -> tuple[int, list[float]]:
    if len(candidate_thetas) != len(response_means) or not candidate_thetas:
        raise ValueError("Candidate theta and response vectors are incompatible")
    scores = [
        float(mean) - float(switch_penalty) * (float(theta) - previous_theta) ** 2
        for theta, mean in zip(candidate_thetas, response_means, strict=True)
    ]
    best = max(scores)
    eligible = [index for index, value in enumerate(scores) if value == best]
    selected = min(
        eligible,
        key=lambda index: (
            abs(float(candidate_thetas[index]) - previous_theta),
            abs(float(candidate_thetas[index])),
            float(candidate_thetas[index]),
        ),
    )
    return selected, scores


def select_smoothed_theta(
    candidate_thetas: list[float],
    response_state: list[float],
    *,
    previous_theta: float,
    switch_penalty: float,
    dwell_rounds: int,
    minimum_dwell_rounds: int,
) -> tuple[int, list[float]]:
    if len(candidate_thetas) != len(response_state) or not candidate_thetas:
        raise ValueError("Candidate theta and response-state vectors are incompatible")
    previous_index = candidate_thetas.index(float(previous_theta))
    scores = [
        float(value) - float(switch_penalty) * (float(theta) - previous_theta) ** 2
        for theta, value in zip(candidate_thetas, response_state, strict=True)
    ]
    if int(dwell_rounds) < int(minimum_dwell_rounds):
        return previous_index, scores
    eligible = {
        previous_index,
        max(0, previous_index - 1),
        min(len(candidate_thetas) - 1, previous_index + 1),
    }
    best = max(scores[index] for index in eligible)
    tied = [index for index in eligible if scores[index] == best]
    selected = min(
        tied,
        key=lambda index: (
            abs(float(candidate_thetas[index]) - previous_theta),
            abs(float(candidate_thetas[index])),
            float(candidate_thetas[index]),
        ),
    )
    return selected, scores


def shuffled_response_mapping(count: int, *, seed: int, round_index: int) -> np.ndarray:
    if int(count) < 2:
        raise ValueError("Shuffled response requires at least two candidates")
    rng = np.random.default_rng(
        int(seed) * 1_000_003 + int(round_index) * 9_176 + 20260823
    )
    permutation = rng.permutation(int(count))
    if np.array_equal(permutation, np.arange(int(count))):
        permutation = np.roll(permutation, 1)
    return permutation


def _client_candidate_losses(
    *,
    template: torch.nn.Module,
    vector: torch.Tensor,
    data: CifarData,
    client_indices: list[np.ndarray],
    device: torch.device,
) -> np.ndarray:
    model = copy.deepcopy(template).to(device)
    load_vector(model, vector)
    model.eval()
    rows: list[np.ndarray] = []
    with torch.no_grad():
        for indices in client_indices:
            loader = DataLoader(
                Subset(data.train_eval, [int(value) for value in indices]),
                batch_size=len(indices),
                shuffle=False,
                num_workers=0,
            )
            inputs, targets = next(iter(loader))
            logits = model(inputs.to(device, non_blocking=True))
            losses = F.cross_entropy(
                logits, targets.to(device, non_blocking=True), reduction="none"
            )
            rows.append(losses.detach().cpu().numpy().astype(float, copy=False))
    return np.stack(rows)


def endpoint_outcomes_recorded(config: dict[str, Any]) -> bool:
    stage = str(config.get("protocol", {}).get("stage", "")).lower()
    if stage in {"smoke", "formal_holdout"}:
        return True
    if stage == "development":
        return False
    raise ValueError(f"Unsupported response-state stage: {stage!r}")


def run_response_state_cifar(
    *,
    data: CifarData,
    partitions: list[np.ndarray],
    local_response_indices: list[np.ndarray],
    params: ResponseStateParams,
    config: dict[str, Any],
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    seed_everything(params.seed)
    if params.arm not in RESPONSE_STATE_ARMS:
        raise ValueError(f"Unsupported response-state arm: {params.arm}")
    train_cfg = config["training"]
    eval_cfg = config["evaluation"]
    adaptive_cfg = config["response_state"]
    eps = float(config.get("eps", 1e-12))
    device = torch.device(str(train_cfg["device"]))
    configure_determinism(bool(train_cfg.get("deterministic", True)))
    operator = str(params.operator).lower()
    if operator != "fedadam":
        raise ValueError("The first response-state development is FedAdam-only")
    if len(partitions) != len(local_response_indices):
        raise ValueError("Training and response partition counts differ")
    candidate_thetas = [float(value) for value in adaptive_cfg["candidate_thetas"]]
    if 0.0 not in candidate_thetas or len(set(candidate_thetas)) != len(candidate_thetas):
        raise ValueError("candidate_thetas must be unique and include zero")
    if candidate_thetas != sorted(candidate_thetas):
        raise ValueError("candidate_thetas must be strictly increasing")
    fixed_theta = float(adaptive_cfg["fixed_theta"])
    if fixed_theta not in candidate_thetas:
        raise ValueError("fixed_theta must belong to candidate_thetas")
    samples = int(adaptive_cfg["samples_per_client"])
    confidence = float(adaptive_cfg.get("response_confidence", 0.95))
    switch_penalty = float(adaptive_cfg.get("switch_penalty", 0.001))
    state_beta = float(adaptive_cfg.get("state_beta", 0.9))
    minimum_dwell_rounds = int(adaptive_cfg.get("minimum_dwell_rounds", 4))
    if not 0.0 <= state_beta < 1.0:
        raise ValueError("state_beta must lie in [0, 1)")
    if minimum_dwell_rounds < 1:
        raise ValueError("minimum_dwell_rounds must be positive")
    scalar_bits = int(adaptive_cfg.get("scalar_bits", 32))
    response_seed = int(adaptive_cfg.get("response_seed", 2026082311))
    clients = len(partitions)
    population_sizes = np.asarray([
        len(train) + len(response)
        for train, response in zip(partitions, local_response_indices, strict=True)
    ], dtype=float)
    response_hash = hashlib.sha256()
    for client_id, values in enumerate(local_response_indices):
        response_hash.update(f"{client_id}:".encode("ascii"))
        response_hash.update(np.asarray(values, dtype=np.int64).tobytes())
    dataset_name = str(config["dataset"].get("name", "cifar10")).lower()
    model_name = str(train_cfg.get("model", "tinyvgg_bn")).lower()
    if model_name != "tinyvgg_bn":
        raise ValueError("This development configuration requires TinyVGG-BN")
    template = make_tiny_vgg(
        num_classes=10 if dataset_name == "cifar10" else 100,
        width=int(train_cfg.get("width", 32)),
        norm_groups=int(train_cfg.get("norm_groups", 8)),
        normalization="batch",
    )
    global_vector = flatten_parameters(template)
    initial_hash = _tensor_hash(global_vector)
    history = [global_vector.clone()]
    server_state: dict[str, Any] = {}
    trace: list[dict[str, Any]] = []
    validation_points: list[tuple[int, float, float]] = []
    total_local_steps = 0
    total_local_examples = 0
    total_response_examples = 0
    total_response_upload_bits = 0
    total_candidate_operator_calls = 0
    max_step_replay_error = 0.0
    previous_theta = 0.0
    response_state_values = [0.0] * len(candidate_thetas)
    dwell_rounds = minimum_dwell_rounds
    theta_switches = 0
    selected_thetas: list[float] = []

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
        if params.arm == "natural":
            active_thetas = [0.0]
        elif params.arm == "fixed_theta":
            active_thetas = [fixed_theta]
        else:
            active_thetas = candidate_thetas
        candidates: dict[float, tuple[torch.Tensor, dict[str, Any], torch.Tensor]] = {}
        for theta in active_thetas:
            adjusted = staleness_adjusted_weights(
                messages["weights"], messages["delays"], theta, eps=eps
            )
            candidates[theta] = _apply_stack(
                global_vector=global_vector,
                stack=messages["received_stack"],
                weights=adjusted,
                operator=operator,
                pre_state=server_state,
                server_cfg=config.get("server_optimizer", {}),
                eps=eps,
            )
        total_candidate_operator_calls += len(active_thetas)
        response_means = [float("nan")] * len(candidate_thetas)
        response_ses = [float("nan")] * len(candidate_thetas)
        response_lcbs = [float("nan")] * len(candidate_thetas)
        response_sources = list(range(len(candidate_thetas)))
        scores = [float("nan")] * len(candidate_thetas)
        if params.arm == "natural":
            selected_theta = 0.0
            source_theta = 0.0
        elif params.arm == "fixed_theta":
            selected_theta = fixed_theta
            source_theta = fixed_theta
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
            candidate_losses = {
                theta: _client_candidate_losses(
                    template=template,
                    vector=candidates[theta][0],
                    data=data,
                    client_indices=round_indices,
                    device=device,
                )
                for theta in candidate_thetas
            }
            natural_losses = candidate_losses[0.0]
            for index, theta in enumerate(candidate_thetas):
                gains = natural_losses - candidate_losses[theta]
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
            decision_means = list(response_means)
            if params.arm in {"shuffled_instantaneous", "shuffled_state"}:
                permutation = shuffled_response_mapping(
                    len(candidate_thetas), seed=params.seed, round_index=round_index
                )
                decision_means = [response_means[int(index)] for index in permutation]
                response_sources = [int(index) for index in permutation]
            if params.arm in {"instantaneous_response", "shuffled_instantaneous"}:
                selected_index, scores = select_response_theta(
                    candidate_thetas,
                    decision_means,
                    previous_theta=previous_theta,
                    switch_penalty=switch_penalty,
                )
            else:
                response_state_values = [
                    state_beta * old + (1.0 - state_beta) * current
                    for old, current in zip(
                        response_state_values, decision_means, strict=True
                    )
                ]
                selected_index, scores = select_smoothed_theta(
                    candidate_thetas,
                    response_state_values,
                    previous_theta=previous_theta,
                    switch_penalty=switch_penalty,
                    dwell_rounds=dwell_rounds,
                    minimum_dwell_rounds=minimum_dwell_rounds,
                )
            selected_theta = candidate_thetas[selected_index]
            source_theta = candidate_thetas[response_sources[selected_index]]
            total_response_examples += clients * samples * len(candidate_thetas)
            total_response_upload_bits += clients * len(candidate_thetas) * 2 * scalar_bits
        chosen_vector, chosen_state, chosen_step = candidates[selected_theta]
        replay_error = float(
            torch.linalg.norm(chosen_vector - (global_vector + chosen_step)).item()
        )
        max_step_replay_error = max(max_step_replay_error, replay_error)
        theta_changed = bool(selected_theta != previous_theta)
        switched = bool(round_index > 0 and theta_changed)
        theta_switches += int(switched)
        dwell_rounds = 1 if theta_changed else dwell_rounds + 1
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
            validation_points.append(
                (round_index, float(validation_loss), float(validation_accuracy))
            )
        row = {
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
            "dwell_rounds": int(dwell_rounds),
            "delayed_clients": int(sum(int(value) > 0 for value in messages["delays"])),
            "step_norm": float(torch.linalg.norm(chosen_step).item()),
            "validation_loss": validation_loss,
            "validation_accuracy": validation_accuracy,
        }
        for index, theta in enumerate(candidate_thetas):
            label = str(theta).replace("-", "m").replace(".", "p")
            row[f"response_mean_{label}"] = response_means[index]
            row[f"response_se_{label}"] = response_ses[index]
            row[f"response_lcb_{label}"] = response_lcbs[index]
            row[f"decision_score_{label}"] = scores[index]
            row[f"response_state_{label}"] = (
                response_state_values[index]
                if params.arm in {"response_state", "shuffled_state"}
                else float("nan")
            )
        trace.append(row)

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
    counts = {
        theta: int(sum(value == theta for value in selected_thetas))
        for theta in candidate_thetas
    }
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
        "total_local_steps": total_local_steps,
        "total_local_examples": total_local_examples,
        "total_response_examples": total_response_examples,
        "total_response_upload_bits": total_response_upload_bits,
        "total_candidate_operator_calls": total_candidate_operator_calls,
        "mean_selected_theta": float(np.mean(selected_thetas)),
        "nonzero_theta_rounds": int(sum(value != 0.0 for value in selected_thetas)),
        "theta_switches": theta_switches,
        "state_beta": state_beta,
        "minimum_dwell_rounds": minimum_dwell_rounds,
        "selection_counts_json": str({str(key): value for key, value in counts.items()}),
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
