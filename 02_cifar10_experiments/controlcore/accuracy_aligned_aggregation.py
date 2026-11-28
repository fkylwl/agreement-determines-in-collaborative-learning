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
from .model import make_cifar_model
from .phase_performance import _tensor_hash
from .response_state_aggregation import (
    rotating_response_indices,
    shuffled_response_mapping,
)
from .staleness_weight_headroom import staleness_adjusted_weights
from .tinyvgg import make_tiny_vgg


ACCURACY_ALIGNED_ARMS = {
    "natural",
    "fixed_theta",
    "ce_response",
    "margin_safe_response",
    "shuffled_margin_safe",
    "error_transition_response",
    "shuffled_error_transition",
}


@dataclass(frozen=True)
class AccuracyAlignedParams:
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


def soft_correctness(logits: torch.Tensor, targets: torch.Tensor, temperature: float) -> torch.Tensor:
    if float(temperature) <= 0.0:
        raise ValueError("margin_temperature must be positive")
    true_logits = logits.gather(1, targets[:, None]).squeeze(1)
    competitors = logits.clone()
    competitors.scatter_(1, targets[:, None], float("-inf"))
    margin = true_logits - competitors.max(dim=1).values
    return torch.sigmoid(margin / float(temperature))


def select_ce_theta(
    candidate_thetas: list[float],
    loss_gain_means: list[float],
    *,
    previous_theta: float,
    switch_penalty: float,
) -> tuple[int, list[float]]:
    if len(candidate_thetas) != len(loss_gain_means) or not candidate_thetas:
        raise ValueError("Candidate theta and CE response vectors are incompatible")
    scores = [
        float(gain) - float(switch_penalty) * (float(theta) - previous_theta) ** 2
        for theta, gain in zip(candidate_thetas, loss_gain_means, strict=True)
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


def select_margin_safe_theta(
    candidate_thetas: list[float],
    loss_gain_lcbs: list[float],
    soft_accuracy_gain_means: list[float],
    *,
    previous_theta: float,
    switch_penalty: float,
    loss_safety_tolerance: float,
) -> tuple[int, list[float], list[bool]]:
    if not (
        len(candidate_thetas) == len(loss_gain_lcbs) == len(soft_accuracy_gain_means)
        and candidate_thetas
    ):
        raise ValueError("Margin-safe response vectors are incompatible")
    scores = [
        float(gain) - float(switch_penalty) * (float(theta) - previous_theta) ** 2
        for theta, gain in zip(
            candidate_thetas, soft_accuracy_gain_means, strict=True
        )
    ]
    eligible = [
        bool(np.isclose(theta, 0.0) or float(lcb) >= -float(loss_safety_tolerance))
        for theta, lcb in zip(candidate_thetas, loss_gain_lcbs, strict=True)
    ]
    supported = [index for index, value in enumerate(eligible) if value]
    best = max(scores[index] for index in supported)
    tied = [index for index in supported if scores[index] == best]
    selected = min(
        tied,
        key=lambda index: (
            abs(float(candidate_thetas[index]) - previous_theta),
            abs(float(candidate_thetas[index])),
            float(candidate_thetas[index]),
        ),
    )
    return selected, scores, eligible


def select_error_transition_theta(
    candidate_thetas: list[float],
    correctness_gain_means: list[float],
    correctness_gain_ses: list[float],
    loss_gain_means: list[float],
    *,
    previous_theta: float,
    switch_penalty: float,
    one_se_multiplier: float,
) -> tuple[int, list[float], list[bool]]:
    if not (
        len(candidate_thetas)
        == len(correctness_gain_means)
        == len(correctness_gain_ses)
        == len(loss_gain_means)
        and candidate_thetas
    ):
        raise ValueError("Error-transition response vectors are incompatible")
    if float(one_se_multiplier) < 0.0:
        raise ValueError("one_se_multiplier must be nonnegative")
    accuracy_scores = [
        float(gain) - float(switch_penalty) * (float(theta) - previous_theta) ** 2
        for theta, gain in zip(
            candidate_thetas, correctness_gain_means, strict=True
        )
    ]
    top_index = int(np.argmax(np.asarray(accuracy_scores, dtype=float)))
    threshold = (
        accuracy_scores[top_index]
        - float(one_se_multiplier) * float(correctness_gain_ses[top_index])
    )
    near_best = [score >= threshold for score in accuracy_scores]
    eligible = [index for index, value in enumerate(near_best) if value]
    loss_scores = [
        float(loss_gain_means[index])
        - float(switch_penalty)
        * (float(candidate_thetas[index]) - previous_theta) ** 2
        for index in range(len(candidate_thetas))
    ]
    best_loss = max(loss_scores[index] for index in eligible)
    tied = [index for index in eligible if loss_scores[index] == best_loss]
    selected = min(
        tied,
        key=lambda index: (
            abs(float(candidate_thetas[index]) - previous_theta),
            abs(float(candidate_thetas[index])),
            float(candidate_thetas[index]),
        ),
    )
    return selected, accuracy_scores, near_best


def _client_candidate_responses(
    *,
    template: torch.nn.Module,
    vector: torch.Tensor,
    data: CifarData,
    client_indices: list[np.ndarray],
    margin_temperature: float,
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    model = copy.deepcopy(template).to(device)
    load_vector(model, vector)
    model.eval()
    loss_rows: list[np.ndarray] = []
    correctness_rows: list[np.ndarray] = []
    hard_correctness_rows: list[np.ndarray] = []
    with torch.no_grad():
        for indices in client_indices:
            loader = DataLoader(
                Subset(data.train_eval, [int(value) for value in indices]),
                batch_size=len(indices),
                shuffle=False,
                num_workers=0,
            )
            inputs, targets = next(iter(loader))
            targets = targets.to(device, non_blocking=True)
            logits = model(inputs.to(device, non_blocking=True))
            losses = F.cross_entropy(logits, targets, reduction="none")
            correctness = soft_correctness(logits, targets, margin_temperature)
            hard_correctness = logits.argmax(dim=1).eq(targets).to(torch.float32)
            loss_rows.append(losses.detach().cpu().numpy().astype(float, copy=False))
            correctness_rows.append(
                correctness.detach().cpu().numpy().astype(float, copy=False)
            )
            hard_correctness_rows.append(
                hard_correctness.detach().cpu().numpy().astype(float, copy=False)
            )
    return (
        np.stack(loss_rows),
        np.stack(correctness_rows),
        np.stack(hard_correctness_rows),
    )


def endpoint_outcomes_recorded(config: dict[str, Any]) -> bool:
    stage = str(config.get("protocol", {}).get("stage", "")).lower()
    if stage == "smoke":
        return True
    if stage == "development":
        return False
    raise ValueError(f"Unsupported accuracy-aligned stage: {stage!r}")


def _make_model(config: dict[str, Any]) -> torch.nn.Module:
    train_cfg = config["training"]
    dataset_name = str(config["dataset"].get("name", "cifar10")).lower()
    model_name = str(train_cfg.get("model", "resnet8")).lower()
    kwargs = {
        "num_classes": 10 if dataset_name == "cifar10" else 100,
        "width": int(train_cfg.get("width", 16)),
        "norm_groups": int(train_cfg.get("norm_groups", 8)),
    }
    if model_name == "tinyvgg_bn":
        return make_tiny_vgg(**kwargs, normalization="batch")
    if model_name in {"resnet8", "resnet8_gn", "cifar_resnet8"}:
        return make_cifar_model(model=model_name, **kwargs)
    raise ValueError(f"Unsupported accuracy-aligned model: {model_name!r}")


def run_accuracy_aligned_cifar(
    *,
    data: CifarData,
    partitions: list[np.ndarray],
    local_response_indices: list[np.ndarray],
    params: AccuracyAlignedParams,
    config: dict[str, Any],
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    seed_everything(params.seed)
    if params.arm not in ACCURACY_ALIGNED_ARMS:
        raise ValueError(f"Unsupported accuracy-aligned arm: {params.arm}")
    train_cfg = config["training"]
    eval_cfg = config["evaluation"]
    response_cfg = config["accuracy_aligned_response"]
    eps = float(config.get("eps", 1e-12))
    device = torch.device(str(train_cfg["device"]))
    configure_determinism(bool(train_cfg.get("deterministic", True)))
    operator = str(params.operator).lower()
    if operator != "fedadam":
        raise ValueError("The first accuracy-aligned development is FedAdam-only")
    if len(partitions) != len(local_response_indices):
        raise ValueError("Training and response partition counts differ")
    candidate_thetas = [float(value) for value in response_cfg["candidate_thetas"]]
    if candidate_thetas != sorted(candidate_thetas):
        raise ValueError("candidate_thetas must be strictly increasing")
    if 0.0 not in candidate_thetas or len(set(candidate_thetas)) != len(candidate_thetas):
        raise ValueError("candidate_thetas must be unique and include zero")
    fixed_theta = float(response_cfg["fixed_theta"])
    if fixed_theta not in candidate_thetas:
        raise ValueError("fixed_theta must belong to candidate_thetas")
    samples = int(response_cfg["samples_per_client"])
    confidence = float(response_cfg.get("response_confidence", 0.95))
    switch_penalty = float(response_cfg.get("switch_penalty", 0.001))
    margin_temperature = float(response_cfg.get("margin_temperature", 1.0))
    loss_safety_tolerance = float(response_cfg.get("loss_safety_tolerance", 0.0))
    one_se_multiplier = float(response_cfg.get("one_se_multiplier", 1.0))
    scalar_bits = int(response_cfg.get("scalar_bits", 32))
    response_seed = int(response_cfg.get("response_seed", 2026082311))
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
    model_name = str(train_cfg.get("model", "resnet8")).lower()
    template = _make_model(config)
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
    theta_switches = 0
    selected_thetas: list[float] = []
    rounds_with_safe_nonzero_candidate = 0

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
        count = len(candidate_thetas)
        loss_means = [float("nan")] * count
        loss_ses = [float("nan")] * count
        loss_lcbs = [float("nan")] * count
        soft_means = [float("nan")] * count
        soft_ses = [float("nan")] * count
        soft_lcbs = [float("nan")] * count
        correctness_means = [float("nan")] * count
        correctness_ses = [float("nan")] * count
        correctness_lcbs = [float("nan")] * count
        repair_rates = [float("nan")] * count
        harm_rates = [float("nan")] * count
        scores = [float("nan")] * count
        eligible = [False] * count
        response_sources = list(range(count))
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
            responses = {
                theta: _client_candidate_responses(
                    template=template,
                    vector=candidates[theta][0],
                    data=data,
                    client_indices=round_indices,
                    margin_temperature=margin_temperature,
                    device=device,
                )
                for theta in candidate_thetas
            }
            natural_losses, natural_soft, natural_correct = responses[0.0]
            for index, theta in enumerate(candidate_thetas):
                candidate_losses, candidate_soft, candidate_correct = responses[theta]
                loss_gains = natural_losses - candidate_losses
                soft_gains = candidate_soft - natural_soft
                correctness_gains = candidate_correct - natural_correct
                for gains, means, ses, lcbs in [
                    (loss_gains, loss_means, loss_ses, loss_lcbs),
                    (soft_gains, soft_means, soft_ses, soft_lcbs),
                    (
                        correctness_gains,
                        correctness_means,
                        correctness_ses,
                        correctness_lcbs,
                    ),
                ]:
                    client_means = gains.mean(axis=1)
                    client_ses = gains.std(axis=1, ddof=1) / math.sqrt(samples)
                    aggregate = aggregate_sufficient_margin(
                        client_means,
                        client_ses,
                        population_sizes,
                        samples_per_client=samples,
                        confidence=confidence,
                    )
                    means[index] = float(aggregate["mean"])
                    ses[index] = float(aggregate["se"])
                    lcbs[index] = float(aggregate["lcb"])
                repair_rates[index] = float(np.mean(
                    (natural_correct == 0.0) & (candidate_correct == 1.0)
                ))
                harm_rates[index] = float(np.mean(
                    (natural_correct == 1.0) & (candidate_correct == 0.0)
                ))
            decision_loss_lcbs = list(loss_lcbs)
            decision_soft_means = list(soft_means)
            if params.arm == "shuffled_margin_safe":
                permutation = shuffled_response_mapping(
                    count, seed=params.seed, round_index=round_index
                )
                decision_loss_lcbs = [loss_lcbs[int(index)] for index in permutation]
                decision_soft_means = [soft_means[int(index)] for index in permutation]
                response_sources = [int(index) for index in permutation]
            decision_correctness_means = list(correctness_means)
            decision_correctness_ses = list(correctness_ses)
            decision_loss_means = list(loss_means)
            if params.arm == "shuffled_error_transition":
                nonzero = [
                    index for index, theta in enumerate(candidate_thetas)
                    if not np.isclose(theta, 0.0)
                ]
                if len(nonzero) < 2:
                    raise ValueError(
                        "Shuffled error transition requires two nonzero candidates"
                    )
                shifted = nonzero[1:] + nonzero[:1]
                response_sources = list(range(count))
                for destination, source in zip(nonzero, shifted, strict=True):
                    decision_correctness_means[destination] = correctness_means[source]
                    decision_correctness_ses[destination] = correctness_ses[source]
                    decision_loss_means[destination] = loss_means[source]
                    response_sources[destination] = source
            if params.arm == "ce_response":
                selected_index, scores = select_ce_theta(
                    candidate_thetas,
                    loss_means,
                    previous_theta=previous_theta,
                    switch_penalty=switch_penalty,
                )
                eligible = [True] * count
            elif params.arm in {"margin_safe_response", "shuffled_margin_safe"}:
                selected_index, scores, eligible = select_margin_safe_theta(
                    candidate_thetas,
                    decision_loss_lcbs,
                    decision_soft_means,
                    previous_theta=previous_theta,
                    switch_penalty=switch_penalty,
                    loss_safety_tolerance=loss_safety_tolerance,
                )
                rounds_with_safe_nonzero_candidate += int(any(
                    flag and not np.isclose(theta, 0.0)
                    for theta, flag in zip(candidate_thetas, eligible, strict=True)
                ))
            else:
                selected_index, scores, eligible = select_error_transition_theta(
                    candidate_thetas,
                    decision_correctness_means,
                    decision_correctness_ses,
                    decision_loss_means,
                    previous_theta=previous_theta,
                    switch_penalty=switch_penalty,
                    one_se_multiplier=one_se_multiplier,
                )
                rounds_with_safe_nonzero_candidate += int(any(
                    flag and not np.isclose(theta, 0.0)
                    for theta, flag in zip(candidate_thetas, eligible, strict=True)
                ))
            selected_theta = candidate_thetas[selected_index]
            source_theta = candidate_thetas[response_sources[selected_index]]
            total_response_examples += clients * samples * count
            scalars_per_candidate = (
                2 if params.arm == "ce_response" else 4
            )
            total_response_upload_bits += (
                clients * count * scalars_per_candidate * scalar_bits
            )
        chosen_vector, chosen_state, chosen_step = candidates[selected_theta]
        replay_error = float(
            torch.linalg.norm(chosen_vector - (global_vector + chosen_step)).item()
        )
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
            "eligible_nonzero_candidates": int(sum(
                flag and not np.isclose(theta, 0.0)
                for theta, flag in zip(candidate_thetas, eligible, strict=True)
            )),
            "delayed_clients": int(sum(int(value) > 0 for value in messages["delays"])),
            "step_norm": float(torch.linalg.norm(chosen_step).item()),
            "validation_loss": validation_loss,
            "validation_accuracy": validation_accuracy,
        }
        for index, theta in enumerate(candidate_thetas):
            label = str(theta).replace("-", "m").replace(".", "p")
            row[f"loss_gain_mean_{label}"] = loss_means[index]
            row[f"loss_gain_se_{label}"] = loss_ses[index]
            row[f"loss_gain_lcb_{label}"] = loss_lcbs[index]
            row[f"soft_accuracy_gain_mean_{label}"] = soft_means[index]
            row[f"soft_accuracy_gain_se_{label}"] = soft_ses[index]
            row[f"soft_accuracy_gain_lcb_{label}"] = soft_lcbs[index]
            row[f"correctness_gain_mean_{label}"] = correctness_means[index]
            row[f"correctness_gain_se_{label}"] = correctness_ses[index]
            row[f"correctness_gain_lcb_{label}"] = correctness_lcbs[index]
            row[f"repair_rate_{label}"] = repair_rates[index]
            row[f"harm_rate_{label}"] = harm_rates[index]
            row[f"decision_score_{label}"] = scores[index]
            row[f"eligible_{label}"] = int(eligible[index])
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
        "rounds_with_safe_nonzero_candidate": rounds_with_safe_nonzero_candidate,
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
