from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch

from .common_mode import centered_stack
from .experiment import (
    CifarData,
    configure_determinism,
    evaluate,
    flatten_parameters,
    seed_everything,
)
from .horizon_branches import _apply_stack, _local_messages
from .model import make_cifar_model
from .phase_performance import _tensor_hash, _weighted_mean


ARMS = (
    "natural",
    "longitudinal_rebase_fixed",
    "longitudinal_rebase_angular_gated",
)


@dataclass(frozen=True)
class LongitudinalRebaseParams:
    scenario: str
    seed: int
    dirichlet_alpha: float
    learning_rate: float
    local_epochs: int
    client_fraction: float
    delay: int
    rounds: int
    operator: str
    arm: str


def norm_matched_longitudinal_mean(
    received_mean: torch.Tensor,
    innovation_mean: torch.Tensor,
    alpha: float,
    *,
    eps: float,
) -> torch.Tensor:
    """Rotate toward the innovation mean while preserving received-step norm."""
    value = float(alpha)
    if not 0.0 <= value <= 1.0:
        raise ValueError("alpha must lie in [0, 1]")
    if value == 0.0:
        return received_mean.clone()
    received_norm = torch.linalg.norm(received_mean)
    innovation_norm = torch.linalg.norm(innovation_mean)
    if float(received_norm.item()) <= eps:
        return received_mean.clone()
    if float(innovation_norm.item()) <= eps:
        raise ValueError("innovation mean is too small to define rebasing direction")
    matched_innovation = innovation_mean * (received_norm / innovation_norm)
    mixed = (1.0 - value) * received_mean + value * matched_innovation
    mixed_norm = torch.linalg.norm(mixed)
    if float(mixed_norm.item()) <= eps:
        raise ValueError("longitudinal mixture cancels to an undefined direction")
    return mixed * (received_norm / mixed_norm)


def longitudinal_rebased_stack(
    received_stack: torch.Tensor,
    weights: torch.Tensor,
    innovation_mean: torch.Tensor,
    alpha: float,
    *,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Change only the weighted common coordinate of the received messages."""
    received_mean = _weighted_mean(received_stack, weights)
    target_mean = norm_matched_longitudinal_mean(
        received_mean, innovation_mean, alpha, eps=eps
    )
    common_shift = target_mean - received_mean
    return received_stack + common_shift.unsqueeze(0), target_mean, common_shift


def _partition_hash(partitions: list[np.ndarray]) -> str:
    digest = hashlib.sha256()
    for client_id, indices in enumerate(partitions):
        digest.update(f"{client_id}:".encode("ascii"))
        digest.update(np.asarray(indices, dtype=np.int64).tobytes())
    return digest.hexdigest()


def _cosine(left: torch.Tensor, right: torch.Tensor, eps: float) -> float:
    denominator = float(torch.linalg.norm(left) * torch.linalg.norm(right))
    if denominator <= eps:
        return 0.0
    return float(np.clip(torch.dot(left, right).item() / denominator, -1.0, 1.0))


def effective_rebase_alpha(
    received_mean: torch.Tensor,
    innovation_mean: torch.Tensor,
    fixed_alpha: float,
    *,
    mode: str,
    eps: float,
) -> tuple[float, float]:
    """Return a fixed or geometry-gated dose without task information."""
    cosine = _cosine(received_mean, innovation_mean, eps)
    if mode == "fixed":
        return float(fixed_alpha), cosine
    if mode != "angular_gated":
        raise ValueError(f"Unsupported longitudinal rebase action mode: {mode}")
    if float(torch.linalg.norm(received_mean).item()) <= eps:
        return 0.0, cosine
    if float(torch.linalg.norm(innovation_mean).item()) <= eps:
        return 0.0, cosine
    gate = float(np.clip(1.0 - cosine, 0.0, 1.0))
    return float(fixed_alpha) * gate, cosine


def endpoint_outcomes_recorded(config: dict[str, Any]) -> bool:
    stage = str(config.get("protocol", {}).get("stage", "")).lower()
    if stage == "development":
        return False
    if stage in {"smoke", "formal", "formal_holdout"}:
        return True
    raise ValueError(f"Unsupported longitudinal-rebase stage: {stage!r}")


def run_longitudinal_rebased_aggregation_cifar(
    *,
    data: CifarData,
    partitions: list[np.ndarray],
    params: LongitudinalRebaseParams,
    config: dict[str, Any],
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    seed_everything(params.seed)
    train_cfg = config["training"]
    evaluation_cfg = config["evaluation"]
    algorithm_cfg = config["longitudinal_rebased_aggregation"]
    eps = float(config.get("eps", 1e-12))
    device = torch.device(str(train_cfg["device"]))
    configure_determinism(bool(train_cfg.get("deterministic", True)))
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(f"CUDA requested but unavailable: {device}")
    operator = str(params.operator).lower()
    if operator not in {"fedavg", "fedprox", "fedadam"}:
        raise ValueError(f"Unsupported federated operator: {operator}")
    if params.arm not in ARMS:
        raise ValueError(f"Unsupported longitudinal-rebase arm: {params.arm}")
    fixed_alpha = float(algorithm_cfg["fixed_alpha"])
    if not 0.0 < fixed_alpha < 1.0:
        raise ValueError("fixed_alpha must lie strictly between zero and one")
    action_mode = str(algorithm_cfg.get("action_mode", "fixed"))
    proximal_mu = (
        float(config.get("federated", {}).get("fedprox_mu", 0.01))
        if operator == "fedprox"
        else 0.0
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
    initial_hash = _tensor_hash(global_vector)
    partition_hash = _partition_hash(partitions)
    history = [global_vector.clone()]
    server_state: dict[str, Any] = {}
    trace: list[dict[str, Any]] = []
    validation_points: list[tuple[int, float, float]] = []
    total_local_steps = 0
    total_local_examples = 0
    max_step_replay_error = 0.0
    max_target_mean_error = 0.0
    max_centered_geometry_error = 0.0
    max_common_shift_spread = 0.0
    max_pre_operator_norm_error = 0.0
    direction_cosines: list[float] = []
    effective_alphas: list[float] = []
    angular_gates: list[float] = []
    common_shift_norms: list[float] = []
    pre_step_norms: list[float] = []
    post_step_norms: list[float] = []
    server_cfg = config.get("server_optimizer", {})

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
        received_stack = messages["received_stack"]
        weights = messages["weights"]
        if params.arm == "natural":
            alpha, direction_cosine = 0.0, _cosine(
                messages["received_mean"], messages["innovation_mean"], eps
            )
        else:
            mode = "fixed" if params.arm == "longitudinal_rebase_fixed" else action_mode
            alpha, direction_cosine = effective_rebase_alpha(
                messages["received_mean"],
                messages["innovation_mean"],
                fixed_alpha,
                mode=mode,
                eps=eps,
            )
        angular_gate = (
            float(alpha / fixed_alpha) if fixed_alpha > eps and params.arm != "natural" else 0.0
        )
        corrected_stack, target_mean, common_shift = longitudinal_rebased_stack(
            received_stack,
            weights,
            messages["innovation_mean"],
            alpha,
            eps=eps,
        )
        corrected_mean = _weighted_mean(corrected_stack, weights)
        target_error = float(torch.linalg.norm(corrected_mean - target_mean).item())
        centered_error = float(torch.linalg.norm(
            centered_stack(corrected_stack, weights)
            - centered_stack(received_stack, weights)
        ).item())
        shifts = corrected_stack - received_stack
        shift_spread = float(torch.linalg.norm(
            shifts - common_shift.unsqueeze(0)
        ).item())
        received_norm = float(torch.linalg.norm(messages["received_mean"]).item())
        target_norm = float(torch.linalg.norm(target_mean).item())
        max_target_mean_error = max(max_target_mean_error, target_error)
        max_centered_geometry_error = max(
            max_centered_geometry_error, centered_error
        )
        max_common_shift_spread = max(max_common_shift_spread, shift_spread)
        max_pre_operator_norm_error = max(
            max_pre_operator_norm_error, abs(target_norm - received_norm)
        )
        direction_cosines.append(direction_cosine)
        effective_alphas.append(alpha)
        angular_gates.append(angular_gate)
        common_shift_norms.append(float(torch.linalg.norm(common_shift).item()))
        pre_step_norms.append(target_norm)
        next_vector, next_state, step = _apply_stack(
            global_vector=global_vector,
            stack=corrected_stack,
            weights=weights,
            operator=operator,
            pre_state=server_state,
            server_cfg=server_cfg,
            eps=eps,
        )
        replay_error = float(
            torch.linalg.norm(next_vector - (global_vector + step)).item()
        )
        max_step_replay_error = max(max_step_replay_error, replay_error)
        post_step_norms.append(float(torch.linalg.norm(step).item()))
        global_vector = next_vector
        server_state = next_state
        history.append(global_vector.clone())
        validation_loss = float("nan")
        validation_accuracy = float("nan")
        if (
            round_index % max(1, int(evaluation_cfg.get("interval", 5))) == 0
            or round_index == params.rounds - 1
        ):
            validation_loss, validation_accuracy = evaluate(
                template,
                global_vector,
                data.validation,
                batch_size=int(evaluation_cfg.get("batch_size", 256)),
                max_batches=(
                    None
                    if evaluation_cfg.get("max_validation_batches") is None
                    else int(evaluation_cfg["max_validation_batches"])
                ),
                device=device,
            )
            validation_points.append(
                (round_index, float(validation_loss), float(validation_accuracy))
            )
        trace.append({
            "dataset": dataset_name,
            "model": model_name,
            "seed": int(params.seed),
            "operator": operator,
            "scenario": params.scenario,
            "arm": params.arm,
            "alpha": alpha,
            "angular_gate": angular_gate,
            "round": round_index,
            "communication_round": round_index + 1,
            "partition_hash": partition_hash,
            "schedule_hash": messages["schedule_hash"],
            "delayed_clients": int(sum(int(value) > 0 for value in messages["delays"])),
            "received_mean_norm": received_norm,
            "innovation_mean_norm": float(
                torch.linalg.norm(messages["innovation_mean"]).item()
            ),
            "target_mean_norm": target_norm,
            "common_shift_norm": common_shift_norms[-1],
            "received_target_cosine": direction_cosines[-1],
            "post_operator_step_norm": post_step_norms[-1],
            "target_mean_error": target_error,
            "centered_geometry_error": centered_error,
            "common_shift_spread": shift_spread,
            "pre_operator_norm_error": abs(target_norm - received_norm),
            "step_replay_error": replay_error,
            "server_state_round": int(next_state.get("round", round_index + 1)),
            "validation_loss": validation_loss,
            "validation_accuracy": validation_accuracy,
        })

    final_validation_loss, final_validation_accuracy = evaluate(
        template,
        global_vector,
        data.validation,
        batch_size=int(evaluation_cfg.get("batch_size", 256)),
        max_batches=(
            None
            if evaluation_cfg.get("max_validation_batches") is None
            else int(evaluation_cfg["max_validation_batches"])
        ),
        device=device,
    )
    if endpoint_outcomes_recorded(config):
        final_test_loss, final_test_accuracy = evaluate(
            template,
            global_vector,
            data.test,
            batch_size=int(evaluation_cfg.get("batch_size", 256)),
            max_batches=(
                None
                if evaluation_cfg.get("max_test_batches") is None
                else int(evaluation_cfg["max_test_batches"])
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
    if span <= 0.0:
        raise ValueError("At least two validation measurements are required")
    validation_loss_auc = float(np.trapezoid(losses, rounds_eval) / span)
    validation_accuracy_auc = float(np.trapezoid(accuracies, rounds_eval) / span)
    summary = {
        "dataset": dataset_name,
        "model": model_name,
        "seed": int(params.seed),
        "operator": operator,
        "scenario": params.scenario,
        "arm": params.arm,
        "alpha": alpha,
        "action_mode": action_mode,
        "rounds": int(params.rounds),
        "partition_hash": partition_hash,
        "initial_model_sha256": initial_hash,
        "final_model_sha256": _tensor_hash(global_vector),
        "total_local_steps": total_local_steps,
        "total_local_examples": total_local_examples,
        "extra_local_steps": 0,
        "extra_local_examples": 0,
        "extra_payload_bytes": 0,
        "final_validation_loss": float(final_validation_loss),
        "final_validation_accuracy": float(final_validation_accuracy),
        "validation_loss_auc": validation_loss_auc,
        "validation_accuracy_auc": validation_accuracy_auc,
        "final_test_loss": float(final_test_loss),
        "final_test_accuracy": float(final_test_accuracy),
        "test_outcomes_recorded": int(endpoint_outcomes_recorded(config)),
        "mean_common_shift_norm": float(np.mean(common_shift_norms)),
        "mean_received_target_cosine": float(np.mean(direction_cosines)),
        "mean_effective_alpha": float(np.mean(effective_alphas)),
        "mean_angular_gate": float(np.mean(angular_gates)),
        "mean_pre_operator_step_norm": float(np.mean(pre_step_norms)),
        "mean_post_operator_step_norm": float(np.mean(post_step_norms)),
        "max_target_mean_error": max_target_mean_error,
        "max_centered_geometry_error": max_centered_geometry_error,
        "max_common_shift_spread": max_common_shift_spread,
        "max_pre_operator_norm_error": max_pre_operator_norm_error,
        "max_step_replay_error": max_step_replay_error,
        "server_state_round": int(server_state.get("round", params.rounds)),
    }
    return summary, trace
