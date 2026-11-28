from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import torch

from .experiment import (
    CifarData,
    configure_determinism,
    evaluate,
    flatten_parameters,
    seed_everything,
)
from .horizon_branches import _apply_stack, _local_messages
from .model import make_cifar_model
from .phase_performance import _tensor_hash
from .tinyvgg import make_tiny_vgg


@dataclass(frozen=True)
class StalenessWeightParams:
    scenario: str
    seed: int
    dirichlet_alpha: float
    learning_rate: float
    local_epochs: int
    client_fraction: float
    delay: int
    rounds: int
    operator: str
    theta: float


def staleness_adjusted_weights(
    base_weights: torch.Tensor,
    delays: list[int],
    theta: float,
    *,
    eps: float,
) -> torch.Tensor:
    if base_weights.ndim != 2 or base_weights.shape[1] != 1:
        raise ValueError("base_weights must have shape [clients, 1]")
    if len(delays) != len(base_weights):
        raise ValueError("delays and base_weights have different lengths")
    if not np.isfinite(float(theta)):
        raise ValueError("theta must be finite")
    if float(theta) == 0.0:
        return base_weights.clone()
    delay_tensor = torch.as_tensor(
        delays, dtype=base_weights.dtype, device=base_weights.device
    ).view(-1, 1)
    adjusted = base_weights * torch.exp(-float(theta) * delay_tensor)
    total = adjusted.sum()
    if not torch.isfinite(total) or float(total.item()) <= float(eps):
        raise ValueError("staleness attenuation removed all aggregation weight")
    return adjusted / total


def endpoint_outcomes_recorded(config: dict[str, Any]) -> bool:
    stage = str(config.get("protocol", {}).get("stage", "")).lower()
    if stage == "smoke":
        return True
    if stage == "development":
        return False
    raise ValueError(f"Unsupported staleness-headroom stage: {stage!r}")


def run_staleness_weight_headroom_cifar(
    *,
    data: CifarData,
    partitions: list[np.ndarray],
    params: StalenessWeightParams,
    config: dict[str, Any],
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    seed_everything(params.seed)
    train_cfg = config["training"]
    evaluation_cfg = config["evaluation"]
    eps = float(config.get("eps", 1e-12))
    device = torch.device(str(train_cfg["device"]))
    configure_determinism(bool(train_cfg.get("deterministic", True)))
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(f"CUDA requested but unavailable: {device}")
    operator = str(params.operator).lower()
    if operator not in {"fedavg", "fedprox", "fedadam"}:
        raise ValueError("Unsupported federated operator")
    proximal_mu = (
        float(config.get("federated", {}).get("fedprox_mu", 0.01))
        if operator == "fedprox" else 0.0
    )
    dataset_name = str(config["dataset"].get("name", "cifar10")).lower()
    model_name = str(train_cfg.get("model", "resnet8")).lower()
    model_kwargs = {
        "num_classes": 10 if dataset_name == "cifar10" else 100,
        "width": int(train_cfg.get("width", 16)),
        "norm_groups": int(train_cfg.get("norm_groups", 8)),
    }
    if model_name in {
        "tinyvgg", "tinyvgg_gn", "tinyvgg_bn", "cifar_tinyvgg"
    }:
        template = make_tiny_vgg(
            **model_kwargs,
            normalization="batch" if model_name == "tinyvgg_bn" else "group",
        )
    else:
        template = make_cifar_model(model=model_name, **model_kwargs)
    global_vector = flatten_parameters(template)
    initial_hash = _tensor_hash(global_vector)
    history = [global_vector.clone()]
    server_state: dict[str, Any] = {}
    trace: list[dict[str, Any]] = []
    validation_points: list[tuple[int, float, float]] = []
    total_local_steps = 0
    total_local_examples = 0
    max_step_replay_error = 0.0
    max_weight_sum_error = 0.0
    max_theta0_weight_difference = 0.0
    delayed_weight_before: list[float] = []
    delayed_weight_after: list[float] = []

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
        base_weights = messages["weights"]
        adjusted_weights = staleness_adjusted_weights(
            base_weights, messages["delays"], params.theta, eps=eps
        )
        max_weight_sum_error = max(
            max_weight_sum_error,
            abs(float(adjusted_weights.sum().item()) - 1.0),
        )
        max_theta0_weight_difference = max(
            max_theta0_weight_difference,
            float(torch.max(torch.abs(adjusted_weights - base_weights)).item()),
        )
        delayed_mask = torch.as_tensor(
            [int(value) > 0 for value in messages["delays"]],
            dtype=torch.bool,
            device=base_weights.device,
        ).view(-1, 1)
        before = float(base_weights[delayed_mask].sum().item())
        after = float(adjusted_weights[delayed_mask].sum().item())
        delayed_weight_before.append(before)
        delayed_weight_after.append(after)
        next_vector, next_state, step = _apply_stack(
            global_vector=global_vector,
            stack=messages["received_stack"],
            weights=adjusted_weights,
            operator=operator,
            pre_state=server_state,
            server_cfg=config.get("server_optimizer", {}),
            eps=eps,
        )
        replay_error = float(
            torch.linalg.norm(next_vector - (global_vector + step)).item()
        )
        max_step_replay_error = max(max_step_replay_error, replay_error)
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
            "theta": float(params.theta),
            "round": round_index,
            "communication_round": round_index + 1,
            "schedule_hash": messages["schedule_hash"],
            "delayed_clients": int(sum(int(value) > 0 for value in messages["delays"])),
            "base_delayed_weight": before,
            "adjusted_delayed_weight": after,
            "step_norm": float(torch.linalg.norm(step).item()),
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
    validation_loss_auc = float(np.trapezoid(losses, rounds_eval) / span)
    validation_accuracy_auc = float(np.trapezoid(accuracies, rounds_eval) / span)
    summary = {
        "dataset": dataset_name,
        "model": model_name,
        "seed": int(params.seed),
        "operator": operator,
        "scenario": params.scenario,
        "theta": float(params.theta),
        "rounds": int(params.rounds),
        "initial_model_sha256": initial_hash,
        "final_model_sha256": _tensor_hash(global_vector),
        "total_local_steps": total_local_steps,
        "total_local_examples": total_local_examples,
        "mean_base_delayed_weight": float(np.mean(delayed_weight_before)),
        "mean_adjusted_delayed_weight": float(np.mean(delayed_weight_after)),
        "final_validation_loss": float(final_validation_loss),
        "final_validation_accuracy": float(final_validation_accuracy),
        "validation_loss_auc": validation_loss_auc,
        "validation_accuracy_auc": validation_accuracy_auc,
        "final_test_loss": float(final_test_loss),
        "final_test_accuracy": float(final_test_accuracy),
        "test_outcomes_recorded": int(endpoint_outcomes_recorded(config)),
        "max_step_replay_error": max_step_replay_error,
        "max_weight_sum_error": max_weight_sum_error,
        "max_theta0_weight_difference": max_theta0_weight_difference,
    }
    return summary, trace
