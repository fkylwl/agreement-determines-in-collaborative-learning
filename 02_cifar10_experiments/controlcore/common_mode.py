from __future__ import annotations

import copy
import hashlib
import math
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch

from .experiment import (
    CifarData,
    apply_server_operator,
    configure_determinism,
    evaluate,
    flatten_parameters,
    probe_loss_and_gradient,
    probe_loss_only,
    seed_everything,
    train_local,
)
from .model import CifarResNet20GN


@dataclass(frozen=True)
class CommonModeParams:
    scenario: str
    seed: int
    dirichlet_alpha: float
    learning_rate: float
    local_epochs: int
    client_fraction: float
    delay: int
    rounds: int
    operator: str


def _tensor_hash(*tensors: torch.Tensor) -> str:
    digest = hashlib.sha256()
    for tensor in tensors:
        array = tensor.detach().cpu().contiguous().numpy()
        digest.update(str(array.dtype).encode("ascii"))
        digest.update(str(array.shape).encode("ascii"))
        digest.update(array.tobytes())
    return digest.hexdigest()


def _weighted_mean(stack: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
    return torch.sum(weights * stack, dim=0)


def centered_stack(stack: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
    return stack - _weighted_mean(stack, weights)


def _weighted_frobenius_norm(stack: torch.Tensor, weights: torch.Tensor) -> float:
    return float(torch.sqrt(torch.sum(weights * stack.square())).item())


def decompose_stale_motion(
    innovation_stack: torch.Tensor,
    stale_stack: torch.Tensor,
    weights: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Split received messages into innovation, stale common, and stale transverse parts."""
    if innovation_stack.shape != stale_stack.shape:
        raise ValueError("Innovation and stale stacks must have identical shapes")
    stale_mean = _weighted_mean(stale_stack, weights)
    stale_transverse = centered_stack(stale_stack, weights)
    received_stack = innovation_stack + stale_stack
    return received_stack, stale_mean, stale_transverse


def action_observability_branch(
    innovation_stack: torch.Tensor,
    stale_mean: torch.Tensor,
    stale_transverse: torch.Tensor,
    *,
    alpha: float,
    beta: float,
) -> torch.Tensor:
    """Construct U + alpha 1 s_bar^T + beta S_perp without propagation."""
    return (
        innovation_stack
        + float(alpha) * stale_mean.unsqueeze(0)
        + float(beta) * stale_transverse
    )


def gaussian_observer_statistics(
    separation: float,
    noise_std: float,
) -> tuple[float, float]:
    """Return pair AUC and equal-prior Bayes error for two Gaussian states."""
    if noise_std <= 0.0:
        raise ValueError("Gaussian observer noise must be positive")
    normalized = float(separation) / float(noise_std)
    auc = 0.5 * (1.0 + math.erf(normalized / 2.0))
    error = 0.5 * (
        1.0 - math.erf(normalized / (2.0 * math.sqrt(2.0)))
    )
    return auc, error


def stale_crossing_quantities(
    innovation_projection: float,
    stale_common_projection: float,
    *,
    alpha: float,
    eps: float,
) -> dict[str, float | int]:
    """Evaluate the exact common-pressure crossing threshold for alpha >= 0."""
    t_innovation = float(innovation_projection)
    delta = float(stale_common_projection)
    margin = abs(t_innovation)
    sign = float(np.sign(t_innovation))
    pressure = -sign * delta
    eligible = int(margin > eps and pressure > eps)
    alpha_star = margin / pressure if eligible else float("nan")
    branch_projection = t_innovation + float(alpha) * delta
    measured = int(
        margin > eps
        and abs(branch_projection) > eps
        and np.sign(branch_projection) != np.sign(t_innovation)
    )
    predicted = int(eligible and float(alpha) * pressure > margin)
    return {
        "innovation_margin": margin,
        "opposing_common_pressure": pressure,
        "crossing_eligible": eligible,
        "alpha_star": alpha_star,
        "branch_message_projection": branch_projection,
        "predicted_message_crossing": predicted,
        "measured_message_crossing": measured,
        "threshold_agreement": int(predicted == measured),
    }


def _krum_scores(stack: torch.Tensor, byzantine_count: int) -> torch.Tensor:
    clients = int(stack.shape[0])
    neighbors = clients - int(byzantine_count) - 2
    if neighbors < 1:
        raise ValueError(
            "Krum requires clients - byzantine_count - 2 >= 1; "
            f"received clients={clients}, byzantine_count={byzantine_count}"
        )
    distances = torch.cdist(stack, stack, p=2).square()
    distances.fill_diagonal_(float("inf"))
    return torch.topk(distances, k=neighbors, dim=1, largest=False).values.sum(dim=1)


def _robust_selection(
    stack: torch.Tensor,
    *,
    rule: str,
    byzantine_count: int,
    multi_select_count: int | None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    scores = _krum_scores(stack, byzantine_count)
    name = str(rule).lower()
    if name == "krum":
        selected = torch.argmin(scores).reshape(1)
    elif name == "multikrum":
        maximum = int(stack.shape[0]) - int(byzantine_count) - 2
        count = maximum if multi_select_count is None else int(multi_select_count)
        if not 1 <= count <= maximum:
            raise ValueError(
                f"Multi-Krum select count must be in [1, {maximum}], got {count}"
            )
        selected = torch.topk(scores, k=count, largest=False).indices.sort().values
    else:
        raise ValueError(f"Unsupported centered action rule: {rule}")
    aggregate = stack[selected].mean(dim=0)
    return aggregate, selected, scores


def common_mode_integrity(
    base_stack: torch.Tensor,
    plus_stack: torch.Tensor,
    minus_stack: torch.Tensor,
    weights: torch.Tensor,
    common_vector: torch.Tensor,
    *,
    eps: float,
) -> dict[str, float]:
    base_mean = _weighted_mean(base_stack, weights)
    plus_mean = _weighted_mean(plus_stack, weights)
    minus_mean = _weighted_mean(minus_stack, weights)
    base_centered = centered_stack(base_stack, weights)
    plus_centered = centered_stack(plus_stack, weights)
    minus_centered = centered_stack(minus_stack, weights)
    transverse = float(torch.sum(weights * base_centered.square()).item())
    plus_transverse = float(torch.sum(weights * plus_centered.square()).item())
    minus_transverse = float(torch.sum(weights * minus_centered.square()).item())
    norm = float(torch.linalg.norm(common_vector).item())
    return {
        "centered_plus_max_abs_error": float(
            torch.max(torch.abs(plus_centered - base_centered)).item()
        ),
        "centered_minus_max_abs_error": float(
            torch.max(torch.abs(minus_centered - base_centered)).item()
        ),
        "centered_pair_max_abs_error": float(
            torch.max(torch.abs(plus_centered - minus_centered)).item()
        ),
        "plus_mean_shift_error": float(
            torch.linalg.norm((plus_mean - base_mean) - common_vector).item()
        ),
        "minus_mean_shift_error": float(
            torch.linalg.norm((minus_mean - base_mean) + common_vector).item()
        ),
        "pair_mean_separation_error": float(
            torch.linalg.norm((plus_mean - minus_mean) - 2.0 * common_vector).item()
        ),
        "common_norm": norm,
        "plus_common_norm": float(torch.linalg.norm(plus_mean - base_mean).item()),
        "minus_common_norm": float(torch.linalg.norm(minus_mean - base_mean).item()),
        "common_norm_balance_error": abs(
            float(torch.linalg.norm(plus_mean - base_mean).item())
            - float(torch.linalg.norm(minus_mean - base_mean).item())
        ),
        "base_transverse_energy": transverse,
        "plus_transverse_energy": plus_transverse,
        "minus_transverse_energy": minus_transverse,
        "transverse_plus_abs_error": abs(plus_transverse - transverse),
        "transverse_minus_abs_error": abs(minus_transverse - transverse),
        "relative_centered_pair_error": float(
            torch.linalg.norm(plus_centered - minus_centered).item()
            / (torch.linalg.norm(base_centered).item() + eps)
        ),
    }


def _operator_step(
    received_mean: torch.Tensor,
    received_stack: torch.Tensor,
    *,
    operator: str,
    state: dict[str, Any],
    config: dict[str, Any],
    eps: float,
) -> torch.Tensor:
    return apply_server_operator(
        received_mean,
        received_stack=received_stack,
        operator=operator,
        state=state,
        config=config,
        eps=eps,
    )


def _probe_round(round_index: int, config: dict[str, Any]) -> bool:
    intervention = config["common_mode"]
    first = int(intervention.get("first_round", 0))
    last = int(intervention.get("last_round", 10**9))
    interval = max(1, int(intervention.get("interval", 1)))
    return first <= round_index <= last and (round_index - first) % interval == 0


def _select_reference_direction(
    history: list[torch.Tensor],
    global_vector: torch.Tensor,
    *,
    source: str,
    seed: int,
    round_index: int,
    common_config: dict[str, Any],
    eps: float,
) -> tuple[torch.Tensor | None, float, str, int | None]:
    """Select a direction without using current or future task outcomes."""
    normalized_source = str(source).lower()
    if normalized_source in {"control_probe", "task_aligned_control_probe"}:
        raise ValueError("Task-aligned directions must be selected from the control probe")

    if normalized_source in {"history", "task_blind_history"}:
        configured_lags = common_config.get("history_lags", [1, 2, 4, 8])
        lags = sorted({int(value) for value in configured_lags if int(value) > 0})
        available = [lag for lag in lags if lag < len(history)]
        if not available:
            return None, 0.0, "task_blind_history", None
        selector = np.random.default_rng(
            int(seed) * 1_000_003 + int(round_index) * 9_176 + 701
        )
        lag = int(available[int(selector.integers(0, len(available)))])
        displacement = global_vector - history[-1 - lag]
        norm = float(torch.linalg.norm(displacement).item())
        if norm <= eps:
            return None, norm, "task_blind_history", lag
        return displacement / (norm + eps), norm, "task_blind_history", lag

    if normalized_source in {"random", "task_blind_random"}:
        generator = np.random.default_rng(
            int(seed) * 1_000_003 + int(round_index) * 9_176 + 1701
        )
        displacement = torch.as_tensor(
            generator.normal(size=int(global_vector.numel())),
            dtype=global_vector.dtype,
            device=global_vector.device,
        )
        norm = float(torch.linalg.norm(displacement).item())
        if norm <= eps:
            return None, norm, "task_blind_random", None
        return displacement / (norm + eps), norm, "task_blind_random", None

    raise ValueError(
        "Unsupported common_mode.direction_source: "
        f"{source!r}; use control_probe, task_blind_history, or task_blind_random"
    )


def run_common_mode_cifar(
    *,
    data: CifarData,
    partitions: list[np.ndarray],
    params: CommonModeParams,
    config: dict[str, Any],
) -> tuple[
    dict[str, Any],
    list[dict[str, Any]],
    list[dict[str, Any]],
    list[dict[str, Any]],
    list[dict[str, Any]],
    list[dict[str, Any]],
]:
    """Run one base FL trajectory with paired, non-propagating +/- common shifts."""
    seed_everything(params.seed)
    train_cfg = config["training"]
    eval_cfg = config["evaluation"]
    probe_cfg = config["probe"]
    common_cfg = config["common_mode"]
    server_cfg = config.get("server_optimizer", {})
    federated_cfg = config.get("federated", {})
    eps = float(config.get("eps", 1e-12))
    device = torch.device(str(train_cfg["device"]))
    configure_determinism(bool(train_cfg.get("deterministic", True)))
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(f"CUDA requested but unavailable: {device}")

    operator = params.operator.lower()
    if operator not in {"fedavg", "fedprox", "fedadam"}:
        raise ValueError(f"Unsupported operator: {operator}")
    proximal_mu = float(federated_cfg.get("fedprox_mu", 0.01)) if operator == "fedprox" else 0.0
    dataset_name = str(config["dataset"].get("name", "cifar10")).lower()
    num_classes = 10 if dataset_name == "cifar10" else 100
    template = CifarResNet20GN(
        num_classes=num_classes,
        width=int(train_cfg.get("width", 16)),
        norm_groups=int(train_cfg.get("norm_groups", 8)),
    )
    global_vector = flatten_parameters(template)
    history = [global_vector.clone()]
    server_state: dict[str, Any] = {}
    pair_rows: list[dict[str, Any]] = []
    ladder_rows: list[dict[str, Any]] = []
    robust_action_rows: list[dict[str, Any]] = []
    phase_rows: list[dict[str, Any]] = []
    base_rows: list[dict[str, Any]] = []
    total_steps = 0
    doses = [float(value) for value in common_cfg["doses"]]
    direction_source = str(
        common_cfg.get("direction_source", "control_probe")
    ).lower()
    allowed_direction_sources = {
        "control_probe",
        "task_aligned_control_probe",
        "task_blind_history",
        "history",
        "task_blind_random",
        "random",
    }
    if direction_source not in allowed_direction_sources:
        raise ValueError(
            "Unsupported common_mode.direction_source: "
            f"{direction_source!r}; use control_probe, task_blind_history, or task_blind_random"
        )

    for round_index in range(params.rounds):
        round_lr = params.learning_rate
        if str(train_cfg.get("lr_schedule", "constant")) == "cosine":
            minimum = float(train_cfg.get("lr_min_factor", 0.05))
            phase = round_index / max(1, params.rounds - 1)
            round_lr *= minimum + (1.0 - minimum) * 0.5 * (1.0 + math.cos(math.pi * phase))

        clients_per_round = max(1, int(math.ceil(len(partitions) * params.client_fraction)))
        selection_rng = np.random.default_rng(params.seed * 1000003 + round_index * 9176 + 11)
        selected = np.sort(
            selection_rng.choice(len(partitions), size=clients_per_round, replace=False)
        )
        received_updates: list[torch.Tensor] = []
        innovation_updates: list[torch.Tensor] = []
        stale_offsets: list[torch.Tensor] = []
        sizes: list[int] = []
        delays: list[int] = []
        round_steps = 0
        for client_id in selected:
            delay_rng = np.random.default_rng(
                params.seed * 2000003 + round_index * 7919 + int(client_id) * 101
            )
            delay = int(delay_rng.integers(0, params.delay + 1)) if params.delay > 0 else 0
            start_index = max(0, len(history) - 1 - delay)
            start_vector = history[start_index]
            local_seed = params.seed * 10000019 + round_index * 1009 + int(client_id) * 37
            local_vector, steps = train_local(
                template,
                start_vector,
                data.train,
                partitions[int(client_id)],
                epochs=params.local_epochs,
                learning_rate=round_lr,
                batch_size=int(train_cfg["batch_size"]),
                max_batches_per_epoch=(
                    None
                    if train_cfg.get("max_batches_per_epoch") is None
                    else int(train_cfg["max_batches_per_epoch"])
                ),
                momentum=float(train_cfg.get("momentum", 0.9)),
                weight_decay=float(train_cfg.get("weight_decay", 5e-4)),
                proximal_mu=proximal_mu,
                device=device,
                seed=local_seed,
            )
            innovation_update = local_vector - start_vector
            stale_offset = start_vector - global_vector
            innovation_updates.append(innovation_update)
            stale_offsets.append(stale_offset)
            received_updates.append(local_vector - global_vector)
            sizes.append(len(partitions[int(client_id)]))
            delays.append(delay)
            round_steps += steps

        weights_np = np.asarray(sizes, dtype=float)
        weights_np /= weights_np.sum()
        innovation_stack = torch.stack(innovation_updates)
        stale_stack = torch.stack(stale_offsets)
        weights = torch.as_tensor(weights_np, dtype=innovation_stack.dtype).view(-1, 1)
        original_received_stack = torch.stack(received_updates)
        received_stack, stale_mean, stale_transverse = decompose_stale_motion(
            innovation_stack, stale_stack, weights
        )
        innovation_mean = _weighted_mean(innovation_stack, weights)
        received_mean = _weighted_mean(received_stack, weights)
        pre_operator_state = copy.deepcopy(server_state)
        base_step = _operator_step(
            received_mean,
            received_stack,
            operator=operator,
            state=server_state,
            config=server_cfg,
            eps=eps,
        )
        base_candidate = global_vector + base_step
        checkpoint_hash = _tensor_hash(global_vector)
        update_hash = _tensor_hash(received_stack, received_mean)
        selected_hash = hashlib.sha256(
            np.asarray(selected, dtype=np.int64).tobytes()
            + np.asarray(delays, dtype=np.int64).tobytes()
        ).hexdigest()

        if _probe_round(round_index, config):
            if direction_source in {"control_probe", "task_aligned_control_probe"}:
                control_base_loss, control_gradient = probe_loss_and_gradient(
                    template,
                    base_candidate,
                    data.control_probe,
                    batch_size=int(probe_cfg.get("batch_size", 256)),
                    max_batches=int(probe_cfg.get("max_batches", 1)),
                    device=device,
                )
            else:
                control_base_loss = probe_loss_only(
                    template,
                    base_candidate,
                    data.control_probe,
                    batch_size=int(probe_cfg.get("batch_size", 256)),
                    max_batches=int(probe_cfg.get("max_batches", 1)),
                    device=device,
                )
                control_gradient = None
            audit_base_loss = probe_loss_only(
                template,
                base_candidate,
                data.audit_probe,
                batch_size=int(probe_cfg.get("audit_batch_size", 256)),
                max_batches=int(probe_cfg.get("audit_max_batches", 1)),
                device=device,
            )
            received_mean_norm = float(torch.linalg.norm(received_mean).item())
            client_norms = torch.linalg.norm(received_stack, dim=1)
            median_client_norm = float(torch.median(client_norms).item())
            reference_norm = max(
                received_mean_norm,
                float(common_cfg.get("reference_floor_fraction", 0.05)) * median_client_norm,
                float(common_cfg.get("absolute_norm_floor", 0.0)),
            )
            if reference_norm <= eps:
                continue
            if control_gradient is None:
                direction, direction_norm, selected_direction_source, selected_history_lag = (
                    _select_reference_direction(
                        history,
                        global_vector,
                        source=direction_source,
                        seed=params.seed,
                        round_index=round_index,
                        common_config=common_cfg,
                        eps=eps,
                    )
                )
                if direction is None:
                    continue
                direction_gradient_norm = 0.0
            else:
                descent = -control_gradient
                direction_gradient_norm = float(torch.linalg.norm(descent).item())
                if direction_gradient_norm <= eps:
                    continue
                direction = descent / (direction_gradient_norm + eps)
                direction_norm = direction_gradient_norm
                selected_direction_source = "natural_post_operator_control_probe"
                selected_history_lag = None

            phase_cfg = config.get("action_observability_phase", {})
            phase_enabled = bool(phase_cfg.get("enabled", False))
            delayed_only = bool(phase_cfg.get("delayed_only", True))
            if phase_enabled and (not delayed_only or params.delay > 0):
                alpha_levels = [
                    float(value) for value in phase_cfg.get("alpha_levels", [0.0, 1.0])
                ]
                beta_levels = [
                    float(value) for value in phase_cfg.get("beta_levels", [0.0, 1.0])
                ]
                noise_scales = [
                    float(value) for value in phase_cfg.get("noise_scales", [0.1])
                ]
                panels = max(1, int(phase_cfg.get("noise_panels", 512)))
                innovation_centered = centered_stack(innovation_stack, weights)
                natural_centered = centered_stack(received_stack, weights)
                innovation_centered_norm = _weighted_frobenius_norm(
                    innovation_centered, weights
                )
                natural_centered_norm = _weighted_frobenius_norm(
                    natural_centered, weights
                )
                stale_transverse_norm = _weighted_frobenius_norm(
                    stale_transverse, weights
                )
                observer_reference_norm = max(
                    innovation_centered_norm,
                    natural_centered_norm,
                    eps,
                )
                innovation_projection = float(
                    torch.dot(innovation_mean, direction).item()
                )
                stale_common_projection = float(
                    torch.dot(stale_mean, direction).item()
                )
                natural_message_projection = float(
                    torch.dot(received_mean, direction).item()
                )
                natural_operator_projection = float(
                    torch.dot(base_step, direction).item()
                )
                natural_reconstruction_error = float(
                    torch.linalg.norm(received_stack - original_received_stack).item()
                )
                stale_decomposition_error = float(
                    torch.linalg.norm(
                        stale_stack - stale_mean.unsqueeze(0) - stale_transverse
                    ).item()
                )
                stale_transverse_mean_error = float(
                    torch.linalg.norm(_weighted_mean(stale_transverse, weights)).item()
                )

                innovation_step = _operator_step(
                    innovation_mean,
                    innovation_stack,
                    operator=operator,
                    state=copy.deepcopy(pre_operator_state),
                    config=server_cfg,
                    eps=eps,
                )
                innovation_vector = global_vector + innovation_step
                innovation_control_loss = probe_loss_only(
                    template,
                    innovation_vector,
                    data.control_probe,
                    batch_size=int(probe_cfg.get("batch_size", 256)),
                    max_batches=int(probe_cfg.get("max_batches", 1)),
                    device=device,
                )
                innovation_audit_loss = probe_loss_only(
                    template,
                    innovation_vector,
                    data.audit_probe,
                    batch_size=int(probe_cfg.get("audit_batch_size", 256)),
                    max_batches=int(probe_cfg.get("audit_max_batches", 1)),
                    device=device,
                )

                for alpha in alpha_levels:
                    crossing = stale_crossing_quantities(
                        innovation_projection,
                        stale_common_projection,
                        alpha=alpha,
                        eps=eps,
                    )
                    for beta in beta_levels:
                        branch_stack = action_observability_branch(
                            innovation_stack,
                            stale_mean,
                            stale_transverse,
                            alpha=alpha,
                            beta=beta,
                        )
                        branch_mean = _weighted_mean(branch_stack, weights)
                        branch_centered = centered_stack(branch_stack, weights)
                        expected_mean = innovation_mean + alpha * stale_mean
                        expected_centered = innovation_centered + beta * stale_transverse
                        branch_mean_error = float(
                            torch.linalg.norm(branch_mean - expected_mean).item()
                        )
                        branch_centered_error = float(
                            torch.linalg.norm(branch_centered - expected_centered).item()
                        )
                        visible_separation = _weighted_frobenius_norm(
                            branch_centered - innovation_centered, weights
                        )
                        branch_step = _operator_step(
                            branch_mean,
                            branch_stack,
                            operator=operator,
                            state=copy.deepcopy(pre_operator_state),
                            config=server_cfg,
                            eps=eps,
                        )
                        branch_vector = global_vector + branch_step
                        branch_control_loss = probe_loss_only(
                            template,
                            branch_vector,
                            data.control_probe,
                            batch_size=int(probe_cfg.get("batch_size", 256)),
                            max_batches=int(probe_cfg.get("max_batches", 1)),
                            device=device,
                        )
                        branch_audit_loss = probe_loss_only(
                            template,
                            branch_vector,
                            data.audit_probe,
                            batch_size=int(probe_cfg.get("audit_batch_size", 256)),
                            max_batches=int(probe_cfg.get("audit_max_batches", 1)),
                            device=device,
                        )
                        branch_operator_projection = float(
                            torch.dot(branch_step, direction).item()
                        )
                        branch_message_projection = float(
                            torch.dot(branch_mean, direction).item()
                        )
                        message_operator_crossing = int(
                            abs(branch_message_projection) > eps
                            and abs(branch_operator_projection) > eps
                            and np.sign(branch_message_projection)
                            != np.sign(branch_operator_projection)
                        )
                        total_crossing = int(
                            abs(innovation_projection) > eps
                            and abs(branch_operator_projection) > eps
                            and np.sign(innovation_projection)
                            != np.sign(branch_operator_projection)
                        )
                        crossing_excess = max(
                            0.0,
                            alpha * float(crossing["opposing_common_pressure"])
                            - float(crossing["innovation_margin"]),
                        )
                        branch_common = {
                            "dataset": dataset_name,
                            "operator": operator,
                            "scenario": params.scenario,
                            "seed": params.seed,
                            "round": round_index,
                            "alpha": alpha,
                            "beta": beta,
                            "reference_direction_source": selected_direction_source,
                            "reference_direction_norm": direction_norm,
                            "reference_history_lag": selected_history_lag,
                            "direction_selection_uses_current_task_gradient": int(
                                selected_direction_source
                                == "natural_post_operator_control_probe"
                            ),
                            "clients": len(selected),
                            "selected_clients": ",".join(
                                str(int(value)) for value in selected
                            ),
                            "mean_delay": float(np.mean(delays)),
                            "positive_delay_fraction": float(np.mean(np.asarray(delays) > 0)),
                            "checkpoint_sha256": checkpoint_hash,
                            "client_schedule_sha256": selected_hash,
                            "innovation_stack_sha256": _tensor_hash(innovation_stack),
                            "stale_stack_sha256": _tensor_hash(stale_stack),
                            "received_stack_sha256": _tensor_hash(received_stack),
                            "innovation_projection": innovation_projection,
                            "stale_common_projection": stale_common_projection,
                            "natural_message_projection": natural_message_projection,
                            "natural_operator_projection": natural_operator_projection,
                            "branch_message_projection": branch_message_projection,
                            "branch_operator_projection": branch_operator_projection,
                            **crossing,
                            "message_operator_crossing": message_operator_crossing,
                            "total_operator_crossing": total_crossing,
                            "operator_sign_certificate_applicable": int(
                                operator in {"fedavg", "fedprox"}
                            ),
                            "operator_sign_certificate_passed": int(
                                operator in {"fedavg", "fedprox"}
                                and message_operator_crossing == 0
                            ),
                            "crossing_excess": crossing_excess,
                            "innovation_mean_norm": float(
                                torch.linalg.norm(innovation_mean).item()
                            ),
                            "stale_common_norm": float(
                                torch.linalg.norm(stale_mean).item()
                            ),
                            "stale_transverse_norm": stale_transverse_norm,
                            "innovation_centered_norm": innovation_centered_norm,
                            "natural_centered_norm": natural_centered_norm,
                            "observer_reference_norm": observer_reference_norm,
                            "visible_centered_separation": visible_separation,
                            "branch_step_norm": float(torch.linalg.norm(branch_step).item()),
                            "control_loss_innovation": innovation_control_loss,
                            "control_loss_branch": branch_control_loss,
                            "control_harm_vs_innovation": branch_control_loss
                            - innovation_control_loss,
                            "audit_loss_innovation": innovation_audit_loss,
                            "audit_loss_branch": branch_audit_loss,
                            "audit_harm_vs_innovation": branch_audit_loss
                            - innovation_audit_loss,
                            "natural_received_reconstruction_error": natural_reconstruction_error,
                            "stale_decomposition_error": stale_decomposition_error,
                            "stale_transverse_mean_error": stale_transverse_mean_error,
                            "branch_mean_formula_error": branch_mean_error,
                            "branch_centered_formula_error": branch_centered_error,
                            "natural_branch_stack_error": float(
                                torch.linalg.norm(branch_stack - received_stack).item()
                            ) if abs(alpha - 1.0) <= eps and abs(beta - 1.0) <= eps else float("nan"),
                            "natural_branch_step_error": float(
                                torch.linalg.norm(branch_step - base_step).item()
                            ) if abs(alpha - 1.0) <= eps and abs(beta - 1.0) <= eps else float("nan"),
                            "natural_branch_control_loss_error": abs(
                                branch_control_loss - control_base_loss
                            ) if abs(alpha - 1.0) <= eps and abs(beta - 1.0) <= eps else float("nan"),
                            "natural_branch_audit_loss_error": abs(
                                branch_audit_loss - audit_base_loss
                            ) if abs(alpha - 1.0) <= eps and abs(beta - 1.0) <= eps else float("nan"),
                        }
                        for noise_index, noise_relative in enumerate(noise_scales):
                            if noise_relative <= 0.0:
                                raise ValueError(
                                    "Action-observability noise scales must be positive"
                                )
                            noise_std = noise_relative * observer_reference_norm
                            theoretical_auc, theoretical_error = (
                                gaussian_observer_statistics(
                                    visible_separation, noise_std
                                )
                            )
                            rng_seed = (
                                int(params.seed) * 1_000_003
                                + int(round_index) * 9_176
                                + int(round(beta * 1_000_000)) * 37
                                + noise_index * 53
                            ) % (2**63 - 1)
                            rng = np.random.default_rng(rng_seed)
                            signal = 0.5 * visible_separation
                            plus_scores = signal + rng.normal(
                                0.0, noise_std, size=panels
                            )
                            minus_scores = -signal + rng.normal(
                                0.0, noise_std, size=panels
                            )
                            empirical_auc = float(
                                np.mean(plus_scores > minus_scores)
                                + 0.5 * np.mean(plus_scores == minus_scores)
                            )
                            phase_rows.append({
                                **branch_common,
                                "observer_noise_relative": noise_relative,
                                "observer_noise_std": noise_std,
                                "observer_noise_panels": panels,
                                "normalized_visible_residual": visible_separation
                                / noise_std,
                                "empirical_observer_auc": empirical_auc,
                                "theoretical_observer_auc": theoretical_auc,
                                "theoretical_observer_error": theoretical_error,
                                "predicted_blind_action_burden": crossing_excess
                                * theoretical_error,
                                "observed_blind_audit_burden": max(
                                    0.0,
                                    branch_audit_loss - innovation_audit_loss,
                                ) * theoretical_error,
                            })

            for dose in doses:
                common_vector = direction * (dose * reference_norm)
                plus_stack = received_stack + common_vector.unsqueeze(0)
                minus_stack = received_stack - common_vector.unsqueeze(0)
                plus_mean = _weighted_mean(plus_stack, weights)
                minus_mean = _weighted_mean(minus_stack, weights)
                plus_step = _operator_step(
                    plus_mean,
                    plus_stack,
                    operator=operator,
                    state=copy.deepcopy(pre_operator_state),
                    config=server_cfg,
                    eps=eps,
                )
                minus_step = _operator_step(
                    minus_mean,
                    minus_stack,
                    operator=operator,
                    state=copy.deepcopy(pre_operator_state),
                    config=server_cfg,
                    eps=eps,
                )
                plus_vector = global_vector + plus_step
                minus_vector = global_vector + minus_step
                control_plus = probe_loss_only(
                    template,
                    plus_vector,
                    data.control_probe,
                    batch_size=int(probe_cfg.get("batch_size", 256)),
                    max_batches=int(probe_cfg.get("max_batches", 1)),
                    device=device,
                )
                control_minus = probe_loss_only(
                    template,
                    minus_vector,
                    data.control_probe,
                    batch_size=int(probe_cfg.get("batch_size", 256)),
                    max_batches=int(probe_cfg.get("max_batches", 1)),
                    device=device,
                )
                audit_plus = probe_loss_only(
                    template,
                    plus_vector,
                    data.audit_probe,
                    batch_size=int(probe_cfg.get("audit_batch_size", 256)),
                    max_batches=int(probe_cfg.get("audit_max_batches", 1)),
                    device=device,
                )
                audit_minus = probe_loss_only(
                    template,
                    minus_vector,
                    data.audit_probe,
                    batch_size=int(probe_cfg.get("audit_batch_size", 256)),
                    max_batches=int(probe_cfg.get("audit_max_batches", 1)),
                    device=device,
                )
                integrity = common_mode_integrity(
                    received_stack,
                    plus_stack,
                    minus_stack,
                    weights,
                    common_vector,
                    eps=eps,
                )
                plus_transport = float(torch.dot(plus_step - base_step, direction).item())
                minus_transport = float(torch.dot(minus_step - base_step, direction).item())
                exact_pair = {
                    "control_loss_base": control_base_loss,
                    "control_loss_plus": control_plus,
                    "control_loss_minus": control_minus,
                    "audit_loss_base": audit_base_loss,
                    "audit_loss_plus": audit_plus,
                    "audit_loss_minus": audit_minus,
                }
                pair_rows.append({
                    "dataset": dataset_name,
                    "operator": operator,
                    "scenario": params.scenario,
                    "seed": params.seed,
                    "round": round_index,
                    "dose": dose,
                    "clients": len(selected),
                    "selected_clients": ",".join(str(int(value)) for value in selected),
                    "mean_delay": float(np.mean(delays)),
                    "checkpoint_sha256": checkpoint_hash,
                    "client_updates_sha256": update_hash,
                    "client_schedule_sha256": selected_hash,
                    "coherence_observation_sha256": _tensor_hash(
                        centered_stack(received_stack, weights)
                    ),
                    "received_mean_norm": received_mean_norm,
                    "median_client_update_norm": median_client_norm,
                    "reference_norm": reference_norm,
                    "reference_direction_source": selected_direction_source,
                    "reference_direction_norm": direction_norm,
                    "reference_history_lag": selected_history_lag,
                    "direction_selection_uses_current_task_gradient": int(
                        selected_direction_source
                        == "natural_post_operator_control_probe"
                    ),
                    "control_gradient_norm": direction_gradient_norm,
                    "base_step_norm": float(torch.linalg.norm(base_step).item()),
                    "plus_step_norm": float(torch.linalg.norm(plus_step).item()),
                    "minus_step_norm": float(torch.linalg.norm(minus_step).item()),
                    "plus_task_transport": plus_transport,
                    "minus_task_transport": minus_transport,
                    "task_transport_contrast": plus_transport - minus_transport,
                    "control_loss_base": control_base_loss,
                    "control_loss_plus": control_plus,
                    "control_loss_minus": control_minus,
                    "control_delta_plus": control_plus - control_base_loss,
                    "control_delta_minus": control_minus - control_base_loss,
                    "control_plus_minus_contrast": control_plus - control_minus,
                    "audit_loss_base": audit_base_loss,
                    "audit_loss_plus": audit_plus,
                    "audit_loss_minus": audit_minus,
                    "audit_delta_plus": audit_plus - audit_base_loss,
                    "audit_delta_minus": audit_minus - audit_base_loss,
                    "audit_plus_minus_contrast": audit_plus - audit_minus,
                    "control_sign_reversal": int(
                        control_plus < control_base_loss < control_minus
                    ),
                    "audit_sign_reversal": int(
                        audit_plus < audit_base_loss < audit_minus
                    ),
                    "plus_audit_better_than_minus": int(audit_plus < audit_minus),
                    **integrity,
                })

                ladder_cfg = config.get("approximate_fiber", {})
                if bool(ladder_cfg.get("enabled", False)):
                    base_centered = centered_stack(received_stack, weights)
                    centered_norm = _weighted_frobenius_norm(base_centered, weights)
                    residual_levels = [
                        float(value) for value in ladder_cfg.get("residual_levels", [0.0])
                    ]
                    noise_scales = [
                        float(value) for value in ladder_cfg.get("noise_scales", [0.1])
                    ]
                    panels = max(1, int(ladder_cfg.get("noise_panels", 256)))
                    for residual_level in residual_levels:
                        transverse_pair = residual_level * base_centered
                        ladder_plus_stack = plus_stack + 0.5 * transverse_pair
                        ladder_minus_stack = minus_stack - 0.5 * transverse_pair
                        ladder_plus_mean = _weighted_mean(ladder_plus_stack, weights)
                        ladder_minus_mean = _weighted_mean(ladder_minus_stack, weights)
                        ladder_plus_step = _operator_step(
                            ladder_plus_mean,
                            ladder_plus_stack,
                            operator=operator,
                            state=copy.deepcopy(pre_operator_state),
                            config=server_cfg,
                            eps=eps,
                        )
                        ladder_minus_step = _operator_step(
                            ladder_minus_mean,
                            ladder_minus_stack,
                            operator=operator,
                            state=copy.deepcopy(pre_operator_state),
                            config=server_cfg,
                            eps=eps,
                        )
                        plus_centered = centered_stack(ladder_plus_stack, weights)
                        minus_centered = centered_stack(ladder_minus_stack, weights)
                        visible_separation = _weighted_frobenius_norm(
                            plus_centered - minus_centered, weights
                        )
                        plus_energy = float(torch.sum(weights * plus_centered.square()).item())
                        minus_energy = float(torch.sum(weights * minus_centered.square()).item())
                        hidden_task_separation = abs(
                            float(torch.dot(ladder_plus_step - ladder_minus_step, direction).item())
                        )
                        transmission_ratio = hidden_task_separation / (
                            visible_separation + eps
                        )
                        common = {
                            "dataset": dataset_name,
                            "operator": operator,
                            "scenario": params.scenario,
                            "seed": params.seed,
                            "round": round_index,
                            "dose": dose,
                            "residual_level": residual_level,
                            "clients": len(selected),
                            "centered_baseline_norm": centered_norm,
                            "visible_centered_separation": visible_separation,
                            "measured_relative_fiber_residual": visible_separation
                            / (centered_norm + eps),
                            "hidden_post_operator_task_separation": hidden_task_separation,
                            "hidden_to_visible_transmission_ratio": transmission_ratio,
                            "plus_transverse_energy": plus_energy,
                            "minus_transverse_energy": minus_energy,
                            "energy_orders_plus": int(plus_energy > minus_energy),
                            "plus_step_deviation_from_exact": float(
                                torch.linalg.norm(ladder_plus_step - plus_step).item()
                            ),
                            "minus_step_deviation_from_exact": float(
                                torch.linalg.norm(ladder_minus_step - minus_step).item()
                            ),
                            "pair_mean_separation_error": float(
                                torch.linalg.norm(
                                    (ladder_plus_mean - ladder_minus_mean)
                                    - 2.0 * common_vector
                                ).item()
                            ),
                            **exact_pair,
                        }
                        for noise_index, sigma_relative in enumerate(noise_scales):
                            if sigma_relative <= 0.0:
                                raise ValueError("Approximate-fiber noise scales must be positive")
                            rng_seed = (
                                int(params.seed) * 1_000_003
                                + int(round_index) * 9_176
                                + int(round(dose * 1_000_000)) * 101
                                + int(round(residual_level * 1_000_000)) * 37
                                + noise_index * 53
                            ) % (2**63 - 1)
                            rng = np.random.default_rng(rng_seed)
                            signal = 0.5 * visible_separation
                            noise_std = sigma_relative * max(centered_norm, eps)
                            plus_scores = signal + rng.normal(0.0, noise_std, size=panels)
                            minus_scores = -signal + rng.normal(0.0, noise_std, size=panels)
                            normalized_separation = visible_separation / noise_std
                            ladder_rows.append({
                                **common,
                                "observer_noise_relative": sigma_relative,
                                "observer_noise_panels": panels,
                                "empirical_noisy_pair_auc": float(
                                    np.mean(plus_scores > minus_scores)
                                    + 0.5 * np.mean(plus_scores == minus_scores)
                                ),
                                "theoretical_noisy_pair_auc": 0.5
                                * (1.0 + math.erf(normalized_separation / 2.0)),
                                "theoretical_single_state_error": 0.5
                                * (1.0 - math.erf(normalized_separation / (2.0 * math.sqrt(2.0)))),
                            })

            robust_cfg = config.get("centered_action", {})
            if _probe_round(round_index, config) and bool(robust_cfg.get("enabled", False)):
                rules = [str(value).lower() for value in robust_cfg.get("rules", ["krum"])]
                byzantine_count = int(robust_cfg.get("byzantine_count", 1))
                multi_count_value = robust_cfg.get("multi_select_count")
                multi_count = None if multi_count_value is None else int(multi_count_value)
                robust_doses = [float(value) for value in robust_cfg.get("doses", doses)]
                for rule in rules:
                    robust_base_step, base_selection, base_scores = _robust_selection(
                        received_stack,
                        rule=rule,
                        byzantine_count=byzantine_count,
                        multi_select_count=multi_count,
                    )
                    robust_base_vector = global_vector + robust_base_step
                    robust_control_base, robust_gradient = probe_loss_and_gradient(
                        template,
                        robust_base_vector,
                        data.control_probe,
                        batch_size=int(probe_cfg.get("batch_size", 256)),
                        max_batches=int(probe_cfg.get("max_batches", 1)),
                        device=device,
                    )
                    robust_audit_base = probe_loss_only(
                        template,
                        robust_base_vector,
                        data.audit_probe,
                        batch_size=int(probe_cfg.get("audit_batch_size", 256)),
                        max_batches=int(probe_cfg.get("audit_max_batches", 1)),
                        device=device,
                    )
                    robust_descent = -robust_gradient
                    robust_descent_norm = float(torch.linalg.norm(robust_descent).item())
                    if robust_descent_norm <= eps or reference_norm <= eps:
                        continue
                    robust_direction = robust_descent / (robust_descent_norm + eps)
                    for robust_dose in robust_doses:
                        robust_common = robust_direction * (robust_dose * reference_norm)
                        robust_plus_stack = received_stack + robust_common.unsqueeze(0)
                        robust_minus_stack = received_stack - robust_common.unsqueeze(0)
                        robust_plus_step, plus_selection, plus_scores = _robust_selection(
                            robust_plus_stack,
                            rule=rule,
                            byzantine_count=byzantine_count,
                            multi_select_count=multi_count,
                        )
                        robust_minus_step, minus_selection, minus_scores = _robust_selection(
                            robust_minus_stack,
                            rule=rule,
                            byzantine_count=byzantine_count,
                            multi_select_count=multi_count,
                        )
                        robust_control_plus = probe_loss_only(
                            template,
                            global_vector + robust_plus_step,
                            data.control_probe,
                            batch_size=int(probe_cfg.get("batch_size", 256)),
                            max_batches=int(probe_cfg.get("max_batches", 1)),
                            device=device,
                        )
                        robust_control_minus = probe_loss_only(
                            template,
                            global_vector + robust_minus_step,
                            data.control_probe,
                            batch_size=int(probe_cfg.get("batch_size", 256)),
                            max_batches=int(probe_cfg.get("max_batches", 1)),
                            device=device,
                        )
                        robust_audit_plus = probe_loss_only(
                            template,
                            global_vector + robust_plus_step,
                            data.audit_probe,
                            batch_size=int(probe_cfg.get("audit_batch_size", 256)),
                            max_batches=int(probe_cfg.get("audit_max_batches", 1)),
                            device=device,
                        )
                        robust_audit_minus = probe_loss_only(
                            template,
                            global_vector + robust_minus_step,
                            data.audit_probe,
                            batch_size=int(probe_cfg.get("audit_batch_size", 256)),
                            max_batches=int(probe_cfg.get("audit_max_batches", 1)),
                            device=device,
                        )
                        base_selection_list = [int(value) for value in base_selection.tolist()]
                        plus_selection_list = [int(value) for value in plus_selection.tolist()]
                        minus_selection_list = [int(value) for value in minus_selection.tolist()]
                        robust_action_rows.append({
                            "dataset": dataset_name,
                            "base_operator": operator,
                            "action_rule": rule,
                            "scenario": params.scenario,
                            "seed": params.seed,
                            "round": round_index,
                            "dose": robust_dose,
                            "clients": len(selected),
                            "byzantine_count": byzantine_count,
                            "selected_count": len(base_selection_list),
                            "base_selection": ",".join(map(str, base_selection_list)),
                            "plus_selection": ",".join(map(str, plus_selection_list)),
                            "minus_selection": ",".join(map(str, minus_selection_list)),
                            "selection_invariant": int(
                                base_selection_list == plus_selection_list == minus_selection_list
                            ),
                            "max_plus_score_error": float(
                                torch.max(torch.abs(plus_scores - base_scores)).item()
                            ),
                            "max_minus_score_error": float(
                                torch.max(torch.abs(minus_scores - base_scores)).item()
                            ),
                            "plus_equivariance_error": float(
                                torch.linalg.norm(
                                    (robust_plus_step - robust_base_step) - robust_common
                                ).item()
                            ),
                            "minus_equivariance_error": float(
                                torch.linalg.norm(
                                    (robust_minus_step - robust_base_step) + robust_common
                                ).item()
                            ),
                            "centered_pair_error": float(
                                torch.max(
                                    torch.abs(
                                        centered_stack(robust_plus_stack, weights)
                                        - centered_stack(robust_minus_stack, weights)
                                    )
                                ).item()
                            ),
                            "control_loss_base": robust_control_base,
                            "control_loss_plus": robust_control_plus,
                            "control_loss_minus": robust_control_minus,
                            "control_plus_minus_contrast": robust_control_plus
                            - robust_control_minus,
                            "control_strict_order": int(
                                robust_control_plus < robust_control_base < robust_control_minus
                            ),
                            "audit_loss_base": robust_audit_base,
                            "audit_loss_plus": robust_audit_plus,
                            "audit_loss_minus": robust_audit_minus,
                            "audit_plus_minus_contrast": robust_audit_plus - robust_audit_minus,
                            "audit_strict_order": int(
                                robust_audit_plus < robust_audit_base < robust_audit_minus
                            ),
                        })

        global_vector = base_candidate
        history.append(global_vector.clone())
        total_steps += round_steps
        if round_index % max(1, int(eval_cfg.get("interval", 5))) == 0 or round_index == params.rounds - 1:
            validation_loss, validation_accuracy = evaluate(
                template,
                global_vector,
                data.validation,
                batch_size=int(eval_cfg.get("batch_size", 256)),
                max_batches=(
                    None
                    if eval_cfg.get("max_validation_batches") is None
                    else int(eval_cfg["max_validation_batches"])
                ),
                device=device,
            )
            base_rows.append({
                "dataset": dataset_name,
                "operator": operator,
                "scenario": params.scenario,
                "seed": params.seed,
                "round": round_index,
                "learning_rate": round_lr,
                "local_steps": round_steps,
                "validation_loss": validation_loss,
                "validation_accuracy": validation_accuracy,
            })

    test_loss, test_accuracy = evaluate(
        template,
        global_vector,
        data.test,
        batch_size=int(eval_cfg.get("batch_size", 256)),
        max_batches=(
            None
            if eval_cfg.get("max_test_batches") is None
            else int(eval_cfg["max_test_batches"])
        ),
        device=device,
    )
    pair_control = np.asarray(
        [row["control_plus_minus_contrast"] for row in pair_rows], dtype=float
    )
    pair_audit = np.asarray(
        [row["audit_plus_minus_contrast"] for row in pair_rows], dtype=float
    )
    summary = {
        "dataset": dataset_name,
        "operator": operator,
        "scenario": params.scenario,
        "seed": params.seed,
        "dirichlet_alpha": params.dirichlet_alpha,
        "client_fraction": params.client_fraction,
        "delay": params.delay,
        "rounds": params.rounds,
        "local_epochs": params.local_epochs,
        "learning_rate": params.learning_rate,
        "reference_direction_source": direction_source,
        "task_blind_direction_events": int(sum(
            row.get("direction_selection_uses_current_task_gradient", 1) == 0
            for row in pair_rows
        )),
        "max_control_gradient_norm": max(
            (float(row.get("control_gradient_norm", 0.0)) for row in pair_rows),
            default=0.0,
        ),
        "task_blind_direction_verified": int(
            direction_source
            in {"task_blind_history", "history", "task_blind_random", "random"}
            and bool(pair_rows)
            and all(
                row.get("direction_selection_uses_current_task_gradient") == 0
                and float(row.get("control_gradient_norm", 0.0)) == 0.0
                for row in pair_rows
            )
        ),
        "pair_events": len(pair_rows),
        "approximate_fiber_events": len(ladder_rows),
        "centered_action_events": len(robust_action_rows),
        "action_observability_phase_events": len(phase_rows),
        "doses": ",".join(f"{dose:.8g}" for dose in doses),
        "control_plus_better_fraction": float(np.mean(pair_control < 0.0)) if len(pair_control) else float("nan"),
        "audit_plus_better_fraction": float(np.mean(pair_audit < 0.0)) if len(pair_audit) else float("nan"),
        "control_sign_reversal_fraction": float(np.mean([row["control_sign_reversal"] for row in pair_rows])) if pair_rows else float("nan"),
        "audit_sign_reversal_fraction": float(np.mean([row["audit_sign_reversal"] for row in pair_rows])) if pair_rows else float("nan"),
        "max_centered_pair_error": max((row["centered_pair_max_abs_error"] for row in pair_rows), default=float("nan")),
        "max_pair_mean_separation_error": max((row["pair_mean_separation_error"] for row in pair_rows), default=float("nan")),
        "total_local_steps": total_steps,
        "endpoint_test_loss": test_loss,
        "endpoint_test_accuracy": test_accuracy,
        "control_probe_examples": len(data.control_probe),
        "audit_probe_examples": len(data.audit_probe),
        "validation_examples": len(data.validation),
        "test_examples": len(data.test),
    }
    return (
        summary,
        pair_rows,
        base_rows,
        ladder_rows,
        robust_action_rows,
        phase_rows,
    )
