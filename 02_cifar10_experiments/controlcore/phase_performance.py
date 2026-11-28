from __future__ import annotations

import copy
import hashlib
import math
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
from torch.utils.data import Subset

from .common_mode import action_observability_branch, decompose_stale_motion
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
from .model import make_cifar_model


PHASE_PERFORMANCE_ARMS = {
    "natural_baseline",
    "probe_sham",
    "phase_geometry",
    "phase_response_safe",
}

@dataclass(frozen=True)
class PhasePerformanceParams:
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


def _weighted_frobenius(stack: torch.Tensor, weights: torch.Tensor) -> float:
    return float(torch.sqrt(torch.sum(weights * stack.square())).item())


def _operator_step(
    mean: torch.Tensor,
    stack: torch.Tensor,
    *,
    operator: str,
    state: dict[str, Any],
    config: dict[str, Any],
    eps: float,
) -> torch.Tensor:
    return apply_server_operator(
        mean,
        received_stack=stack,
        operator=operator,
        state=state,
        config=config,
        eps=eps,
    )


def phase_trigger_quantities(
    innovation_projection: float,
    stale_common_projection: float,
    innovation_norm: float,
    *,
    minimum_alignment: float,
    proposal_ratio: float,
    proposal_alpha_cap: float,
    safety_margin: float,
    alpha_floor: float,
    eps: float,
) -> dict[str, float | int]:
    if not 0.0 <= float(proposal_ratio) < 1.0:
        raise ValueError("proposal_ratio must lie in [0, 1)")
    if not 0.0 < float(proposal_alpha_cap) < 1.0:
        raise ValueError("proposal_alpha_cap must lie strictly between zero and one")
    if not 0.0 <= float(safety_margin) < 1.0:
        raise ValueError("safety_margin must lie in [0, 1)")
    if not 0.0 <= float(alpha_floor) <= float(proposal_alpha_cap):
        raise ValueError("alpha_floor must lie in [0, proposal_alpha_cap]")
    margin = abs(float(innovation_projection))
    alignment = margin / (float(innovation_norm) + eps)
    sign = float(np.sign(innovation_projection))
    pressure = -sign * float(stale_common_projection)
    ratio = pressure / (margin + eps)
    resolved = bool(margin > eps and alignment >= float(minimum_alignment))
    triggered = bool(resolved and pressure > eps and ratio > float(proposal_ratio))
    target = 1.0
    if triggered:
        crossing_safe_target = (1.0 - float(safety_margin)) * margin / pressure
        target = float(
            np.clip(
                min(float(proposal_alpha_cap), crossing_safe_target),
                float(alpha_floor),
                1.0,
            )
        )
    return {
        "innovation_margin": margin,
        "innovation_alignment": alignment,
        "opposing_common_pressure": pressure,
        "natural_pressure_ratio": ratio,
        "phase_resolved": int(resolved),
        "phase_triggered": int(triggered),
        "natural_message_crossing_predicted": int(
            resolved and pressure > margin
        ),
        "phase_alpha_target": target,
    }


def alpha_search_schedule(target: float, scales: list[float]) -> list[float]:
    return [1.0 + float(scale) * (float(target) - 1.0) for scale in scales]


def endpoint_outcomes_recorded(config: dict[str, Any]) -> bool:
    protocol = config.get("protocol", {})
    stage = str(protocol.get("stage", "")).lower()
    if stage == "development":
        if not bool(protocol.get("endpoint_outcomes_forbidden_in_release", False)):
            raise ValueError(
                "Development endpoint redaction requires "
                "protocol.endpoint_outcomes_forbidden_in_release=true"
            )
        return False
    if stage in {"smoke", "formal_holdout"}:
        return True
    raise ValueError(f"Unsupported endpoint-performance protocol stage: {stage!r}")


def _evaluation_examples(
    dataset: torch.utils.data.Dataset[Any],
    *,
    batch_size: int,
    max_batches: int | None,
) -> int:
    if max_batches is None:
        return len(dataset)
    return min(len(dataset), int(batch_size) * int(max_batches))


def _local_examples_per_client(
    examples: int,
    *,
    epochs: int,
    batch_size: int,
    max_batches_per_epoch: int | None,
) -> int:
    per_epoch = int(examples)
    if max_batches_per_epoch is not None:
        per_epoch = min(per_epoch, int(batch_size) * int(max_batches_per_epoch))
    return int(epochs) * per_epoch


def split_direction_safety_probe(
    dataset: torch.utils.data.Dataset[Any],
    *,
    direction_fraction: float,
    seed: int,
    labels: np.ndarray | None = None,
) -> tuple[Subset[Any], Subset[Any]]:
    """Create fixed, disjoint direction and safety views of the control probe."""
    if not 0.0 < float(direction_fraction) < 1.0:
        raise ValueError("probe.direction_fraction must lie strictly between zero and one")
    if len(dataset) < 2:
        raise ValueError("The control probe must contain at least two examples")
    rng = np.random.default_rng(int(seed))
    if labels is None:
        order = rng.permutation(len(dataset))
        direction_size = int(round(float(direction_fraction) * len(dataset)))
        direction_size = min(max(1, direction_size), len(dataset) - 1)
        direction_indices = np.sort(order[:direction_size]).tolist()
        safety_indices = np.sort(order[direction_size:]).tolist()
    else:
        labels = np.asarray(labels)
        if labels.ndim != 1 or len(labels) != len(dataset):
            raise ValueError("Probe labels must be one-dimensional and match the dataset")
        direction_indices = []
        safety_indices = []
        for label in np.unique(labels):
            positions = np.flatnonzero(labels == label)
            if len(positions) < 2:
                raise ValueError("Every probe class needs at least two examples")
            positions = rng.permutation(positions)
            take = int(round(float(direction_fraction) * len(positions)))
            take = min(max(1, take), len(positions) - 1)
            direction_indices.extend(int(value) for value in positions[:take])
            safety_indices.extend(int(value) for value in positions[take:])
        direction_indices.sort()
        safety_indices.sort()
    return Subset(dataset, direction_indices), Subset(dataset, safety_indices)


def crossing_recovery_summary(trace: list[dict[str, Any]]) -> dict[str, float | int]:
    validation = [
        (int(row["round"]), float(row["validation_accuracy"]))
        for row in trace
        if math.isfinite(float(row["validation_accuracy"]))
    ]
    recoveries: list[int] = []
    eligible = 0
    for row in trace:
        if not int(row["natural_message_crossing"]):
            continue
        crossing_round = int(row["round"])
        previous = [value for round_index, value in validation if round_index < crossing_round]
        if not previous:
            continue
        eligible += 1
        target = previous[-1]
        recovered = next(
            (
                round_index - crossing_round
                for round_index, value in validation
                if round_index >= crossing_round and value >= target
            ),
            None,
        )
        if recovered is not None:
            recoveries.append(int(recovered))
    return {
        "crossing_recovery_eligible": eligible,
        "crossing_recovered": len(recoveries),
        "crossing_unrecovered": eligible - len(recoveries),
        "crossing_recovery_rounds_mean": (
            float(np.mean(recoveries)) if recoveries else float("nan")
        ),
        "crossing_recovery_rounds_median": (
            float(np.median(recoveries)) if recoveries else float("nan")
        ),
        "crossing_recovery_rounds_max": (
            int(max(recoveries)) if recoveries else -1
        ),
    }


def _search_alpha(
    *,
    template: torch.nn.Module,
    global_vector: torch.Tensor,
    innovation_stack: torch.Tensor,
    stale_mean: torch.Tensor,
    stale_transverse: torch.Tensor,
    weights: torch.Tensor,
    target_alpha: float,
    requested: bool,
    search_scales: list[float],
    natural_safety_loss: float,
    reference_direction: torch.Tensor,
    innovation_projection: float,
    pre_operator_state: dict[str, Any],
    operator: str,
    server_config: dict[str, Any],
    safety_probe: torch.utils.data.Dataset[Any],
    probe_config: dict[str, Any],
    device: torch.device,
    safety_loss_tolerance: float,
    eps: float,
) -> dict[str, Any]:
    geometry_choice: dict[str, Any] | None = None
    response_choice: dict[str, Any] | None = None
    records: list[dict[str, Any]] = []
    innovation_sign = float(np.sign(innovation_projection))
    for alpha in alpha_search_schedule(target_alpha, search_scales):
        stack = action_observability_branch(
            innovation_stack,
            stale_mean,
            stale_transverse,
            alpha=alpha,
            beta=1.0,
        )
        mean = _weighted_mean(stack, weights)
        step = _operator_step(
            mean,
            stack,
            operator=operator,
            state=copy.deepcopy(pre_operator_state),
            config=server_config,
            eps=eps,
        )
        safety_loss = probe_loss_only(
            template,
            global_vector + step,
            safety_probe,
            batch_size=int(probe_config.get("safety_batch_size", 256)),
            max_batches=int(probe_config.get("safety_max_batches", 1)),
            device=device,
        )
        message_projection = float(torch.dot(mean, reference_direction).item())
        operator_projection = float(torch.dot(step, reference_direction).item())
        message_sign_ok = bool(
            abs(message_projection) > eps
            and innovation_sign != 0.0
            and np.sign(message_projection) == innovation_sign
        )
        operator_sign_ok = bool(
            abs(operator_projection) > eps
            and innovation_sign != 0.0
            and np.sign(operator_projection) == innovation_sign
        )
        geometry_admissible = bool(
            requested and message_sign_ok and operator_sign_ok
        )
        safety_ok = bool(
            safety_loss
            <= float(natural_safety_loss) + float(safety_loss_tolerance)
        )
        response_admissible = bool(geometry_admissible and safety_ok)
        record = {
            "alpha": float(alpha),
            "stack": stack,
            "mean": mean,
            "step": step,
            "safety_loss": float(safety_loss),
            "safety_gain_vs_natural": float(natural_safety_loss - safety_loss),
            "message_projection": message_projection,
            "operator_projection": operator_projection,
            "message_sign_ok": int(message_sign_ok),
            "operator_sign_ok": int(operator_sign_ok),
            "geometry_admissible": int(geometry_admissible),
            "safety_ok": int(safety_ok),
            "response_admissible": int(response_admissible),
        }
        records.append(record)
        if geometry_choice is None and geometry_admissible:
            geometry_choice = record
        if response_choice is None and response_admissible:
            response_choice = record
    natural = min(records, key=lambda item: abs(float(item["alpha"]) - 1.0))
    if geometry_choice is None:
        geometry_choice = dict(natural)
        geometry_choice["geometry_admissible"] = 0
        geometry_reason = "not_requested" if not requested else "no_geometry_candidate"
    else:
        geometry_reason = "accepted"
    if response_choice is None:
        response_choice = dict(natural)
        response_choice["response_admissible"] = 0
        response_reason = "not_requested" if not requested else "no_safe_candidate"
    else:
        response_reason = "accepted"
    return {
        "geometry": geometry_choice,
        "response": response_choice,
        "geometry_reason": geometry_reason,
        "response_reason": response_reason,
        "candidate_evaluations": len(records),
        "records": records,
    }


def _action_round(round_index: int, config: dict[str, Any]) -> bool:
    first = int(config.get("first_round", 20))
    last = int(config.get("last_round", 100))
    interval = max(1, int(config.get("interval", 5)))
    communication_round = int(round_index) + 1
    return (
        first <= communication_round <= last
        and (communication_round - first) % interval == 0
    )


def run_phase_performance_cifar(
    *,
    data: CifarData,
    partitions: list[np.ndarray],
    params: PhasePerformanceParams,
    config: dict[str, Any],
) -> tuple[dict[str, Any], list[dict[str, Any]], dict[str, torch.Tensor]]:
    seed_everything(params.seed)
    if params.arm not in PHASE_PERFORMANCE_ARMS:
        raise ValueError(f"Unsupported endpoint-performance arm: {params.arm}")
    train_cfg = config["training"]
    eval_cfg = config["evaluation"]
    probe_cfg = config["probe"]
    controller_cfg = config["phase_controller"]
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
    proximal_mu = (
        float(federated_cfg.get("fedprox_mu", 0.01))
        if operator == "fedprox"
        else 0.0
    )
    dataset_name = str(config["dataset"].get("name", "cifar10")).lower()
    num_classes = 10 if dataset_name == "cifar10" else 100
    model_name = str(train_cfg.get("model", "resnet20")).lower()
    template = make_cifar_model(
        model=model_name,
        num_classes=num_classes,
        width=int(train_cfg.get("width", 16)),
        norm_groups=int(train_cfg.get("norm_groups", 8)),
    )
    global_vector = flatten_parameters(template)
    initial_vector = global_vector.clone()
    history = [global_vector.clone()]
    server_state: dict[str, Any] = {}
    partition_digest = hashlib.sha256()
    for client_id, indices in enumerate(partitions):
        partition_digest.update(f"{client_id}:".encode("ascii"))
        partition_digest.update(np.asarray(indices, dtype=np.int64).tobytes())
    partition_hash = partition_digest.hexdigest()

    trace: list[dict[str, Any]] = []
    validation_points: list[tuple[int, float, float]] = []
    best_val_accuracy = -1.0
    best_val_round = -1
    best_vector = global_vector.clone()
    total_local_steps = 0
    total_candidate_evaluations = 0
    total_direction_gradient_calls = 0
    total_safety_probe_calls = 0
    total_audit_calls = 0
    cumulative_audit_benefit = 0.0
    cumulative_correction_norm = 0.0
    natural_crossings = 0
    applied_crossings = 0
    phase_triggers = 0
    geometry_actions = 0
    response_actions = 0
    response_rejections = 0
    audit_action_count = 0
    audit_harmful_actions = 0
    audit_beneficial_actions = 0
    audit_gate_geometry_candidate_count = 0
    audit_gate_response_accept_count = 0
    audit_gate_geometry_harmful_count = 0
    audit_gate_response_harmful_count = 0
    audit_gate_cumulative_gain = 0.0
    total_operator_calls = 0
    total_direction_probe_examples = 0
    total_safety_probe_examples = 0
    total_audit_probe_examples = 0
    total_client_examples = 0
    record_endpoint_outcomes = endpoint_outcomes_recorded(config)
    direction_probe, safety_probe = split_direction_safety_probe(
        data.control_probe,
        direction_fraction=float(probe_cfg.get("direction_fraction", 0.5)),
        seed=int(probe_cfg.get("direction_split_seed", 20260816)),
        labels=np.asarray(data.labels[data.probe_indices], dtype=np.int64),
    )
    direction_positions = np.asarray(direction_probe.indices, dtype=np.int64)
    safety_positions = np.asarray(safety_probe.indices, dtype=np.int64)
    probe_split_overlap = int(
        np.intersect1d(direction_positions, safety_positions).size
    )
    probe_split_coverage = int(
        np.union1d(direction_positions, safety_positions).size
    )
    if probe_split_overlap != 0 or probe_split_coverage != len(data.control_probe):
        raise RuntimeError("Direction/safety probe split is not a disjoint cover")
    control_probe_indices = np.asarray(data.probe_indices, dtype=np.int64)
    direction_probe_hash = hashlib.sha256(
        control_probe_indices[direction_positions].tobytes()
    ).hexdigest()
    safety_probe_hash = hashlib.sha256(
        control_probe_indices[safety_positions].tobytes()
    ).hexdigest()
    direction_probe_examples = _evaluation_examples(
        direction_probe,
        batch_size=int(probe_cfg.get("batch_size", 256)),
        max_batches=(
            None
            if probe_cfg.get("max_batches") is None
            else int(probe_cfg.get("max_batches", 1))
        ),
    )
    safety_probe_examples = _evaluation_examples(
        safety_probe,
        batch_size=int(probe_cfg.get("safety_batch_size", 256)),
        max_batches=(
            None
            if probe_cfg.get("safety_max_batches") is None
            else int(probe_cfg.get("safety_max_batches", 1))
        ),
    )
    audit_probe_examples = _evaluation_examples(
        data.audit_probe,
        batch_size=int(probe_cfg.get("audit_batch_size", 256)),
        max_batches=(
            None
            if probe_cfg.get("audit_max_batches") is None
            else int(probe_cfg.get("audit_max_batches", 1))
        ),
    )

    search_scales = [
        float(value) for value in controller_cfg.get(
            "search_scales", [1.0, 0.5, 0.25, 0.0]
        )
    ]
    if not search_scales or abs(search_scales[-1]) > eps:
        raise ValueError("phase_controller.search_scales must end at zero")
    noise_relative = float(controller_cfg["observer_noise_relative"])
    if noise_relative <= 0.0:
        raise ValueError("observer_noise_relative must be positive")

    for round_index in range(params.rounds):
        round_lr = params.learning_rate
        if str(train_cfg.get("lr_schedule", "constant")) == "cosine":
            minimum = float(train_cfg.get("lr_min_factor", 0.05))
            phase = round_index / max(1, params.rounds - 1)
            round_lr *= minimum + (1.0 - minimum) * 0.5 * (
                1.0 + math.cos(math.pi * phase)
            )

        clients_per_round = max(
            1, int(math.ceil(len(partitions) * params.client_fraction))
        )
        selection_rng = np.random.default_rng(
            params.seed * 1_000_003 + round_index * 9_176 + 11
        )
        selected = np.sort(
            selection_rng.choice(
                len(partitions), size=clients_per_round, replace=False
            )
        )
        innovations: list[torch.Tensor] = []
        stale_offsets: list[torch.Tensor] = []
        original_received: list[torch.Tensor] = []
        sizes: list[int] = []
        delays: list[int] = []
        round_steps = 0
        for client_id in selected:
            delay_rng = np.random.default_rng(
                params.seed * 2_000_003
                + round_index * 7_919
                + int(client_id) * 101
            )
            delay = (
                int(delay_rng.integers(0, params.delay + 1))
                if params.delay > 0
                else 0
            )
            start_index = max(0, len(history) - 1 - delay)
            start_vector = history[start_index]
            local_seed = (
                params.seed * 10_000_019
                + round_index * 1_009
                + int(client_id) * 37
            )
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
            innovations.append(local_vector - start_vector)
            stale_offsets.append(start_vector - global_vector)
            original_received.append(local_vector - global_vector)
            sizes.append(len(partitions[int(client_id)]))
            delays.append(delay)
            round_steps += steps
            total_client_examples += _local_examples_per_client(
                len(partitions[int(client_id)]),
                epochs=params.local_epochs,
                batch_size=int(train_cfg["batch_size"]),
                max_batches_per_epoch=(
                    None
                    if train_cfg.get("max_batches_per_epoch") is None
                    else int(train_cfg["max_batches_per_epoch"])
                ),
            )

        weights_np = np.asarray(sizes, dtype=float)
        weights_np /= weights_np.sum()
        innovation_stack = torch.stack(innovations)
        stale_stack = torch.stack(stale_offsets)
        original_received_stack = torch.stack(original_received)
        weights = torch.as_tensor(
            weights_np, dtype=innovation_stack.dtype
        ).view(-1, 1)
        received_stack, stale_mean, stale_transverse = decompose_stale_motion(
            innovation_stack, stale_stack, weights
        )
        innovation_mean = _weighted_mean(innovation_stack, weights)
        received_mean = _weighted_mean(received_stack, weights)
        pre_operator_state = copy.deepcopy(server_state)
        natural_step = _operator_step(
            received_mean,
            received_stack,
            operator=operator,
            state=copy.deepcopy(pre_operator_state),
            config=server_cfg,
            eps=eps,
        )
        total_operator_calls += 1

        action_opportunity = bool(
            params.delay > 0 and _action_round(round_index, controller_cfg)
        )
        actual_stack = received_stack
        actual_alpha = 1.0
        action_reason = "natural_round"
        direction_natural_loss = float("nan")
        safety_natural_loss = float("nan")
        safety_geometry_loss = float("nan")
        safety_response_loss = float("nan")
        audit_natural_loss = float("nan")
        audit_geometry_loss = float("nan")
        audit_response_loss = float("nan")
        audit_actual_loss = float("nan")
        audit_gate_gain = float("nan")
        audit_gate_geometry_harm = float("nan")
        audit_gate_response_harm = float("nan")
        phase_metrics: dict[str, float | int] = {
            "innovation_margin": float("nan"),
            "innovation_alignment": float("nan"),
            "opposing_common_pressure": float("nan"),
            "natural_pressure_ratio": float("nan"),
            "phase_resolved": 0,
            "phase_triggered": 0,
            "natural_message_crossing_predicted": 0,
            "phase_alpha_target": 1.0,
        }
        centered_visible_z = float("nan")
        phase_search: dict[str, Any] | None = None
        natural_message_crossing = 0
        applied_message_crossing = 0
        natural_operator_crossing = 0
        applied_operator_crossing = 0
        reference_direction = torch.zeros_like(natural_step)

        if action_opportunity:
            natural_candidate = global_vector + natural_step
            direction_natural_loss, control_gradient = probe_loss_and_gradient(
                template,
                natural_candidate,
                direction_probe,
                batch_size=int(probe_cfg.get("batch_size", 256)),
                max_batches=int(probe_cfg.get("max_batches", 1)),
                device=device,
            )
            total_direction_gradient_calls += 1
            total_direction_probe_examples += direction_probe_examples
            safety_natural_loss = probe_loss_only(
                template,
                natural_candidate,
                safety_probe,
                batch_size=int(probe_cfg.get("safety_batch_size", 256)),
                max_batches=int(probe_cfg.get("safety_max_batches", 1)),
                device=device,
            )
            total_safety_probe_calls += 1
            total_safety_probe_examples += safety_probe_examples
            descent = -control_gradient
            descent_norm = float(torch.linalg.norm(descent).item())
            if descent_norm > eps:
                reference_direction = descent / (descent_norm + eps)
            innovation_projection = float(
                torch.dot(innovation_mean, reference_direction).item()
            )
            stale_common_projection = float(
                torch.dot(stale_mean, reference_direction).item()
            )
            phase_metrics = phase_trigger_quantities(
                innovation_projection,
                stale_common_projection,
                float(torch.linalg.norm(innovation_mean).item()),
                minimum_alignment=float(
                    controller_cfg.get("minimum_innovation_alignment", 0.02)
                ),
                proposal_ratio=float(controller_cfg["proposal_ratio"]),
                proposal_alpha_cap=float(controller_cfg["proposal_alpha_cap"]),
                safety_margin=float(controller_cfg.get("safety_margin", 0.05)),
                alpha_floor=float(controller_cfg.get("alpha_floor", 0.0)),
                eps=eps,
            )
            innovation_centered = innovation_stack - innovation_mean
            natural_centered = received_stack - received_mean
            stale_transverse_norm = _weighted_frobenius(
                stale_transverse, weights
            )
            observer_reference = max(
                _weighted_frobenius(innovation_centered, weights),
                _weighted_frobenius(natural_centered, weights),
                eps,
            )
            centered_visible_z = stale_transverse_norm / (
                noise_relative * observer_reference
            )
            phase_requested = bool(phase_metrics["phase_triggered"])
            phase_search = _search_alpha(
                template=template,
                global_vector=global_vector,
                innovation_stack=innovation_stack,
                stale_mean=stale_mean,
                stale_transverse=stale_transverse,
                weights=weights,
                target_alpha=float(phase_metrics["phase_alpha_target"]),
                requested=phase_requested,
                search_scales=search_scales,
                natural_safety_loss=safety_natural_loss,
                reference_direction=reference_direction,
                innovation_projection=innovation_projection,
                pre_operator_state=pre_operator_state,
                operator=operator,
                server_config=server_cfg,
                safety_probe=safety_probe,
                probe_config=probe_cfg,
                device=device,
                safety_loss_tolerance=float(
                    controller_cfg.get("safety_loss_tolerance", 0.0)
                ),
                eps=eps,
            )
            geometry_choice = phase_search["geometry"]
            response_choice = phase_search["response"]
            safety_geometry_loss = float(geometry_choice["safety_loss"])
            safety_response_loss = float(response_choice["safety_loss"])
            total_candidate_evaluations += int(phase_search["candidate_evaluations"])
            total_operator_calls += int(phase_search["candidate_evaluations"])
            total_safety_probe_calls += int(phase_search["candidate_evaluations"])
            total_safety_probe_examples += safety_probe_examples * int(
                phase_search["candidate_evaluations"]
            )
            phase_triggers += int(phase_requested)
            if (
                phase_requested
                and int(geometry_choice["geometry_admissible"])
                and not int(response_choice["response_admissible"])
            ):
                response_rejections += 1

            if params.arm == "phase_geometry" and int(
                geometry_choice["geometry_admissible"]
            ):
                actual_stack = geometry_choice["stack"]
                actual_alpha = float(geometry_choice["alpha"])
                action_reason = "phase_geometry_applied"
                geometry_actions += 1
            elif params.arm == "phase_response_safe" and int(
                response_choice["response_admissible"]
            ):
                actual_stack = response_choice["stack"]
                actual_alpha = float(response_choice["alpha"])
                action_reason = "phase_response_safe_applied"
                response_actions += 1
            elif params.arm == "probe_sham" and phase_requested:
                action_reason = "phase_probe_sham"
            else:
                action_reason = "natural_fallback"

            natural_message_projection = float(
                torch.dot(received_mean, reference_direction).item()
            )
            natural_operator_projection = float(
                torch.dot(natural_step, reference_direction).item()
            )
            innovation_sign = np.sign(innovation_projection)
            natural_message_crossing = int(
                abs(innovation_projection) > eps
                and abs(natural_message_projection) > eps
                and np.sign(natural_message_projection) != innovation_sign
            )
            natural_operator_crossing = int(
                abs(innovation_projection) > eps
                and abs(natural_operator_projection) > eps
                and np.sign(natural_operator_projection) != innovation_sign
            )
            natural_crossings += natural_message_crossing

            audit_natural_loss = probe_loss_only(
                template,
                global_vector + natural_step,
                data.audit_probe,
                batch_size=int(probe_cfg.get("audit_batch_size", 256)),
                max_batches=int(probe_cfg.get("audit_max_batches", 1)),
                device=device,
            )
            audit_geometry_loss = probe_loss_only(
                template,
                global_vector + geometry_choice["step"],
                data.audit_probe,
                batch_size=int(probe_cfg.get("audit_batch_size", 256)),
                max_batches=int(probe_cfg.get("audit_max_batches", 1)),
                device=device,
            )
            audit_response_loss = probe_loss_only(
                template,
                global_vector + response_choice["step"],
                data.audit_probe,
                batch_size=int(probe_cfg.get("audit_batch_size", 256)),
                max_batches=int(probe_cfg.get("audit_max_batches", 1)),
                device=device,
            )
            total_audit_calls += 3
            total_audit_probe_examples += 3 * audit_probe_examples
            geometry_available = bool(geometry_choice["geometry_admissible"])
            response_available = bool(response_choice["response_admissible"])
            if record_endpoint_outcomes and geometry_available:
                audit_gate_geometry_candidate_count += 1
                audit_gate_response_accept_count += int(response_available)
                audit_gate_gain = float(audit_geometry_loss - audit_response_loss)
                audit_gate_geometry_harm = float(
                    audit_geometry_loss > audit_natural_loss
                )
                audit_gate_response_harm = float(
                    audit_response_loss > audit_natural_loss
                )
                audit_gate_geometry_harmful_count += int(audit_gate_geometry_harm)
                audit_gate_response_harmful_count += int(audit_gate_response_harm)
                audit_gate_cumulative_gain += audit_gate_gain
            if not record_endpoint_outcomes:
                audit_natural_loss = float("nan")
                audit_geometry_loss = float("nan")
                audit_response_loss = float("nan")

        actual_mean = _weighted_mean(actual_stack, weights)
        actual_step = _operator_step(
            actual_mean,
            actual_stack,
            operator=operator,
            state=server_state,
            config=server_cfg,
            eps=eps,
        )
        total_operator_calls += 1
        next_vector = global_vector + actual_step
        if action_opportunity:
            if params.arm == "phase_geometry" and phase_search is not None:
                geometry_choice = phase_search["geometry"]
                geometry_applied = bool(geometry_choice["geometry_admissible"])
                expected_step = geometry_choice["step"] if geometry_applied else natural_step
                audit_actual_loss = audit_geometry_loss if geometry_applied else audit_natural_loss
            elif params.arm == "phase_response_safe" and phase_search is not None:
                response_choice = phase_search["response"]
                response_applied = bool(response_choice["response_admissible"])
                expected_step = response_choice["step"] if response_applied else natural_step
                audit_actual_loss = audit_response_loss if response_applied else audit_natural_loss
            else:
                expected_step = natural_step
                audit_actual_loss = audit_natural_loss
            applied_projection = float(
                torch.dot(actual_step, reference_direction).item()
            )
            innovation_projection = float(
                torch.dot(innovation_mean, reference_direction).item()
            )
            applied_message_projection = float(
                torch.dot(actual_mean, reference_direction).item()
            )
            applied_message_crossing = int(
                abs(innovation_projection) > eps
                and abs(applied_message_projection) > eps
                and np.sign(applied_message_projection)
                != np.sign(innovation_projection)
            )
            applied_operator_crossing = int(
                abs(innovation_projection) > eps
                and abs(applied_projection) > eps
                and np.sign(applied_projection) != np.sign(innovation_projection)
            )
            applied_crossings += applied_message_crossing
            if record_endpoint_outcomes:
                cumulative_audit_benefit += float(
                    audit_natural_loss - audit_actual_loss
                )
                if action_reason.endswith("_applied"):
                    audit_action_count += 1
                    audit_delta = float(audit_actual_loss - audit_natural_loss)
                    audit_harmful_actions += int(audit_delta > 0.0)
                    audit_beneficial_actions += int(audit_delta < 0.0)
            correction_norm = float(
                torch.linalg.norm(actual_step - natural_step).item()
            )
            cumulative_correction_norm += correction_norm
            actual_step_replay_error = float(
                torch.linalg.norm(actual_step - expected_step).item()
            )
        else:
            correction_norm = 0.0
            actual_step_replay_error = float(
                torch.linalg.norm(actual_step - natural_step).item()
            )

        global_vector = next_vector
        history.append(global_vector.clone())
        total_local_steps += round_steps

        validation_loss = float("nan")
        validation_accuracy = float("nan")
        if record_endpoint_outcomes and (
            round_index % max(1, int(eval_cfg.get("interval", 5))) == 0
            or round_index == params.rounds - 1
        ):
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
            validation_points.append(
                (round_index, validation_loss, validation_accuracy)
            )
            if validation_accuracy > best_val_accuracy:
                best_val_accuracy = validation_accuracy
                best_val_round = round_index
                best_vector = global_vector.clone()

        selection_payload = ";".join(str(int(value)) for value in selected)
        schedule_payload = ";".join(
            f"{int(client)}:{int(delay)}"
            for client, delay in zip(selected.tolist(), delays, strict=True)
        )
        trace.append({
            "dataset": dataset_name,
            "model": model_name,
            "operator": operator,
            "arm": params.arm,
            "scenario": params.scenario,
            "seed": params.seed,
            "round": round_index,
            "communication_round": round_index + 1,
            "partition_hash": partition_hash,
            "selection_hash": hashlib.sha256(
                selection_payload.encode("ascii")
            ).hexdigest(),
            "schedule_hash": hashlib.sha256(
                schedule_payload.encode("ascii")
            ).hexdigest(),
            "global_sha256": _tensor_hash(global_vector),
            "received_reconstruction_error": float(
                torch.linalg.norm(received_stack - original_received_stack).item()
            ),
            "local_steps": round_steps,
            "action_opportunity": int(action_opportunity),
            "action_reason": action_reason,
            "actual_alpha": actual_alpha,
            "correction_norm": correction_norm,
            "actual_step_replay_error": actual_step_replay_error,
            **phase_metrics,
            "centered_visible_z": centered_visible_z,
            "geometry_candidate_accepted": int(
                phase_search is not None
                and int(phase_search["geometry"]["geometry_admissible"])
            ),
            "geometry_alpha_accepted": (
                float(phase_search["geometry"]["alpha"])
                if phase_search is not None
                else float("nan")
            ),
            "response_candidate_accepted": int(
                phase_search is not None
                and int(phase_search["response"]["response_admissible"])
            ),
            "response_alpha_accepted": (
                float(phase_search["response"]["alpha"])
                if phase_search is not None
                else float("nan")
            ),
            "response_rejected_geometry_candidate": int(
                phase_search is not None
                and int(phase_search["geometry"]["geometry_admissible"])
                and not int(phase_search["response"]["response_admissible"])
            ),
            "candidate_evaluations": (
                int(phase_search["candidate_evaluations"])
                if phase_search is not None
                else 0
            ),
            "natural_message_crossing": natural_message_crossing,
            "applied_message_crossing": applied_message_crossing,
            "natural_operator_crossing": natural_operator_crossing,
            "applied_operator_crossing": applied_operator_crossing,
            "direction_natural_loss": direction_natural_loss,
            "safety_natural_loss": safety_natural_loss,
            "safety_geometry_loss": safety_geometry_loss,
            "safety_response_loss": safety_response_loss,
            "safety_geometry_gain": (
                safety_natural_loss - safety_geometry_loss
                if action_opportunity
                else float("nan")
            ),
            "safety_response_gain": (
                safety_natural_loss - safety_response_loss
                if action_opportunity
                else float("nan")
            ),
            "audit_natural_loss": audit_natural_loss,
            "audit_geometry_loss": audit_geometry_loss,
            "audit_response_loss": audit_response_loss,
            "audit_actual_loss": audit_actual_loss,
            "audit_gate_gain": audit_gate_gain,
            "audit_gate_geometry_harm": audit_gate_geometry_harm,
            "audit_gate_response_harm": audit_gate_response_harm,
            "audit_benefit": (
                audit_natural_loss - audit_actual_loss
                if action_opportunity and record_endpoint_outcomes
                else float("nan")
            ),
            "validation_loss": validation_loss,
            "validation_accuracy": validation_accuracy,
        })

    if record_endpoint_outcomes:
        test_loss_final, test_accuracy_final = evaluate(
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
        test_loss_valbest, test_accuracy_valbest = evaluate(
            template,
            best_vector,
            data.test,
            batch_size=int(eval_cfg.get("batch_size", 256)),
            max_batches=(
                None
                if eval_cfg.get("max_test_batches") is None
                else int(eval_cfg["max_test_batches"])
            ),
            device=device,
        )
    else:
        test_loss_final = float("nan")
        test_accuracy_final = float("nan")
        test_loss_valbest = float("nan")
        test_accuracy_valbest = float("nan")
    rounds_eval = np.asarray([point[0] for point in validation_points], dtype=float)
    accuracies_eval = np.asarray(
        [point[2] for point in validation_points], dtype=float
    )
    if len(rounds_eval) >= 2 and rounds_eval[-1] > rounds_eval[0]:
        validation_accuracy_auc = float(
            np.trapezoid(accuracies_eval, rounds_eval)
            / (rounds_eval[-1] - rounds_eval[0])
        )
    elif len(accuracies_eval):
        validation_accuracy_auc = float(np.mean(accuracies_eval))
    else:
        validation_accuracy_auc = float("nan")
    post_monitoring = [
        point[2]
        for point in validation_points
        if point[0] + 1 >= int(controller_cfg.get("first_round", 20))
    ]
    recovery = crossing_recovery_summary(trace)
    total_probe_examples = (
        total_direction_probe_examples
        + total_safety_probe_examples
        + total_audit_probe_examples
    )

    summary = {
        "dataset": dataset_name,
        "model": model_name,
        "operator": operator,
        "arm": params.arm,
        "scenario": params.scenario,
        "seed": params.seed,
        "dirichlet_alpha": params.dirichlet_alpha,
        "client_fraction": params.client_fraction,
        "max_delay": params.delay,
        "rounds": params.rounds,
        "local_epochs": params.local_epochs,
        "learning_rate": params.learning_rate,
        "round_index_base": 0,
        "endpoint_outcomes_recorded": int(record_endpoint_outcomes),
        "total_local_steps": total_local_steps,
        "total_client_examples": total_client_examples,
        "control_probe_total_examples": len(data.control_probe),
        "direction_probe_size": len(direction_probe),
        "safety_probe_size": len(safety_probe),
        "probe_split_overlap": probe_split_overlap,
        "probe_split_coverage": probe_split_coverage,
        "direction_probe_hash": direction_probe_hash,
        "safety_probe_hash": safety_probe_hash,
        "action_opportunities": int(sum(row["action_opportunity"] for row in trace)),
        "phase_triggers": phase_triggers,
        "geometry_actions": geometry_actions,
        "response_actions": response_actions,
        "response_rejections": response_rejections,
        "natural_message_crossings": natural_crossings,
        "applied_message_crossings": applied_crossings,
        "cumulative_audit_benefit": (
            cumulative_audit_benefit if record_endpoint_outcomes else float("nan")
        ),
        "audit_action_count": (
            audit_action_count if record_endpoint_outcomes else float("nan")
        ),
        "audit_harmful_actions": (
            audit_harmful_actions if record_endpoint_outcomes else float("nan")
        ),
        "audit_beneficial_actions": (
            audit_beneficial_actions if record_endpoint_outcomes else float("nan")
        ),
        "audit_harmful_action_rate": (
            float(audit_harmful_actions / audit_action_count)
            if record_endpoint_outcomes and audit_action_count > 0
            else float("nan")
        ),
        "audit_gate_geometry_candidate_count": (
            audit_gate_geometry_candidate_count
            if record_endpoint_outcomes
            else float("nan")
        ),
        "audit_gate_response_accept_count": (
            audit_gate_response_accept_count
            if record_endpoint_outcomes
            else float("nan")
        ),
        "audit_gate_geometry_harmful_count": (
            audit_gate_geometry_harmful_count
            if record_endpoint_outcomes
            else float("nan")
        ),
        "audit_gate_response_harmful_count": (
            audit_gate_response_harmful_count
            if record_endpoint_outcomes
            else float("nan")
        ),
        "audit_gate_geometry_harm_rate": (
            float(
                audit_gate_geometry_harmful_count
                / audit_gate_geometry_candidate_count
            )
            if record_endpoint_outcomes and audit_gate_geometry_candidate_count > 0
            else float("nan")
        ),
        "audit_gate_response_harm_rate": (
            float(
                audit_gate_response_harmful_count
                / audit_gate_geometry_candidate_count
            )
            if record_endpoint_outcomes and audit_gate_geometry_candidate_count > 0
            else float("nan")
        ),
        "audit_gate_harm_rate_reduction": (
            float(
                (audit_gate_geometry_harmful_count - audit_gate_response_harmful_count)
                / audit_gate_geometry_candidate_count
            )
            if record_endpoint_outcomes and audit_gate_geometry_candidate_count > 0
            else float("nan")
        ),
        "audit_gate_cumulative_gain": (
            audit_gate_cumulative_gain if record_endpoint_outcomes else float("nan")
        ),
        "cumulative_correction_norm": cumulative_correction_norm,
        "direction_gradient_calls": total_direction_gradient_calls,
        "safety_probe_calls": total_safety_probe_calls,
        "candidate_evaluations": total_candidate_evaluations,
        "audit_probe_calls": total_audit_calls,
        "operator_calls": total_operator_calls,
        "direction_probe_examples": total_direction_probe_examples,
        "safety_probe_examples": total_safety_probe_examples,
        "audit_probe_examples": total_audit_probe_examples,
        "total_probe_examples": total_probe_examples,
        "probe_to_client_example_ratio": (
            float(total_probe_examples / total_client_examples)
            if total_client_examples > 0
            else float("nan")
        ),
        "validation_accuracy_auc": validation_accuracy_auc,
        "worst_post_monitoring_validation_accuracy": (
            float(min(post_monitoring)) if post_monitoring else float("nan")
        ),
        "validation_accuracy_best": (
            best_val_accuracy if record_endpoint_outcomes else float("nan")
        ),
        "validation_best_round": (
            best_val_round if record_endpoint_outcomes else float("nan")
        ),
        "test_loss_final": test_loss_final,
        "test_accuracy_final": test_accuracy_final,
        "test_loss_valbest": test_loss_valbest,
        "test_accuracy_valbest": test_accuracy_valbest,
        "partition_hash": partition_hash,
        "final_model_sha256": _tensor_hash(global_vector),
        "valbest_model_sha256": _tensor_hash(best_vector),
        **recovery,
    }
    checkpoints = {
        "initial": initial_vector,
        "final": global_vector,
        "validation_best": best_vector,
    }
    return summary, trace, checkpoints
