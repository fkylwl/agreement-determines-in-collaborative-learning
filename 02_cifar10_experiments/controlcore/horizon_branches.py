from __future__ import annotations

import copy
import hashlib
import math
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch

from .common_mode import decompose_stale_motion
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
from .phase_performance import (
    _action_round,
    _search_alpha,
    _tensor_hash,
    _weighted_mean,
    phase_trigger_quantities,
    split_direction_safety_probe,
)


HORIZON_EVENT_COLUMNS = [
    "dataset",
    "model",
    "seed",
    "operator",
    "scenario",
    "event_id",
    "event_window",
    "communication_round",
    "response_decision",
    "natural_pressure_ratio",
    "geometry_alpha",
    "response_alpha",
    "direction_natural_loss",
    "safety_natural_loss",
    "safety_geometry_gain",
    "safety_response_gain",
    "horizon",
    "audit_natural_loss",
    "audit_geometry_loss",
    "audit_response_loss",
    "audit_natural_accuracy",
    "audit_geometry_accuracy",
    "audit_response_accuracy",
    "geometry_terminal_delta",
    "response_terminal_delta",
    "geometry_cumulative_burden",
    "response_cumulative_burden",
    "immediate_geometry_delta",
    "terminal_sign_reversal",
    "cumulative_sign_reversal",
]


@dataclass(frozen=True)
class HorizonBranchParams:
    scenario: str
    seed: int
    dirichlet_alpha: float
    learning_rate: float
    local_epochs: int
    client_fraction: float
    delay: int
    rounds: int
    operator: str


def discounted_burden(deltas: list[float], discount: float) -> float:
    if not 0.0 < float(discount) <= 1.0:
        raise ValueError("discount must lie in (0, 1]")
    return float(
        sum(float(discount) ** index * float(value) for index, value in enumerate(deltas))
    )


def event_window(
    communication_round: int,
    windows: list[dict[str, Any]],
) -> str | None:
    matches = [
        str(window["name"])
        for window in windows
        if int(window["first_round"]) <= communication_round <= int(window["last_round"])
    ]
    if len(matches) > 1:
        raise ValueError("horizon event windows must not overlap")
    return matches[0] if matches else None


def _round_learning_rate(
    params: HorizonBranchParams,
    train_cfg: dict[str, Any],
    round_index: int,
) -> float:
    learning_rate = float(params.learning_rate)
    if str(train_cfg.get("lr_schedule", "constant")) == "cosine":
        minimum = float(train_cfg.get("lr_min_factor", 0.05))
        phase = round_index / max(1, params.rounds - 1)
        learning_rate *= minimum + (1.0 - minimum) * 0.5 * (
            1.0 + math.cos(math.pi * phase)
        )
    return learning_rate


def _local_messages(
    *,
    template: torch.nn.Module,
    data: CifarData,
    partitions: list[np.ndarray],
    global_vector: torch.Tensor,
    history: list[torch.Tensor],
    params: HorizonBranchParams,
    config: dict[str, Any],
    round_index: int,
    proximal_mu: float,
    device: torch.device,
) -> dict[str, Any]:
    train_cfg = config["training"]
    clients_per_round = max(
        1, int(math.ceil(len(partitions) * float(params.client_fraction)))
    )
    selection_rng = np.random.default_rng(
        int(params.seed) * 1_000_003 + round_index * 9_176 + 11
    )
    selected = np.sort(
        selection_rng.choice(
            len(partitions), size=clients_per_round, replace=False
        )
    )
    innovations: list[torch.Tensor] = []
    stale_offsets: list[torch.Tensor] = []
    sizes: list[int] = []
    delays: list[int] = []
    local_steps = 0
    local_examples = 0
    round_lr = _round_learning_rate(params, train_cfg, round_index)
    for client_id in selected:
        delay_rng = np.random.default_rng(
            int(params.seed) * 2_000_003
            + round_index * 7_919
            + int(client_id) * 101
        )
        delay = (
            int(delay_rng.integers(0, int(params.delay) + 1))
            if int(params.delay) > 0
            else 0
        )
        start_index = max(0, len(history) - 1 - delay)
        start_vector = history[start_index]
        local_seed = (
            int(params.seed) * 10_000_019
            + round_index * 1_009
            + int(client_id) * 37
        )
        local_vector, steps = train_local(
            template,
            start_vector,
            data.train,
            partitions[int(client_id)],
            epochs=int(params.local_epochs),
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
        sizes.append(len(partitions[int(client_id)]))
        delays.append(delay)
        local_steps += int(steps)
        examples_per_epoch = len(partitions[int(client_id)])
        if train_cfg.get("max_batches_per_epoch") is not None:
            examples_per_epoch = min(
                examples_per_epoch,
                int(train_cfg["batch_size"])
                * int(train_cfg["max_batches_per_epoch"]),
            )
        local_examples += int(params.local_epochs) * examples_per_epoch
    innovation_stack = torch.stack(innovations)
    stale_stack = torch.stack(stale_offsets)
    weights_np = np.asarray(sizes, dtype=float)
    weights_np /= weights_np.sum()
    weights = torch.as_tensor(weights_np, dtype=innovation_stack.dtype).view(-1, 1)
    received_stack, stale_mean, stale_transverse = decompose_stale_motion(
        innovation_stack, stale_stack, weights
    )
    schedule = ";".join(
        f"{int(client)}:{int(delay)}"
        for client, delay in zip(selected.tolist(), delays, strict=True)
    )
    return {
        "innovation_stack": innovation_stack,
        "received_stack": received_stack,
        "stale_mean": stale_mean,
        "stale_transverse": stale_transverse,
        "weights": weights,
        "innovation_mean": _weighted_mean(innovation_stack, weights),
        "received_mean": _weighted_mean(received_stack, weights),
        "selected": selected,
        "delays": delays,
        "schedule_hash": hashlib.sha256(schedule.encode("ascii")).hexdigest(),
        "local_steps": local_steps,
        "local_examples": local_examples,
    }


def _apply_stack(
    *,
    global_vector: torch.Tensor,
    stack: torch.Tensor,
    weights: torch.Tensor,
    operator: str,
    pre_state: dict[str, Any],
    server_cfg: dict[str, Any],
    eps: float,
) -> tuple[torch.Tensor, dict[str, Any], torch.Tensor]:
    state = copy.deepcopy(pre_state)
    mean = _weighted_mean(stack, weights)
    step = apply_server_operator(
        mean,
        received_stack=stack,
        operator=operator,
        state=state,
        config=server_cfg,
        eps=eps,
    )
    return global_vector + step, state, step


def _advance_natural_branch(
    *,
    branch: dict[str, Any],
    template: torch.nn.Module,
    data: CifarData,
    partitions: list[np.ndarray],
    params: HorizonBranchParams,
    config: dict[str, Any],
    round_index: int,
    proximal_mu: float,
    device: torch.device,
    eps: float,
) -> dict[str, Any]:
    messages = _local_messages(
        template=template,
        data=data,
        partitions=partitions,
        global_vector=branch["vector"],
        history=branch["history"],
        params=params,
        config=config,
        round_index=round_index,
        proximal_mu=proximal_mu,
        device=device,
    )
    next_vector, next_state, step = _apply_stack(
        global_vector=branch["vector"],
        stack=messages["received_stack"],
        weights=messages["weights"],
        operator=params.operator,
        pre_state=branch["server_state"],
        server_cfg=config.get("server_optimizer", {}),
        eps=eps,
    )
    branch["vector"] = next_vector
    branch["server_state"] = next_state
    branch["history"].append(next_vector.clone())
    return {
        "schedule_hash": messages["schedule_hash"],
        "local_steps": messages["local_steps"],
        "local_examples": messages["local_examples"],
        "step_hash": _tensor_hash(step),
    }


def _audit_loss_accuracy(
    template: torch.nn.Module,
    vector: torch.Tensor,
    data: CifarData,
    config: dict[str, Any],
    device: torch.device,
) -> tuple[float, float]:
    probe_cfg = config["probe"]
    return evaluate(
        template,
        vector,
        data.audit_probe,
        batch_size=int(probe_cfg.get("audit_batch_size", 256)),
        max_batches=(
            None
            if probe_cfg.get("audit_max_batches") is None
            else int(probe_cfg.get("audit_max_batches", 1))
        ),
        device=device,
    )


def _rollout_event(
    *,
    event_identity: dict[str, Any],
    branches: dict[str, dict[str, Any]],
    template: torch.nn.Module,
    data: CifarData,
    partitions: list[np.ndarray],
    params: HorizonBranchParams,
    config: dict[str, Any],
    event_round_index: int,
    proximal_mu: float,
    device: torch.device,
    eps: float,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    horizon_cfg = config["horizon_branch"]
    horizons = sorted({int(value) for value in horizon_cfg["horizons"]})
    if not horizons or horizons[0] != 1:
        raise ValueError("horizon_branch.horizons must start at one")
    discount = float(horizon_cfg.get("discount", 0.95))
    maximum = max(horizons)
    losses: dict[str, list[float]] = {name: [] for name in branches}
    accuracies: dict[str, list[float]] = {name: [] for name in branches}
    rows: list[dict[str, Any]] = []
    natural_hashes: list[dict[str, Any]] = []
    schedule_match = True
    branch_local_steps = 0
    branch_local_examples = 0
    for horizon in range(1, maximum + 1):
        if horizon > 1:
            round_index = event_round_index + horizon - 1
            round_records = {
                name: _advance_natural_branch(
                    branch=branch,
                    template=template,
                    data=data,
                    partitions=partitions,
                    params=params,
                    config=config,
                    round_index=round_index,
                    proximal_mu=proximal_mu,
                    device=device,
                    eps=eps,
                )
                for name, branch in branches.items()
            }
            schedule_match = schedule_match and len(
                {record["schedule_hash"] for record in round_records.values()}
            ) == 1
            schedule_match = schedule_match and len(
                {record["local_steps"] for record in round_records.values()}
            ) == 1
            branch_local_steps += sum(
                int(record["local_steps"]) for record in round_records.values()
            )
            branch_local_examples += sum(
                int(record["local_examples"]) for record in round_records.values()
            )
        for name, branch in branches.items():
            loss, accuracy = _audit_loss_accuracy(
                template, branch["vector"], data, config, device
            )
            losses[name].append(float(loss))
            accuracies[name].append(float(accuracy))
        natural_hashes.append({
            "round_index": event_round_index + horizon - 1,
            "global_sha256": _tensor_hash(branches["natural"]["vector"]),
        })
        if horizon not in horizons:
            continue
        geometry_deltas = [
            geometry - natural
            for geometry, natural in zip(
                losses["geometry"], losses["natural"], strict=True
            )
        ]
        response_deltas = [
            response - natural
            for response, natural in zip(
                losses["response"], losses["natural"], strict=True
            )
        ]
        immediate_geometry_delta = geometry_deltas[0]
        terminal_geometry_delta = geometry_deltas[-1]
        geometry_burden = discounted_burden(geometry_deltas, discount)
        response_burden = discounted_burden(response_deltas, discount)
        rows.append({
            **event_identity,
            "horizon": horizon,
            "audit_natural_loss": losses["natural"][-1],
            "audit_geometry_loss": losses["geometry"][-1],
            "audit_response_loss": losses["response"][-1],
            "audit_natural_accuracy": accuracies["natural"][-1],
            "audit_geometry_accuracy": accuracies["geometry"][-1],
            "audit_response_accuracy": accuracies["response"][-1],
            "geometry_terminal_delta": terminal_geometry_delta,
            "response_terminal_delta": response_deltas[-1],
            "geometry_cumulative_burden": geometry_burden,
            "response_cumulative_burden": response_burden,
            "immediate_geometry_delta": immediate_geometry_delta,
            "terminal_sign_reversal": int(
                immediate_geometry_delta > 0.0 and terminal_geometry_delta < 0.0
            ),
            "cumulative_sign_reversal": int(
                immediate_geometry_delta > 0.0 and geometry_burden < 0.0
            ),
        })
    return rows, {
        "schedule_match": int(schedule_match),
        "branch_local_steps": branch_local_steps,
        "branch_local_examples": branch_local_examples,
        "audit_evaluations": 3 * maximum,
        "natural_hashes": natural_hashes,
    }


def run_horizon_branch_cifar(
    *,
    data: CifarData,
    partitions: list[np.ndarray],
    params: HorizonBranchParams,
    config: dict[str, Any],
) -> tuple[dict[str, Any], list[dict[str, Any]], list[dict[str, Any]]]:
    seed_everything(params.seed)
    train_cfg = config["training"]
    probe_cfg = config["probe"]
    controller_cfg = config["phase_controller"]
    horizon_cfg = config["horizon_branch"]
    eps = float(config.get("eps", 1e-12))
    device = torch.device(str(train_cfg["device"]))
    configure_determinism(bool(train_cfg.get("deterministic", True)))
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(f"CUDA requested but unavailable: {device}")
    operator = str(params.operator).lower()
    if operator not in {"fedavg", "fedprox", "fedadam"}:
        raise ValueError(f"Unsupported operator: {operator}")
    proximal_mu = (
        float(config.get("federated", {}).get("fedprox_mu", 0.01))
        if operator == "fedprox"
        else 0.0
    )
    dataset_name = str(config["dataset"].get("name", "cifar10")).lower()
    num_classes = 10 if dataset_name == "cifar10" else 100
    model_name = str(train_cfg.get("model", "resnet8")).lower()
    template = make_cifar_model(
        model=model_name,
        num_classes=num_classes,
        width=int(train_cfg.get("width", 16)),
        norm_groups=int(train_cfg.get("norm_groups", 8)),
    )
    global_vector = flatten_parameters(template)
    history = [global_vector.clone()]
    server_state: dict[str, Any] = {}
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
    stage = str(config.get("protocol", {}).get("stage", "smoke")).lower()
    record_outcomes = stage != "development"
    windows = list(horizon_cfg["event_windows"])
    quota = int(horizon_cfg.get("quota_per_decision_per_window", 1))
    selected_counts = {
        (str(window["name"]), decision): 0
        for window in windows
        for decision in ["accepted", "rejected"]
    }
    event_rows: list[dict[str, Any]] = []
    trace: list[dict[str, Any]] = []
    main_local_steps = 0
    main_local_examples = 0
    branch_local_steps = 0
    branch_local_examples = 0
    audit_evaluations = 0
    phase_triggers = 0
    geometry_candidates = 0
    events_selected = 0
    accepted_events = 0
    rejected_events = 0
    max_replay_error = 0.0
    all_schedule_match = True
    natural_main_match = True
    pending_natural_hashes: dict[int, list[str]] = {}
    server_cfg = config.get("server_optimizer", {})
    maximum_horizon = max(int(value) for value in horizon_cfg["horizons"])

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
        main_local_steps += int(messages["local_steps"])
        main_local_examples += int(messages["local_examples"])
        pre_state = copy.deepcopy(server_state)
        natural_vector, natural_state, natural_step = _apply_stack(
            global_vector=global_vector,
            stack=messages["received_stack"],
            weights=messages["weights"],
            operator=operator,
            pre_state=pre_state,
            server_cfg=server_cfg,
            eps=eps,
        )
        event_selected = 0
        event_decision = "none"
        action_opportunity = bool(
            int(params.delay) > 0 and _action_round(round_index, controller_cfg)
        )
        if action_opportunity and round_index + maximum_horizon - 1 < params.rounds:
            direction_loss, gradient = probe_loss_and_gradient(
                template,
                natural_vector,
                direction_probe,
                batch_size=int(probe_cfg.get("batch_size", 256)),
                max_batches=int(probe_cfg.get("max_batches", 1)),
                device=device,
            )
            safety_natural_loss = probe_loss_only(
                template,
                natural_vector,
                safety_probe,
                batch_size=int(probe_cfg.get("safety_batch_size", 256)),
                max_batches=int(probe_cfg.get("safety_max_batches", 1)),
                device=device,
            )
            descent = -gradient
            descent_norm = float(torch.linalg.norm(descent).item())
            reference = (
                descent / (descent_norm + eps)
                if descent_norm > eps
                else torch.zeros_like(descent)
            )
            innovation_projection = float(
                torch.dot(messages["innovation_mean"], reference).item()
            )
            stale_projection = float(
                torch.dot(messages["stale_mean"], reference).item()
            )
            phase = phase_trigger_quantities(
                innovation_projection,
                stale_projection,
                float(torch.linalg.norm(messages["innovation_mean"]).item()),
                minimum_alignment=float(
                    controller_cfg.get("minimum_innovation_alignment", 0.02)
                ),
                proposal_ratio=float(controller_cfg["proposal_ratio"]),
                proposal_alpha_cap=float(controller_cfg["proposal_alpha_cap"]),
                safety_margin=float(controller_cfg.get("safety_margin", 0.05)),
                alpha_floor=float(controller_cfg.get("alpha_floor", 0.0)),
                eps=eps,
            )
            requested = bool(phase["phase_triggered"])
            phase_triggers += int(requested)
            search = _search_alpha(
                template=template,
                global_vector=global_vector,
                innovation_stack=messages["innovation_stack"],
                stale_mean=messages["stale_mean"],
                stale_transverse=messages["stale_transverse"],
                weights=messages["weights"],
                target_alpha=float(phase["phase_alpha_target"]),
                requested=requested,
                search_scales=[
                    float(value)
                    for value in controller_cfg.get(
                        "search_scales", [1.0, 0.5, 0.25, 0.0]
                    )
                ],
                natural_safety_loss=safety_natural_loss,
                reference_direction=reference,
                innovation_projection=innovation_projection,
                pre_operator_state=pre_state,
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
            geometry = search["geometry"]
            response = search["response"]
            geometry_available = bool(geometry["geometry_admissible"])
            geometry_candidates += int(geometry_available)
            decision = (
                "accepted" if bool(response["response_admissible"]) else "rejected"
            )
            window = event_window(round_index + 1, windows)
            select = bool(
                geometry_available
                and window is not None
                and selected_counts[(window, decision)] < quota
            )
            if select:
                event_selected = 1
                event_decision = decision
                selected_counts[(window, decision)] += 1
                events_selected += 1
                accepted_events += int(decision == "accepted")
                rejected_events += int(decision == "rejected")
                geometry_vector, geometry_state, geometry_step = _apply_stack(
                    global_vector=global_vector,
                    stack=geometry["stack"],
                    weights=messages["weights"],
                    operator=operator,
                    pre_state=pre_state,
                    server_cfg=server_cfg,
                    eps=eps,
                )
                response_vector, response_state, response_step = _apply_stack(
                    global_vector=global_vector,
                    stack=response["stack"],
                    weights=messages["weights"],
                    operator=operator,
                    pre_state=pre_state,
                    server_cfg=server_cfg,
                    eps=eps,
                )
                max_replay_error = max(
                    max_replay_error,
                    float(torch.linalg.norm(geometry_step - geometry["step"]).item()),
                    float(torch.linalg.norm(response_step - response["step"]).item()),
                )
                branches = {
                    "natural": {
                        "vector": natural_vector.clone(),
                        "server_state": copy.deepcopy(natural_state),
                        "history": [value.clone() for value in history]
                        + [natural_vector.clone()],
                    },
                    "geometry": {
                        "vector": geometry_vector.clone(),
                        "server_state": geometry_state,
                        "history": [value.clone() for value in history]
                        + [geometry_vector.clone()],
                    },
                    "response": {
                        "vector": response_vector.clone(),
                        "server_state": response_state,
                        "history": [value.clone() for value in history]
                        + [response_vector.clone()],
                    },
                }
                identity = {
                    "dataset": dataset_name,
                    "model": model_name,
                    "seed": int(params.seed),
                    "operator": operator,
                    "scenario": params.scenario,
                    "event_id": events_selected,
                    "event_window": window,
                    "communication_round": round_index + 1,
                    "response_decision": decision,
                    "natural_pressure_ratio": float(phase["natural_pressure_ratio"]),
                    "geometry_alpha": float(geometry["alpha"]),
                    "response_alpha": float(response["alpha"]),
                    "direction_natural_loss": float(direction_loss),
                    "safety_natural_loss": float(safety_natural_loss),
                    "safety_geometry_gain": float(
                        safety_natural_loss - float(geometry["safety_loss"])
                    ),
                    "safety_response_gain": float(
                        safety_natural_loss - float(response["safety_loss"])
                    ),
                }
                rollout_rows, rollout_integrity = _rollout_event(
                    event_identity=identity,
                    branches=branches,
                    template=template,
                    data=data,
                    partitions=partitions,
                    params=params,
                    config=config,
                    event_round_index=round_index,
                    proximal_mu=proximal_mu,
                    device=device,
                    eps=eps,
                )
                all_schedule_match = all_schedule_match and bool(
                    rollout_integrity["schedule_match"]
                )
                branch_local_steps += int(rollout_integrity["branch_local_steps"])
                branch_local_examples += int(
                    rollout_integrity["branch_local_examples"]
                )
                audit_evaluations += int(rollout_integrity["audit_evaluations"])
                for prediction in rollout_integrity["natural_hashes"]:
                    pending_natural_hashes.setdefault(
                        int(prediction["round_index"]), []
                    ).append(str(prediction["global_sha256"]))
                if not record_outcomes:
                    outcome_fields = {
                        "audit_natural_loss",
                        "audit_geometry_loss",
                        "audit_response_loss",
                        "audit_natural_accuracy",
                        "audit_geometry_accuracy",
                        "audit_response_accuracy",
                        "geometry_terminal_delta",
                        "response_terminal_delta",
                        "geometry_cumulative_burden",
                        "response_cumulative_burden",
                        "immediate_geometry_delta",
                        "terminal_sign_reversal",
                        "cumulative_sign_reversal",
                    }
                    for row in rollout_rows:
                        for field in outcome_fields:
                            row[field] = float("nan")
                event_rows.extend(rollout_rows)
        global_vector = natural_vector
        server_state = natural_state
        history.append(global_vector.clone())
        current_hash = _tensor_hash(global_vector)
        expected_hashes = pending_natural_hashes.pop(round_index, [])
        natural_main_match = natural_main_match and all(
            expected == current_hash for expected in expected_hashes
        )
        trace.append({
            "dataset": dataset_name,
            "model": model_name,
            "seed": int(params.seed),
            "operator": operator,
            "scenario": params.scenario,
            "round": round_index,
            "communication_round": round_index + 1,
            "schedule_hash": messages["schedule_hash"],
            "local_steps": int(messages["local_steps"]),
            "event_selected": event_selected,
            "event_decision": event_decision,
            "global_sha256": current_hash,
            "natural_rollout_predictions": len(expected_hashes),
            "natural_rollout_match": int(
                all(expected == current_hash for expected in expected_hashes)
            ),
        })

    final_audit_loss = float("nan")
    final_audit_accuracy = float("nan")
    if record_outcomes:
        final_audit_loss, final_audit_accuracy = _audit_loss_accuracy(
            template, global_vector, data, config, device
        )
    event_frame_hmax = [
        row
        for row in event_rows
        if int(row["horizon"]) == maximum_horizon
        and np.isfinite(float(row["immediate_geometry_delta"]))
    ]
    immediate_harmful = sum(
        int(float(row["immediate_geometry_delta"]) > 0.0)
        for row in event_frame_hmax
    )
    terminal_reversals = sum(
        int(row["terminal_sign_reversal"]) for row in event_frame_hmax
    )
    cumulative_reversals = sum(
        int(row["cumulative_sign_reversal"]) for row in event_frame_hmax
    )
    summary = {
        "dataset": dataset_name,
        "model": model_name,
        "seed": int(params.seed),
        "operator": operator,
        "scenario": params.scenario,
        "rounds": int(params.rounds),
        "main_local_steps": main_local_steps,
        "main_local_examples": main_local_examples,
        "branch_local_steps": branch_local_steps,
        "branch_local_examples": branch_local_examples,
        "phase_triggers": phase_triggers,
        "geometry_candidates": geometry_candidates,
        "events_selected": events_selected,
        "accepted_events": accepted_events,
        "rejected_events": rejected_events,
        "audit_evaluations": audit_evaluations,
        "branch_schedule_match": int(all_schedule_match),
        "natural_main_match": int(natural_main_match and not pending_natural_hashes),
        "max_action_replay_error": max_replay_error,
        "endpoint_outcomes_recorded": int(record_outcomes),
        "control_probe_total_examples": len(data.control_probe),
        "direction_probe_size": len(direction_probe),
        "safety_probe_size": len(safety_probe),
        "probe_split_overlap": probe_split_overlap,
        "probe_split_coverage": probe_split_coverage,
        "immediate_harmful_geometry_events": (
            immediate_harmful if record_outcomes else float("nan")
        ),
        "terminal_reversals_hmax": (
            terminal_reversals if record_outcomes else float("nan")
        ),
        "cumulative_reversals_hmax": (
            cumulative_reversals if record_outcomes else float("nan")
        ),
        "final_audit_loss": final_audit_loss,
        "final_audit_accuracy": final_audit_accuracy,
        "final_model_sha256": _tensor_hash(global_vector),
    }
    return summary, trace, event_rows
