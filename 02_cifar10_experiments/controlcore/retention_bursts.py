from __future__ import annotations

import copy
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch

from .experiment import (
    CifarData,
    configure_determinism,
    flatten_parameters,
    probe_loss_only,
    seed_everything,
)
from .horizon_branches import _apply_stack, _audit_loss_accuracy
from .model import make_cifar_model
from .phase_performance import (
    _evaluation_examples,
    _tensor_hash,
    split_direction_safety_probe,
)
from .selective_refresh import (
    _binary_refresh_selection,
    _local_messages,
    _refreshed_stack,
    action_opportunity_rounds,
)
from .task_step_routing_v2 import compatibility_risk_score, risk_budget_decision


RETENTION_ARMS = ("natural", "refresh1", "burst3", "burst5", "burst10")
RETENTION_BURST_LENGTHS = {
    "natural": 0,
    "refresh1": 1,
    "burst3": 3,
    "burst5": 5,
    "burst10": 10,
}

RETENTION_EVENT_COLUMNS = [
    "dataset",
    "model",
    "seed",
    "operator",
    "scenario",
    "event_id",
    "communication_round",
    "compatibility_risk",
    "selection_gain",
    "confirmation_gain",
    "delayed_clients_at_event",
    "arm",
    "burst_length",
    "horizon",
    "audit_loss",
    "audit_accuracy",
    "natural_audit_loss",
    "natural_audit_accuracy",
    "retained_loss_gain",
    "retained_accuracy_gain",
    "discounted_cumulative_loss_gain",
    "extra_refresh_examples",
    "extra_refresh_steps",
    "extra_uploads",
]


@dataclass(frozen=True)
class RetentionBurstParams:
    scenario: str
    seed: int
    dirichlet_alpha: float
    learning_rate: float
    local_epochs: int
    client_fraction: float
    delay: int
    rounds: int
    operator: str


def burst_forces_zero_delay(arm: str, horizon: int) -> bool:
    if arm not in RETENTION_BURST_LENGTHS:
        raise ValueError(f"Unknown retention arm: {arm}")
    if int(horizon) < 0:
        raise ValueError("horizon must be nonnegative")
    return 0 < int(horizon) < int(RETENTION_BURST_LENGTHS[arm])


def discounted_cumulative(values: list[float], discount: float) -> float:
    if not 0.0 < float(discount) <= 1.0:
        raise ValueError("discount must lie in (0, 1]")
    return float(
        sum(float(discount) ** index * float(value) for index, value in enumerate(values))
    )


def benefit_half_life(values: list[float]) -> float:
    if not values or not np.isfinite(float(values[0])) or float(values[0]) <= 0.0:
        return float("nan")
    target = 0.5 * float(values[0])
    for horizon, value in enumerate(values):
        if float(value) <= target:
            return float(horizon)
    return float("inf")


def _advance_branch(
    *,
    arm: str,
    horizon: int,
    branch: dict[str, Any],
    template: torch.nn.Module,
    data: CifarData,
    partitions: list[np.ndarray],
    params: RetentionBurstParams,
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
    stack = messages["received_stack"]
    extra_examples = 0
    extra_steps = 0
    extra_uploads = 0
    zero_delay_rows_unchanged = 1
    if burst_forces_zero_delay(arm, horizon):
        refreshed = _refreshed_stack(
            template=template,
            data=data,
            partitions=partitions,
            global_vector=branch["vector"],
            messages=messages,
            params=params,
            config=config,
            proximal_mu=proximal_mu,
            device=device,
        )
        stack = refreshed["stack"]
        extra_examples = int(refreshed["extra_examples"])
        extra_steps = int(refreshed["extra_steps"])
        extra_uploads = int(refreshed["refreshed_clients"])
        zero_delay_rows_unchanged = int(refreshed["zero_delay_rows_unchanged"])
    next_vector, next_state, step = _apply_stack(
        global_vector=branch["vector"],
        stack=stack,
        weights=messages["weights"],
        operator=params.operator,
        pre_state=branch["server_state"],
        server_cfg=config.get("server_optimizer", {}),
        eps=eps,
    )
    branch["vector"] = next_vector
    branch["server_state"] = next_state
    branch["history"].append(next_vector.clone())
    branch["extra_refresh_examples"] += extra_examples
    branch["extra_refresh_steps"] += extra_steps
    branch["extra_uploads"] += extra_uploads
    return {
        "schedule_hash": messages["schedule_hash"],
        "local_steps": int(messages["local_steps"]),
        "local_examples": int(messages["local_examples"]),
        "step_hash": _tensor_hash(step),
        "zero_delay_rows_unchanged": zero_delay_rows_unchanged,
    }


def _rollout_event(
    *,
    identity: dict[str, Any],
    branches: dict[str, dict[str, Any]],
    template: torch.nn.Module,
    data: CifarData,
    partitions: list[np.ndarray],
    params: RetentionBurstParams,
    config: dict[str, Any],
    event_round_index: int,
    proximal_mu: float,
    device: torch.device,
    eps: float,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    retention_cfg = config["retention"]
    maximum_horizon = int(retention_cfg["maximum_horizon"])
    discount = float(retention_cfg.get("discount", 0.95))
    losses: dict[str, list[float]] = {arm: [] for arm in RETENTION_ARMS}
    accuracies: dict[str, list[float]] = {arm: [] for arm in RETENTION_ARMS}
    rows: list[dict[str, Any]] = []
    schedule_match = True
    zero_delay_integrity = True
    natural_hashes: list[dict[str, Any]] = []
    branch_local_steps = 0
    branch_local_examples = 0

    for horizon in range(maximum_horizon + 1):
        if horizon > 0:
            round_index = event_round_index + horizon
            records = {
                arm: _advance_branch(
                    arm=arm,
                    horizon=horizon,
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
                for arm, branch in branches.items()
            }
            schedule_match = schedule_match and len(
                {record["schedule_hash"] for record in records.values()}
            ) == 1
            schedule_match = schedule_match and len(
                {record["local_steps"] for record in records.values()}
            ) == 1
            zero_delay_integrity = zero_delay_integrity and all(
                bool(record["zero_delay_rows_unchanged"])
                for record in records.values()
            )
            branch_local_steps += sum(int(record["local_steps"]) for record in records.values())
            branch_local_examples += sum(
                int(record["local_examples"]) for record in records.values()
            )

        for arm, branch in branches.items():
            loss, accuracy = _audit_loss_accuracy(
                template, branch["vector"], data, config, device
            )
            losses[arm].append(float(loss))
            accuracies[arm].append(float(accuracy))

        natural_loss = losses["natural"][-1]
        natural_accuracy = accuracies["natural"][-1]
        natural_hashes.append({
            "round_index": event_round_index + horizon,
            "global_sha256": _tensor_hash(branches["natural"]["vector"]),
        })
        for arm, branch in branches.items():
            gains = [
                natural - repaired
                for natural, repaired in zip(losses["natural"], losses[arm], strict=True)
            ]
            rows.append({
                **identity,
                "arm": arm,
                "burst_length": RETENTION_BURST_LENGTHS[arm],
                "horizon": horizon,
                "audit_loss": losses[arm][-1],
                "audit_accuracy": accuracies[arm][-1],
                "natural_audit_loss": natural_loss,
                "natural_audit_accuracy": natural_accuracy,
                "retained_loss_gain": gains[-1],
                "retained_accuracy_gain": accuracies[arm][-1] - natural_accuracy,
                "discounted_cumulative_loss_gain": discounted_cumulative(gains, discount),
                "extra_refresh_examples": int(branch["extra_refresh_examples"]),
                "extra_refresh_steps": int(branch["extra_refresh_steps"]),
                "extra_uploads": int(branch["extra_uploads"]),
            })
    return rows, {
        "schedule_match": int(schedule_match),
        "zero_delay_rows_unchanged": int(zero_delay_integrity),
        "branch_local_steps": branch_local_steps,
        "branch_local_examples": branch_local_examples,
        "audit_evaluations": len(RETENTION_ARMS) * (maximum_horizon + 1),
        "natural_hashes": natural_hashes,
    }


def run_retention_burst_cifar(
    *,
    data: CifarData,
    partitions: list[np.ndarray],
    params: RetentionBurstParams,
    config: dict[str, Any],
) -> tuple[dict[str, Any], list[dict[str, Any]], list[dict[str, Any]]]:
    seed_everything(params.seed)
    train_cfg = config["training"]
    probe_cfg = config["probe"]
    refresh_cfg = config["refresh"]
    retention_cfg = config["retention"]
    eps = float(config.get("eps", 1e-12))
    device = torch.device(str(train_cfg["device"]))
    configure_determinism(bool(train_cfg.get("deterministic", True)))
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(f"CUDA requested but unavailable: {device}")
    operator = str(params.operator).lower()
    if operator not in {"fedavg", "fedprox"}:
        raise ValueError("The development retention pilot supports FedAvg and FedProx")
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
    history = [global_vector.clone()]
    server_state: dict[str, Any] = {}
    server_cfg = config.get("server_optimizer", {})

    selection_probe, confirmation_probe = split_direction_safety_probe(
        data.control_probe,
        direction_fraction=float(probe_cfg.get("selection_fraction", 0.5)),
        seed=int(probe_cfg.get("direction_split_seed", 20260816)),
        labels=np.asarray(data.labels[data.probe_indices], dtype=np.int64),
    )
    selection_examples = _evaluation_examples(
        selection_probe,
        batch_size=int(probe_cfg.get("selection_batch_size", 256)),
        max_batches=probe_cfg.get("selection_max_batches"),
    )
    confirmation_examples = _evaluation_examples(
        confirmation_probe,
        batch_size=int(probe_cfg.get("confirmation_batch_size", 256)),
        max_batches=probe_cfg.get("confirmation_max_batches"),
    )

    opportunities = action_opportunity_rounds(params.rounds, refresh_cfg)
    opportunity_lookup = {round_index: index for index, round_index in enumerate(opportunities)}
    risk_history: list[float] = []
    candidate_budget = int(retention_cfg.get("candidate_budget", len(opportunities)))
    max_events = int(retention_cfg.get("max_events", 6))
    maximum_horizon = int(retention_cfg["maximum_horizon"])
    if maximum_horizon < 1:
        raise ValueError("retention.maximum_horizon must be positive")
    if params.rounds <= maximum_horizon:
        raise ValueError("round count must exceed the retention horizon")

    trace: list[dict[str, Any]] = []
    event_rows: list[dict[str, Any]] = []
    pending_natural_hashes: dict[int, list[str]] = {}
    next_eligible_round = 0
    candidates_used = 0
    compatibility_triggers = 0
    selection_passes = 0
    confirmation_passes = 0
    events_selected = 0
    main_local_steps = 0
    main_local_examples = 0
    branch_local_steps = 0
    branch_local_examples = 0
    selection_probe_examples = 0
    confirmation_probe_examples = 0
    audit_evaluations = 0
    all_schedule_match = True
    natural_main_match = True
    zero_delay_integrity = True
    max_natural_replay_error = 0.0
    max_refreshed_replay_error = 0.0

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
        natural_vector, natural_state, natural_step = _apply_stack(
            global_vector=global_vector,
            stack=messages["received_stack"],
            weights=messages["weights"],
            operator=operator,
            pre_state=server_state,
            server_cfg=server_cfg,
            eps=eps,
        )
        max_natural_replay_error = max(
            max_natural_replay_error,
            float(torch.linalg.norm(natural_vector - (global_vector + natural_step)).item()),
        )
        risk = compatibility_risk_score(
            innovation_stack=messages["innovation_stack"],
            received_stack=messages["received_stack"],
            innovation_mean=messages["innovation_mean"],
            received_mean=messages["received_mean"],
            stale_mean=messages["stale_mean"],
            stale_transverse=messages["stale_transverse"],
            weights=messages["weights"],
            natural_step=natural_step,
            observer_noise_relative=float(refresh_cfg["observer_noise_relative"]),
            eps=eps,
        )

        opportunity = round_index in opportunity_lookup
        eligible = bool(
            opportunity
            and round_index >= next_eligible_round
            and round_index + maximum_horizon < params.rounds
            and events_selected < max_events
        )
        triggered = False
        trigger_reason = "not_opportunity"
        selected = 0
        confirmed = 0
        selection_gain = float("nan")
        confirmation_gain = float("nan")
        if opportunity:
            if eligible:
                force_smoke = bool(retention_cfg.get("force_first_eligible", False))
                if force_smoke and candidates_used == 0:
                    triggered, trigger_reason = True, "smoke_forced_candidate"
                else:
                    triggered, trigger_reason = risk_budget_decision(
                        float(risk["compatibility_risk"]),
                        risk_history,
                        opportunity_index=opportunity_lookup[round_index],
                        total_opportunities=len(opportunities),
                        budget=candidate_budget,
                        used=candidates_used,
                        quantile=float(refresh_cfg.get("risk_quantile", 0.65)),
                        warmup=int(refresh_cfg.get("risk_warmup", 3)),
                        absolute_threshold=float(refresh_cfg.get("absolute_risk_threshold", 1.0)),
                    )
            elif round_index < next_eligible_round:
                trigger_reason = "nonoverlap_cooldown"
            elif events_selected >= max_events:
                trigger_reason = "event_quota_exhausted"
            else:
                trigger_reason = "insufficient_future_horizon"
            risk_history.append(float(risk["compatibility_risk"]))

        if triggered:
            candidates_used += 1
            compatibility_triggers += 1
            refreshed = _refreshed_stack(
                template=template,
                data=data,
                partitions=partitions,
                global_vector=global_vector,
                messages=messages,
                params=params,
                config=config,
                proximal_mu=proximal_mu,
                device=device,
            )
            zero_delay_integrity = zero_delay_integrity and bool(
                refreshed["zero_delay_rows_unchanged"]
            )
            refreshed_vector, refreshed_state, refreshed_step = _apply_stack(
                global_vector=global_vector,
                stack=refreshed["stack"],
                weights=messages["weights"],
                operator=operator,
                pre_state=server_state,
                server_cfg=server_cfg,
                eps=eps,
            )
            max_refreshed_replay_error = max(
                max_refreshed_replay_error,
                float(torch.linalg.norm(refreshed_vector - (global_vector + refreshed_step)).item()),
            )
            selection = _binary_refresh_selection(
                template=template,
                natural_vector=natural_vector,
                refreshed_vector=refreshed_vector,
                probe=selection_probe,
                batch_size=int(probe_cfg.get("selection_batch_size", 256)),
                max_batches=probe_cfg.get("selection_max_batches"),
                minimum_gain=float(refresh_cfg.get("minimum_selection_gain", 0.01)),
                device=device,
            )
            selection_probe_examples += 2 * selection_examples
            selection_gain = float(selection["gain"])
            selected = int(selection["selected_refresh"])
            selection_passes += selected
            if selected:
                confirmation = _binary_refresh_selection(
                    template=template,
                    natural_vector=natural_vector,
                    refreshed_vector=refreshed_vector,
                    probe=confirmation_probe,
                    batch_size=int(probe_cfg.get("confirmation_batch_size", 256)),
                    max_batches=probe_cfg.get("confirmation_max_batches"),
                    minimum_gain=float(refresh_cfg.get("minimum_confirmation_gain", 0.01)),
                    device=device,
                )
                confirmation_probe_examples += 2 * confirmation_examples
                confirmation_gain = float(confirmation["gain"])
                confirmed = int(confirmation["selected_refresh"])
                confirmation_passes += confirmed

            if confirmed:
                events_selected += 1
                next_eligible_round = round_index + maximum_horizon + 1
                common_history = [value.clone() for value in history]
                current_extra_examples = int(refreshed["extra_examples"])
                current_extra_steps = int(refreshed["extra_steps"])
                current_extra_uploads = int(refreshed["refreshed_clients"])
                branches: dict[str, dict[str, Any]] = {}
                for arm in RETENTION_ARMS:
                    is_natural = arm == "natural"
                    vector = natural_vector if is_natural else refreshed_vector
                    state = natural_state if is_natural else refreshed_state
                    branches[arm] = {
                        "vector": vector.clone(),
                        "server_state": copy.deepcopy(state),
                        "history": common_history + [vector.clone()],
                        "extra_refresh_examples": 0 if is_natural else current_extra_examples,
                        "extra_refresh_steps": 0 if is_natural else current_extra_steps,
                        "extra_uploads": 0 if is_natural else current_extra_uploads,
                    }
                identity = {
                    "dataset": dataset_name,
                    "model": model_name,
                    "seed": int(params.seed),
                    "operator": operator,
                    "scenario": params.scenario,
                    "event_id": events_selected,
                    "communication_round": round_index + 1,
                    "compatibility_risk": float(risk["compatibility_risk"]),
                    "selection_gain": selection_gain,
                    "confirmation_gain": confirmation_gain,
                    "delayed_clients_at_event": int(
                        sum(int(value) > 0 for value in messages["delays"])
                    ),
                }
                rollout_rows, integrity = _rollout_event(
                    identity=identity,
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
                event_rows.extend(rollout_rows)
                all_schedule_match = all_schedule_match and bool(integrity["schedule_match"])
                zero_delay_integrity = zero_delay_integrity and bool(
                    integrity["zero_delay_rows_unchanged"]
                )
                branch_local_steps += int(integrity["branch_local_steps"])
                branch_local_examples += int(integrity["branch_local_examples"])
                audit_evaluations += int(integrity["audit_evaluations"])
                for prediction in integrity["natural_hashes"]:
                    pending_natural_hashes.setdefault(
                        int(prediction["round_index"]), []
                    ).append(str(prediction["global_sha256"]))

        global_vector = natural_vector
        server_state = natural_state
        history.append(global_vector.clone())
        current_hash = _tensor_hash(global_vector)
        expected_hashes = pending_natural_hashes.pop(round_index, [])
        round_match = all(expected == current_hash for expected in expected_hashes)
        natural_main_match = natural_main_match and round_match
        trace.append({
            "dataset": dataset_name,
            "model": model_name,
            "seed": int(params.seed),
            "operator": operator,
            "scenario": params.scenario,
            "round": round_index,
            "communication_round": round_index + 1,
            "schedule_hash": messages["schedule_hash"],
            "action_opportunity": int(opportunity),
            "event_eligible": int(eligible),
            "compatibility_risk": float(risk["compatibility_risk"]),
            "triggered": int(triggered),
            "trigger_reason": trigger_reason,
            "selection_passed": selected,
            "confirmation_passed": confirmed,
            "selection_gain": selection_gain,
            "confirmation_gain": confirmation_gain,
            "event_selected": int(confirmed),
            "global_sha256": current_hash,
            "natural_rollout_predictions": len(expected_hashes),
            "natural_rollout_match": int(round_match),
        })

    final_audit_loss, final_audit_accuracy = _audit_loss_accuracy(
        template, global_vector, data, config, device
    )
    summary = {
        "dataset": dataset_name,
        "model": model_name,
        "seed": int(params.seed),
        "operator": operator,
        "scenario": params.scenario,
        "rounds": int(params.rounds),
        "maximum_horizon": maximum_horizon,
        "main_local_steps": main_local_steps,
        "main_local_examples": main_local_examples,
        "branch_local_steps": branch_local_steps,
        "branch_local_examples": branch_local_examples,
        "compatibility_triggers": compatibility_triggers,
        "selection_passes": selection_passes,
        "confirmation_passes": confirmation_passes,
        "events_selected": events_selected,
        "selection_probe_examples": selection_probe_examples,
        "confirmation_probe_examples": confirmation_probe_examples,
        "audit_evaluations": audit_evaluations,
        "branch_schedule_match": int(all_schedule_match),
        "natural_main_match": int(natural_main_match and not pending_natural_hashes),
        "zero_delay_rows_unchanged": int(zero_delay_integrity),
        "max_natural_replay_error": max_natural_replay_error,
        "max_refreshed_replay_error": max_refreshed_replay_error,
        "final_audit_loss": final_audit_loss,
        "final_audit_accuracy": final_audit_accuracy,
        "final_model_sha256": _tensor_hash(global_vector),
    }
    return summary, trace, event_rows
