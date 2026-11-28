from __future__ import annotations

import copy
import math
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch

from .experiment import CifarData, configure_determinism, flatten_parameters, seed_everything
from .horizon_branches import _apply_stack, _audit_loss_accuracy
from .model import make_cifar_model
from .phase_performance import _tensor_hash, _weighted_mean
from .selective_refresh import (
    _local_messages,
    _refreshed_stack,
    action_opportunity_rounds,
)
from .task_step_routing_v2 import compatibility_risk_score, risk_budget_decision


CANDIDATE_ARMS = ("natural", "delay_attenuation", "centered_reliability", "single_refresh")

CANDIDATE_EVENT_COLUMNS = [
    "dataset", "model", "seed", "operator", "scenario", "event_id",
    "communication_round", "compatibility_risk", "delayed_clients",
    "candidate", "horizon", "audit_loss", "natural_audit_loss",
    "audit_accuracy", "natural_audit_accuracy", "retained_loss_gain",
    "discounted_cumulative_gain", "extra_refresh_examples", "extra_refresh_steps",
    "extra_refresh_uploads", "action_cost_fraction", "cost_normalized_terminal_gain",
    "cost_normalized_cumulative_gain", "branch_schedule_match", "natural_main_match",
]


@dataclass(frozen=True)
class CandidateHeadroomParams:
    scenario: str
    seed: int
    dirichlet_alpha: float
    learning_rate: float
    local_epochs: int
    client_fraction: float
    delay: int
    rounds: int
    operator: str


def discounted_cumulative(values: list[float], discount: float) -> float:
    if not 0.0 < float(discount) <= 1.0:
        raise ValueError("discount must lie in (0, 1]")
    return float(sum(float(discount) ** i * float(v) for i, v in enumerate(values)))


def cost_normalized_gain(gain: float, extra_examples: int, action_examples: int) -> float:
    """Normalize value by the extra refresh-example overhead.

    The denominator is dimensionless and uses the matched natural action round,
    so this diagnostic does not introduce an arbitrary loss-unit penalty.
    ``gain`` remains the primary scientific quantity; this is a secondary
    cost-aware summary for comparing actions with different refresh burdens.
    """
    overhead = max(0.0, float(extra_examples)) / max(1.0, float(action_examples))
    return float(gain / (1.0 + overhead))


def candidate_weights(
    candidate: str,
    base_weights: torch.Tensor,
    received_stack: torch.Tensor,
    delays: list[int],
    eps: float,
) -> torch.Tensor:
    if candidate not in CANDIDATE_ARMS:
        raise ValueError(f"Unknown candidate: {candidate}")
    if candidate == "natural":
        # Preserve the production action bit for bit.  Re-normalizing weights
        # whose floating-point sum is only approximately one creates a small
        # but accumulating mismatch between the Natural rollout and main run.
        return base_weights.clone()
    weights = base_weights.view(-1).clone()
    if candidate == "delay_attenuation":
        factors = torch.as_tensor(
            [1.0 / (1.0 + int(delay)) for delay in delays],
            dtype=weights.dtype,
            device=weights.device,
        )
        weights = weights * factors
    elif candidate == "centered_reliability":
        mean = _weighted_mean(received_stack, base_weights)
        residual_norm = torch.linalg.norm(received_stack - mean.view(1, -1), dim=1)
        scale = torch.median(residual_norm).item()
        scale = max(float(scale), float(eps))
        weights = weights * torch.exp(-residual_norm / scale)
    if float(weights.sum().item()) <= float(eps):
        return base_weights.clone()
    return (weights / weights.sum()).view(-1, 1)


def _candidate_stack(
    candidate: str,
    *,
    messages: dict[str, Any],
    refreshed: dict[str, Any] | None,
) -> tuple[torch.Tensor, torch.Tensor, dict[str, int]]:
    if candidate == "single_refresh":
        if refreshed is None:
            raise ValueError("single_refresh requires a refreshed stack")
        return (
            refreshed["stack"],
            messages["weights"],
            {
                "extra_refresh_examples": int(refreshed["extra_examples"]),
                "extra_refresh_steps": int(refreshed["extra_steps"]),
                "extra_refresh_uploads": int(refreshed["refreshed_clients"]),
            },
        )
    return (
        messages["received_stack"],
        candidate_weights(
            candidate,
            messages["weights"],
            messages["received_stack"],
            messages["delays"],
            1e-12,
        ),
        {"extra_refresh_examples": 0, "extra_refresh_steps": 0, "extra_refresh_uploads": 0},
    )


def _advance_branch(
    *,
    branch: dict[str, Any],
    template: torch.nn.Module,
    data: CifarData,
    partitions: list[np.ndarray],
    params: CandidateHeadroomParams,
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
    branch["local_steps"] += int(messages["local_steps"])
    branch["local_examples"] += int(messages["local_examples"])
    return {
        "schedule_hash": messages["schedule_hash"],
        "local_steps": int(messages["local_steps"]),
        "local_examples": int(messages["local_examples"]),
        "step_hash": _tensor_hash(step),
    }


def _rollout_event(
    *,
    identity: dict[str, Any],
    branches: dict[str, dict[str, Any]],
    template: torch.nn.Module,
    data: CifarData,
    partitions: list[np.ndarray],
    params: CandidateHeadroomParams,
    config: dict[str, Any],
    event_round_index: int,
    action_examples: int,
    proximal_mu: float,
    device: torch.device,
    eps: float,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    cfg = config["candidate_headroom"]
    maximum_horizon = int(cfg["horizon"])
    discount = float(cfg.get("discount", 0.95))
    candidates = tuple(branches)
    if "natural" not in candidates:
        raise ValueError("Candidate rollout requires a Natural branch")
    losses = {candidate: [] for candidate in candidates}
    accuracies = {candidate: [] for candidate in candidates}
    rows: list[dict[str, Any]] = []
    schedule_match = True
    natural_hashes: list[dict[str, Any]] = []
    local_steps = 0
    local_examples = 0
    for horizon in range(maximum_horizon + 1):
        if horizon > 0:
            records = {
                candidate: _advance_branch(
                    branch=branch,
                    template=template,
                    data=data,
                    partitions=partitions,
                    params=params,
                    config=config,
                    round_index=event_round_index + horizon,
                    proximal_mu=proximal_mu,
                    device=device,
                    eps=eps,
                )
                for candidate, branch in branches.items()
            }
            schedule_match = schedule_match and len(
                {record["schedule_hash"] for record in records.values()}
            ) == 1
            schedule_match = schedule_match and len(
                {record["local_steps"] for record in records.values()}
            ) == 1
            local_steps += sum(int(record["local_steps"]) for record in records.values())
            local_examples += sum(int(record.get("local_examples", 0)) for record in records.values())
        for candidate, branch in branches.items():
            loss, accuracy = _audit_loss_accuracy(
                template, branch["vector"], data, config, device
            )
            losses[candidate].append(float(loss))
            accuracies[candidate].append(float(accuracy))
        natural_loss = losses["natural"][-1]
        natural_accuracy = accuracies["natural"][-1]
        natural_hashes.append({
            "round_index": event_round_index + horizon,
            "global_sha256": _tensor_hash(branches["natural"]["vector"]),
            "vector": branches["natural"]["vector"].detach().cpu().clone(),
        })
        for candidate in candidates:
            gains = [
                natural - value
                for natural, value in zip(losses["natural"], losses[candidate], strict=True)
            ]
            branch = branches[candidate]
            rows.append({
                **identity,
                "candidate": candidate,
                "horizon": horizon,
                "audit_loss": losses[candidate][-1],
                "natural_audit_loss": natural_loss,
                "audit_accuracy": accuracies[candidate][-1],
                "natural_audit_accuracy": natural_accuracy,
                "retained_loss_gain": gains[-1],
                "discounted_cumulative_gain": discounted_cumulative(gains, discount),
                "extra_refresh_examples": int(branch["extra_refresh_examples"]),
                "extra_refresh_steps": int(branch["extra_refresh_steps"]),
                "extra_refresh_uploads": int(branch["extra_refresh_uploads"]),
                "action_cost_fraction": (
                    max(0.0, float(branch["extra_refresh_examples"]))
                    / max(1.0, float(action_examples))
                ),
                "cost_normalized_terminal_gain": cost_normalized_gain(
                    gains[-1], branch["extra_refresh_examples"], action_examples
                ),
                "cost_normalized_cumulative_gain": cost_normalized_gain(
                    discounted_cumulative(gains, discount),
                    branch["extra_refresh_examples"],
                    action_examples,
                ),
                "branch_schedule_match": int(schedule_match),
                # The production-vs-rollout equality is checked after the
                # main trajectory reaches each predicted round.  This row
                # records the branch construction; the summary-level flag is
                # the authoritative integrity result.
                "natural_main_match": 1,
            })
    return rows, {
        "schedule_match": int(schedule_match),
        "local_steps": local_steps,
        "local_examples": local_examples,
        "natural_hashes": natural_hashes,
    }


def run_candidate_headroom_cifar(
    *,
    data: CifarData,
    partitions: list[np.ndarray],
    params: CandidateHeadroomParams,
    config: dict[str, Any],
) -> tuple[dict[str, Any], list[dict[str, Any]], list[dict[str, Any]]]:
    seed_everything(params.seed)
    cfg = config["candidate_headroom"]
    train_cfg = config["training"]
    controller_cfg = config["candidate_controller"]
    eps = float(config.get("eps", 1e-12))
    device = torch.device(str(train_cfg["device"]))
    configure_determinism(bool(train_cfg.get("deterministic", True)))
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(f"CUDA requested but unavailable: {device}")
    operator = str(params.operator).lower()
    if operator not in {"fedavg", "fedprox"}:
        raise ValueError("Candidate headroom supports FedAvg and FedProx")
    proximal_mu = (
        float(config.get("federated", {}).get("fedprox_mu", 0.01))
        if operator == "fedprox" else 0.0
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
    opportunities = action_opportunity_rounds(params.rounds, controller_cfg)
    lookup = {round_index: index for index, round_index in enumerate(opportunities)}
    risk_history: list[float] = []
    maximum_horizon = int(cfg["horizon"])
    budget = int(cfg["max_events"])
    next_eligible_round = 0
    events_selected = 0
    compatibility_triggers = 0
    main_local_steps = 0
    main_local_examples = 0
    branch_local_steps = 0
    branch_local_examples = 0
    max_natural_error = 0.0
    max_candidate_error = 0.0
    max_natural_replay_abs_error = 0.0
    max_natural_replay_rel_error = 0.0
    exact_natural_replay_match = True
    numerical_natural_replay_match = True
    schedule_match_all = True
    pending_hashes: dict[int, list[dict[str, Any]]] = {}
    trace: list[dict[str, Any]] = []
    events: list[dict[str, Any]] = []
    for round_index in range(params.rounds):
        messages = _local_messages(
            template=template, data=data, partitions=partitions,
            global_vector=global_vector, history=history, params=params,
            config=config, round_index=round_index, proximal_mu=proximal_mu,
            device=device,
        )
        main_local_steps += int(messages["local_steps"])
        main_local_examples += int(messages["local_examples"])
        natural_vector, natural_state, natural_step = _apply_stack(
            global_vector=global_vector, stack=messages["received_stack"],
            weights=messages["weights"], operator=operator,
            pre_state=server_state, server_cfg=config.get("server_optimizer", {}), eps=eps,
        )
        max_natural_error = max(
            max_natural_error,
            float(torch.linalg.norm(natural_vector - (global_vector + natural_step)).item()),
        )
        risk = compatibility_risk_score(
            innovation_stack=messages["innovation_stack"], received_stack=messages["received_stack"],
            innovation_mean=messages["innovation_mean"], received_mean=messages["received_mean"],
            stale_mean=messages["stale_mean"], stale_transverse=messages["stale_transverse"],
            weights=messages["weights"], natural_step=natural_step,
            observer_noise_relative=float(controller_cfg["observer_noise_relative"]), eps=eps,
        )
        opportunity = round_index in lookup
        trigger = False
        trigger_reason = "not_opportunity"
        if opportunity and round_index >= next_eligible_round and round_index + maximum_horizon < params.rounds and events_selected < budget:
            trigger, trigger_reason = risk_budget_decision(
                float(risk["compatibility_risk"]), risk_history,
                opportunity_index=lookup[round_index], total_opportunities=len(opportunities),
                budget=budget, used=events_selected,
                quantile=float(controller_cfg.get("risk_quantile", 0.65)),
                warmup=int(controller_cfg.get("risk_warmup", 10)),
                absolute_threshold=float(controller_cfg.get("absolute_risk_threshold", 1.0)),
            )
        elif opportunity and round_index < next_eligible_round:
            trigger_reason = "cooldown"
        elif opportunity and events_selected >= budget:
            trigger_reason = "event_budget_exhausted"
        elif opportunity:
            trigger_reason = "insufficient_future_horizon"
        if opportunity:
            risk_history.append(float(risk["compatibility_risk"]))
        event_selected = 0
        if trigger:
            compatibility_triggers += 1
            refreshed = _refreshed_stack(
                template=template, data=data, partitions=partitions,
                global_vector=global_vector, messages=messages, params=params,
                config=config, proximal_mu=proximal_mu, device=device,
            )
            candidate_stacks: dict[str, tuple[torch.Tensor, torch.Tensor, dict[str, int]]] = {}
            for candidate in CANDIDATE_ARMS:
                candidate_stacks[candidate] = _candidate_stack(
                    candidate, messages=messages, refreshed=refreshed
                )
            candidate_vectors: dict[str, tuple[torch.Tensor, dict[str, Any], torch.Tensor]] = {}
            for candidate, (stack, weights, cost) in candidate_stacks.items():
                vector, state, step = _apply_stack(
                    global_vector=global_vector, stack=stack, weights=weights,
                    operator=operator, pre_state=server_state,
                    server_cfg=config.get("server_optimizer", {}), eps=eps,
                )
                candidate_vectors[candidate] = (vector, state, step)
                max_candidate_error = max(
                    max_candidate_error,
                    float(torch.linalg.norm(vector - (global_vector + step)).item()),
                )
            branches = {}
            for candidate in CANDIDATE_ARMS:
                vector, state, _ = candidate_vectors[candidate]
                cost = candidate_stacks[candidate][2]
                branches[candidate] = {
                    "vector": vector.clone(),
                    "server_state": copy.deepcopy(state),
                    "history": [value.clone() for value in history] + [vector.clone()],
                    "extra_refresh_examples": cost["extra_refresh_examples"],
                    "extra_refresh_steps": cost["extra_refresh_steps"],
                    "extra_refresh_uploads": cost["extra_refresh_uploads"],
                    "local_steps": 0,
                    "local_examples": 0,
                }
            identity = {
                "dataset": dataset_name, "model": model_name, "seed": int(params.seed),
                "operator": operator, "scenario": params.scenario,
                "event_id": events_selected + 1,
                "communication_round": round_index + 1,
                "compatibility_risk": float(risk["compatibility_risk"]),
                "delayed_clients": int(sum(int(value) > 0 for value in messages["delays"])),
            }
            rollout_rows, integrity = _rollout_event(
                identity=identity, branches=branches, template=template, data=data,
                partitions=partitions, params=params, config=config,
                event_round_index=round_index,
                action_examples=int(messages["local_examples"]),
                proximal_mu=proximal_mu,
                device=device, eps=eps,
            )
            events.extend(rollout_rows)
            schedule_match_all = schedule_match_all and bool(integrity["schedule_match"])
            branch_local_steps += int(integrity["local_steps"])
            branch_local_examples += int(integrity["local_examples"])
            for prediction in integrity["natural_hashes"]:
                pending_hashes.setdefault(int(prediction["round_index"]), []).append(prediction)
            events_selected += 1
            event_selected = 1
            next_eligible_round = round_index + maximum_horizon + 1
        global_vector = natural_vector
        server_state = natural_state
        history.append(global_vector.clone())
        current_hash = _tensor_hash(global_vector)
        expected = pending_hashes.pop(round_index, [])
        current_cpu = global_vector.detach().cpu()
        exact_match = all(
            str(prediction["global_sha256"]) == current_hash
            for prediction in expected
        )
        natural_match = True
        replay_abs_error = 0.0
        replay_rel_error = 0.0
        for prediction in expected:
            difference = (prediction["vector"] - current_cpu).abs()
            replay_abs_error = max(replay_abs_error, float(difference.max().item()))
            denominator = prediction["vector"].abs().maximum(current_cpu.abs())
            replay_rel_error = max(
                replay_rel_error,
                float((difference / denominator.clamp_min(1e-12)).max().item()),
            )
            natural_match = natural_match and bool(
                torch.allclose(
                    prediction["vector"], current_cpu, rtol=1e-5, atol=1e-7
                )
            )
        max_natural_replay_abs_error = max(
            max_natural_replay_abs_error, replay_abs_error
        )
        max_natural_replay_rel_error = max(
            max_natural_replay_rel_error, replay_rel_error
        )
        exact_natural_replay_match = exact_natural_replay_match and exact_match
        numerical_natural_replay_match = (
            numerical_natural_replay_match and natural_match
        )
        trace.append({
            "dataset": dataset_name, "model": model_name, "seed": int(params.seed),
            "operator": operator, "scenario": params.scenario,
            "round": round_index, "communication_round": round_index + 1,
            "schedule_hash": messages["schedule_hash"],
            "action_opportunity": int(opportunity), "compatibility_risk": float(risk["compatibility_risk"]),
            "triggered": int(trigger), "trigger_reason": trigger_reason,
            "event_selected": event_selected, "global_sha256": current_hash,
            "natural_rollout_predictions": len(expected),
            "natural_rollout_exact_match": int(exact_match),
            "natural_replay_max_abs_error": replay_abs_error,
            "natural_replay_max_rel_error": replay_rel_error,
            "natural_rollout_match": int(natural_match),
        })
    final_loss, final_accuracy = _audit_loss_accuracy(template, global_vector, data, config, device)
    summary = {
        "dataset": dataset_name, "model": model_name, "seed": int(params.seed),
        "operator": operator, "scenario": params.scenario, "rounds": int(params.rounds),
        "horizon": maximum_horizon, "compatibility_triggers": compatibility_triggers,
        "events_selected": events_selected, "main_local_steps": main_local_steps,
        "main_local_examples": main_local_examples, "branch_local_steps": branch_local_steps,
        "branch_local_examples": branch_local_examples, "candidate_count": len(CANDIDATE_ARMS),
        "branch_schedule_match": int(schedule_match_all),
        "natural_main_match": int(exact_natural_replay_match and not pending_hashes),
        "natural_replay_exact_match": int(exact_natural_replay_match and not pending_hashes),
        "natural_replay_numerical_match": int(
            numerical_natural_replay_match and not pending_hashes
        ),
        "max_natural_replay_abs_error": max_natural_replay_abs_error,
        "max_natural_replay_rel_error": max_natural_replay_rel_error,
        "max_natural_replay_error": max_natural_error,
        "max_candidate_replay_error": max_candidate_error,
        "final_audit_loss": float(final_loss), "final_audit_accuracy": float(final_accuracy),
        "final_model_sha256": _tensor_hash(global_vector),
    }
    return summary, trace, events
