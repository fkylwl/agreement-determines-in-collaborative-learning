from __future__ import annotations

import copy
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch

from .candidate_headroom import (
    CANDIDATE_EVENT_COLUMNS,
    CandidateHeadroomParams,
    _candidate_stack,
    _rollout_event,
)
from .experiment import CifarData, configure_determinism, flatten_parameters, seed_everything
from .horizon_branches import _apply_stack, _audit_loss_accuracy
from .model import make_cifar_model
from .phase_performance import _tensor_hash, split_direction_safety_probe
from .selective_refresh import _local_messages, _refreshed_stack, action_opportunity_rounds
from .shadow_commit import _per_example_losses, lower_confidence_bound, split_probe_shards
from .task_step_routing_v2 import compatibility_risk_score, risk_budget_decision


SELECTOR_CANDIDATES = ("natural", "delay_attenuation", "single_refresh")

SELECTOR_FIELDS = [
    "selection_candidate", "selection_mean_gain", "selection_se",
    "selection_lcb", "selection_cost_normalized_lcb",
    "confirmation_mean_gain", "confirmation_se", "confirmation_lcb",
    "selected_candidate", "selector_reason", "selector_abstained",
    "selection_probe_examples", "confirmation_probe_examples",
]

SELECTOR_EVENT_COLUMNS = CANDIDATE_EVENT_COLUMNS + SELECTOR_FIELDS


@dataclass(frozen=True)
class CandidateSelectorParams(CandidateHeadroomParams):
    pass


def choose_selection_candidate(
    statistics: dict[str, dict[str, float]],
    *,
    minimum_lcb: float,
) -> tuple[str, str]:
    eligible = [
        (name, values)
        for name, values in statistics.items()
        if name != "natural" and float(values["lcb"]) > float(minimum_lcb)
    ]
    if not eligible:
        return "natural", "selection_abstention"
    name, _ = max(
        eligible,
        key=lambda item: (
            float(item[1]["cost_normalized_lcb"]),
            float(item[1]["lcb"]),
            item[0],
        ),
    )
    return str(name), "selection_lcb_positive"


def _probe_settings(config: dict[str, Any], prefix: str) -> tuple[int, int | None]:
    probe_cfg = config["probe"]
    maximum = probe_cfg.get(f"{prefix}_max_batches")
    return int(probe_cfg.get(f"{prefix}_batch_size", 256)), (
        None if maximum is None else int(maximum)
    )


def _losses(
    *,
    template: torch.nn.Module,
    vector: torch.Tensor,
    probe: torch.utils.data.Dataset[Any],
    config: dict[str, Any],
    prefix: str,
    device: torch.device,
) -> np.ndarray:
    batch_size, max_batches = _probe_settings(config, prefix)
    return _per_example_losses(
        template=template,
        vector=vector,
        dataset=probe,
        batch_size=batch_size,
        max_batches=max_batches,
        device=device,
    )


def _selector_decision(
    *,
    template: torch.nn.Module,
    candidate_vectors: dict[str, tuple[torch.Tensor, dict[str, Any], torch.Tensor]],
    candidate_costs: dict[str, dict[str, int]],
    action_examples: int,
    selection_probe: torch.utils.data.Dataset[Any],
    confirmation_probe: torch.utils.data.Dataset[Any],
    config: dict[str, Any],
    device: torch.device,
) -> dict[str, Any]:
    selector_cfg = config["candidate_selector"]
    z_value = float(selector_cfg.get("z_value", 1.645))
    minimum_lcb = float(selector_cfg.get("minimum_lcb", 0.0))
    natural_vector = candidate_vectors["natural"][0]
    natural_selection = _losses(
        template=template, vector=natural_vector, probe=selection_probe,
        config=config, prefix="selection", device=device,
    )
    selection_statistics: dict[str, dict[str, float]] = {}
    selection_evaluations = 1
    for candidate in SELECTOR_CANDIDATES:
        if candidate == "natural":
            selection_statistics[candidate] = {
                "mean": 0.0, "se": 0.0, "lcb": 0.0, "cost_normalized_lcb": 0.0,
            }
            continue
        candidate_losses = _losses(
            template=template, vector=candidate_vectors[candidate][0],
            probe=selection_probe, config=config, prefix="selection", device=device,
        )
        selection_evaluations += 1
        mean, se, lcb = lower_confidence_bound(
            natural_selection - candidate_losses, z_value
        )
        overhead = (
            float(candidate_costs[candidate]["extra_refresh_examples"])
            / max(1.0, float(action_examples))
        )
        selection_statistics[candidate] = {
            "mean": mean,
            "se": se,
            "lcb": lcb,
            "cost_normalized_lcb": float(lcb / (1.0 + overhead)),
        }
    suggestion, reason = choose_selection_candidate(
        selection_statistics, minimum_lcb=minimum_lcb
    )
    confirmation_mean = 0.0
    confirmation_se = 0.0
    confirmation_lcb = 0.0
    confirmation_evaluations = 0
    selected = suggestion
    if suggestion != "natural":
        natural_confirmation = _losses(
            template=template, vector=natural_vector, probe=confirmation_probe,
            config=config, prefix="confirmation", device=device,
        )
        selected_confirmation = _losses(
            template=template, vector=candidate_vectors[suggestion][0],
            probe=confirmation_probe, config=config, prefix="confirmation", device=device,
        )
        confirmation_evaluations = 2
        confirmation_mean, confirmation_se, confirmation_lcb = lower_confidence_bound(
            natural_confirmation - selected_confirmation, z_value
        )
        if confirmation_lcb <= minimum_lcb:
            selected = "natural"
            reason = "confirmation_abstention"
        else:
            reason = "confirmed_candidate"
    chosen = selection_statistics[suggestion]
    return {
        "selection_candidate": suggestion,
        "selection_mean_gain": float(chosen["mean"]),
        "selection_se": float(chosen["se"]),
        "selection_lcb": float(chosen["lcb"]),
        "selection_cost_normalized_lcb": float(chosen["cost_normalized_lcb"]),
        "confirmation_mean_gain": float(confirmation_mean),
        "confirmation_se": float(confirmation_se),
        "confirmation_lcb": float(confirmation_lcb),
        "selected_candidate": selected,
        "selector_reason": reason,
        "selector_abstained": int(selected == "natural"),
        "selection_probe_examples": int(len(natural_selection) * selection_evaluations),
        "confirmation_probe_examples": int(
            len(confirmation_probe) * confirmation_evaluations
        ),
    }


def run_candidate_selector_cifar(
    *,
    data: CifarData,
    partitions: list[np.ndarray],
    params: CandidateSelectorParams,
    config: dict[str, Any],
) -> tuple[dict[str, Any], list[dict[str, Any]], list[dict[str, Any]]]:
    seed_everything(params.seed)
    train_cfg = config["training"]
    controller_cfg = config["candidate_controller"]
    selector_cfg = config["candidate_selector"]
    headroom_cfg = config["candidate_headroom"]
    eps = float(config.get("eps", 1e-12))
    device = torch.device(str(train_cfg["device"]))
    configure_determinism(bool(train_cfg.get("deterministic", True)))
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(f"CUDA requested but unavailable: {device}")
    operator = str(params.operator).lower()
    if operator not in {"fedavg", "fedprox"}:
        raise ValueError("Candidate selector supports FedAvg and FedProx")
    configured_candidates = tuple(selector_cfg.get("candidates", SELECTOR_CANDIDATES))
    if configured_candidates != SELECTOR_CANDIDATES:
        raise ValueError("Candidate selector set differs from the frozen protocol")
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

    budget = int(headroom_cfg["max_events"])
    selection_pool, confirmation_pool = split_direction_safety_probe(
        data.control_probe,
        direction_fraction=float(config["probe"].get("selection_fraction", 0.5)),
        seed=int(config["probe"].get("split_seed", 2026082105)),
        labels=np.asarray(data.labels[data.probe_indices], dtype=np.int64),
    )
    selection_shards = split_probe_shards(
        selection_pool, shards=budget,
        seed=int(config["probe"].get("selection_shard_seed", 2026082106)),
    )
    confirmation_shards = split_probe_shards(
        confirmation_pool, shards=budget,
        seed=int(config["probe"].get("confirmation_shard_seed", 2026082107)),
    )
    control_split_overlap = len(
        set(int(value) for value in selection_pool.indices).intersection(
            int(value) for value in confirmation_pool.indices
        )
    )
    control_audit_overlap = len(
        set(int(value) for value in data.probe_indices).intersection(
            int(value) for value in data.audit_indices
        )
    )

    opportunities = action_opportunity_rounds(params.rounds, controller_cfg)
    lookup = {round_index: index for index, round_index in enumerate(opportunities)}
    risk_history: list[float] = []
    maximum_horizon = int(headroom_cfg["horizon"])
    next_eligible_round = 0
    events_selected = 0
    compatibility_triggers = 0
    main_local_steps = 0
    main_local_examples = 0
    branch_local_steps = 0
    branch_local_examples = 0
    selection_probe_examples = 0
    confirmation_probe_examples = 0
    candidate_refresh_examples = 0
    candidate_refresh_steps = 0
    candidate_refresh_uploads = 0
    selected_nonnatural = 0
    max_natural_error = 0.0
    max_candidate_error = 0.0
    schedule_match_all = True
    pending_hashes: dict[int, list[str]] = {}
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
            innovation_stack=messages["innovation_stack"],
            received_stack=messages["received_stack"],
            innovation_mean=messages["innovation_mean"],
            received_mean=messages["received_mean"],
            stale_mean=messages["stale_mean"],
            stale_transverse=messages["stale_transverse"],
            weights=messages["weights"], natural_step=natural_step,
            observer_noise_relative=float(controller_cfg["observer_noise_relative"]),
            eps=eps,
        )
        opportunity = round_index in lookup
        trigger = False
        trigger_reason = "not_opportunity"
        if (
            opportunity and round_index >= next_eligible_round
            and round_index + maximum_horizon < params.rounds
            and events_selected < budget
        ):
            trigger, trigger_reason = risk_budget_decision(
                float(risk["compatibility_risk"]), risk_history,
                opportunity_index=lookup[round_index],
                total_opportunities=len(opportunities), budget=budget,
                used=events_selected,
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
        event_choice = ""
        if trigger:
            compatibility_triggers += 1
            refreshed = _refreshed_stack(
                template=template, data=data, partitions=partitions,
                global_vector=global_vector, messages=messages, params=params,
                config=config, proximal_mu=proximal_mu, device=device,
            )
            candidate_refresh_examples += int(refreshed["extra_examples"])
            candidate_refresh_steps += int(refreshed["extra_steps"])
            candidate_refresh_uploads += int(refreshed["refreshed_clients"])
            candidate_stacks = {
                candidate: _candidate_stack(
                    candidate, messages=messages, refreshed=refreshed
                )
                for candidate in SELECTOR_CANDIDATES
            }
            candidate_vectors: dict[
                str, tuple[torch.Tensor, dict[str, Any], torch.Tensor]
            ] = {}
            for candidate, (stack, weights, _) in candidate_stacks.items():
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
            decision = _selector_decision(
                template=template, candidate_vectors=candidate_vectors,
                candidate_costs={name: value[2] for name, value in candidate_stacks.items()},
                action_examples=int(messages["local_examples"]),
                selection_probe=selection_shards[events_selected],
                confirmation_probe=confirmation_shards[events_selected],
                config=config, device=device,
            )
            selection_probe_examples += int(decision["selection_probe_examples"])
            confirmation_probe_examples += int(decision["confirmation_probe_examples"])
            selected_nonnatural += int(decision["selected_candidate"] != "natural")
            event_choice = str(decision["selected_candidate"])
            branches = {}
            for candidate in SELECTOR_CANDIDATES:
                vector, state, _ = candidate_vectors[candidate]
                cost = candidate_stacks[candidate][2]
                branches[candidate] = {
                    "vector": vector.clone(),
                    "server_state": copy.deepcopy(state),
                    "history": [value.clone() for value in history] + [vector.clone()],
                    "extra_refresh_examples": cost["extra_refresh_examples"],
                    "extra_refresh_steps": cost["extra_refresh_steps"],
                    "extra_refresh_uploads": cost["extra_refresh_uploads"],
                    "local_steps": 0, "local_examples": 0,
                }
            identity = {
                "dataset": dataset_name, "model": model_name,
                "seed": int(params.seed), "operator": operator,
                "scenario": params.scenario, "event_id": events_selected + 1,
                "communication_round": round_index + 1,
                "compatibility_risk": float(risk["compatibility_risk"]),
                "delayed_clients": int(sum(int(value) > 0 for value in messages["delays"])),
                **decision,
            }
            rollout_rows, integrity = _rollout_event(
                identity=identity, branches=branches, template=template, data=data,
                partitions=partitions, params=params, config=config,
                event_round_index=round_index,
                action_examples=int(messages["local_examples"]),
                proximal_mu=proximal_mu, device=device, eps=eps,
            )
            events.extend(rollout_rows)
            schedule_match_all = schedule_match_all and bool(integrity["schedule_match"])
            branch_local_steps += int(integrity["local_steps"])
            branch_local_examples += int(integrity["local_examples"])
            for prediction in integrity["natural_hashes"]:
                pending_hashes.setdefault(int(prediction["round_index"]), []).append(
                    str(prediction["global_sha256"])
                )
            events_selected += 1
            event_selected = 1
            next_eligible_round = round_index + maximum_horizon + 1

        global_vector = natural_vector
        server_state = natural_state
        history.append(global_vector.clone())
        current_hash = _tensor_hash(global_vector)
        expected = pending_hashes.pop(round_index, [])
        natural_match = all(value == current_hash for value in expected)
        trace.append({
            "dataset": dataset_name, "model": model_name, "seed": int(params.seed),
            "operator": operator, "scenario": params.scenario,
            "round": round_index, "communication_round": round_index + 1,
            "schedule_hash": messages["schedule_hash"],
            "action_opportunity": int(opportunity),
            "compatibility_risk": float(risk["compatibility_risk"]),
            "triggered": int(trigger), "trigger_reason": trigger_reason,
            "event_selected": event_selected, "selected_candidate": event_choice,
            "global_sha256": current_hash,
            "natural_rollout_predictions": len(expected),
            "natural_rollout_match": int(natural_match),
        })

    final_loss, final_accuracy = _audit_loss_accuracy(
        template, global_vector, data, config, device
    )
    summary = {
        "dataset": dataset_name, "model": model_name, "seed": int(params.seed),
        "operator": operator, "scenario": params.scenario,
        "rounds": int(params.rounds), "horizon": maximum_horizon,
        "compatibility_triggers": compatibility_triggers,
        "events_selected": events_selected,
        "selected_nonnatural": selected_nonnatural,
        "main_local_steps": main_local_steps,
        "main_local_examples": main_local_examples,
        "branch_local_steps": branch_local_steps,
        "branch_local_examples": branch_local_examples,
        "selection_probe_examples": selection_probe_examples,
        "confirmation_probe_examples": confirmation_probe_examples,
        "candidate_refresh_examples": candidate_refresh_examples,
        "candidate_refresh_steps": candidate_refresh_steps,
        "candidate_refresh_uploads": candidate_refresh_uploads,
        "candidate_count": len(SELECTOR_CANDIDATES),
        "control_split_overlap": control_split_overlap,
        "control_audit_overlap": control_audit_overlap,
        "branch_schedule_match": int(schedule_match_all),
        "natural_main_match": int(
            not pending_hashes and all(int(row["natural_rollout_match"]) for row in trace)
        ),
        "max_natural_replay_error": max_natural_error,
        "max_candidate_replay_error": max_candidate_error,
        "final_audit_loss": float(final_loss),
        "final_audit_accuracy": float(final_accuracy),
        "final_model_sha256": _tensor_hash(global_vector),
    }
    return summary, trace, events
