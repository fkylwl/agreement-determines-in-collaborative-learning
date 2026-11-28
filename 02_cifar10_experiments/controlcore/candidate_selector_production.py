from __future__ import annotations

import copy
from dataclasses import dataclass
import hashlib
from typing import Any

import numpy as np
import torch

from .candidate_headroom import _candidate_stack
from .candidate_selector import (
    CandidateSelectorParams,
    SELECTOR_CANDIDATES,
    _selector_decision,
)
from .experiment import (
    CifarData,
    configure_determinism,
    evaluate,
    flatten_parameters,
    seed_everything,
)
from .horizon_branches import _apply_stack, _audit_loss_accuracy
from .model import make_cifar_model
from .phase_performance import _evaluation_examples, _tensor_hash, split_direction_safety_probe
from .selective_refresh import _local_messages, _refreshed_stack, action_opportunity_rounds
from .shadow_commit import split_probe_shards
from .task_step_routing_v2 import compatibility_risk_score, risk_budget_decision


PRODUCTION_ARMS = (
    "natural_baseline",
    "fixed_refresh",
    "matched_random_candidate",
    "task_sensitive_selector",
)

PRODUCTION_EVENT_COLUMNS = [
    "dataset", "model", "seed", "operator", "scenario", "arm",
    "event_id", "communication_round", "compatibility_risk",
    "delayed_clients", "selection_candidate", "selection_lcb",
    "confirmation_lcb", "selected_candidate", "selector_reason",
    "audit_natural_loss", "audit_selected_loss", "audit_gain",
    "audit_beneficial", "audit_harmful", "candidate_refresh_examples",
    "candidate_refresh_steps", "candidate_refresh_uploads",
    "selection_probe_examples", "confirmation_probe_examples",
]


@dataclass(frozen=True)
class CandidateSelectorProductionParams(CandidateSelectorParams):
    arm: str


def frozen_random_candidate(
    *, seed: int, operator: str, scenario: str, event_index: int
) -> str:
    payload = f"{seed}:{operator}:{scenario}:{event_index}:candidate-random-v1"
    value = int.from_bytes(
        hashlib.sha256(payload.encode("ascii")).digest()[:8], "little"
    ) % 16
    if value < 7:
        return "natural"
    if value < 12:
        return "delay_attenuation"
    return "single_refresh"


def _validation_settings(config: dict[str, Any]) -> tuple[int, int | None]:
    evaluation = config["evaluation"]
    maximum = evaluation.get("max_validation_batches")
    return int(evaluation.get("batch_size", 256)), (
        None if maximum is None else int(maximum)
    )


def run_candidate_selector_production_cifar(
    *,
    data: CifarData,
    partitions: list[np.ndarray],
    params: CandidateSelectorProductionParams,
    config: dict[str, Any],
) -> tuple[dict[str, Any], list[dict[str, Any]], list[dict[str, Any]]]:
    seed_everything(params.seed)
    if params.arm not in PRODUCTION_ARMS:
        raise ValueError(f"Unsupported production arm: {params.arm}")
    train_cfg = config["training"]
    eval_cfg = config["evaluation"]
    probe_cfg = config["probe"]
    controller_cfg = config["candidate_controller"]
    production_cfg = config["candidate_production"]
    eps = float(config.get("eps", 1e-12))
    device = torch.device(str(train_cfg["device"]))
    configure_determinism(bool(train_cfg.get("deterministic", True)))
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(f"CUDA requested but unavailable: {device}")
    operator = str(params.operator).lower()
    if operator not in {"fedavg", "fedprox"}:
        raise ValueError("Production selector supports FedAvg and FedProx")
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

    budget = int(production_cfg["max_events"])
    cooldown = int(production_cfg.get("cooldown", 10))
    selection_pool, confirmation_pool = split_direction_safety_probe(
        data.control_probe,
        direction_fraction=float(probe_cfg.get("selection_fraction", 0.5)),
        seed=int(probe_cfg.get("split_seed", 2026082105)),
        labels=np.asarray(data.labels[data.probe_indices], dtype=np.int64),
    )
    selection_shards = split_probe_shards(
        selection_pool, shards=budget,
        seed=int(probe_cfg.get("selection_shard_seed", 2026082106)),
    )
    confirmation_shards = split_probe_shards(
        confirmation_pool, shards=budget,
        seed=int(probe_cfg.get("confirmation_shard_seed", 2026082107)),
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
    audit_examples = _evaluation_examples(
        data.audit_probe,
        batch_size=int(probe_cfg.get("audit_batch_size", 256)),
        max_batches=(
            None if probe_cfg.get("audit_max_batches") is None
            else int(probe_cfg["audit_max_batches"])
        ),
    )

    opportunities = action_opportunity_rounds(params.rounds, controller_cfg)
    lookup = {round_index: index for index, round_index in enumerate(opportunities)}
    risk_history: list[float] = []
    next_eligible_round = 0
    events_selected = 0
    total_local_steps = 0
    total_client_examples = 0
    candidate_refresh_steps = 0
    candidate_refresh_examples = 0
    candidate_refresh_uploads = 0
    selection_probe_examples = 0
    confirmation_probe_examples = 0
    audit_probe_examples = 0
    selected_attenuation = 0
    selected_refresh = 0
    selected_natural = 0
    audit_beneficial_actions = 0
    audit_harmful_actions = 0
    cumulative_audit_gain = 0.0
    zero_delay_integrity = True
    max_natural_replay_error = 0.0
    max_candidate_replay_error = 0.0
    trace: list[dict[str, Any]] = []
    events: list[dict[str, Any]] = []
    validation_points: list[tuple[int, float, float]] = []
    best_validation_loss = float("inf")
    best_vector = global_vector.clone()

    for round_index in range(params.rounds):
        messages = _local_messages(
            template=template, data=data, partitions=partitions,
            global_vector=global_vector, history=history, params=params,
            config=config, round_index=round_index,
            proximal_mu=proximal_mu, device=device,
        )
        total_local_steps += int(messages["local_steps"])
        total_client_examples += int(messages["local_examples"])
        natural_vector, natural_state, natural_step = _apply_stack(
            global_vector=global_vector, stack=messages["received_stack"],
            weights=messages["weights"], operator=operator,
            pre_state=server_state, server_cfg=config.get("server_optimizer", {}),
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
            weights=messages["weights"], natural_step=natural_step,
            observer_noise_relative=float(controller_cfg["observer_noise_relative"]),
            eps=eps,
        )
        opportunity = round_index in lookup
        trigger = False
        trigger_reason = "not_opportunity"
        if (
            opportunity and round_index >= next_eligible_round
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
        if opportunity:
            risk_history.append(float(risk["compatibility_risk"]))

        applied_vector = natural_vector
        applied_state = natural_state
        selected_candidate = "natural"
        selector_reason = "no_trigger"
        selection_candidate = "natural"
        selection_lcb = 0.0
        confirmation_lcb = 0.0
        event_refresh_examples = 0
        event_refresh_steps = 0
        event_refresh_uploads = 0
        event_selection_probe_examples = 0
        event_confirmation_probe_examples = 0
        audit_natural_loss = float("nan")
        audit_selected_loss = float("nan")
        audit_gain = 0.0
        if trigger:
            candidate_vectors: dict[
                str, tuple[torch.Tensor, dict[str, Any], torch.Tensor]
            ] = {"natural": (natural_vector, natural_state, natural_step)}
            candidate_costs = {
                "natural": {
                    "extra_refresh_examples": 0,
                    "extra_refresh_steps": 0,
                    "extra_refresh_uploads": 0,
                }
            }
            requires_candidates = params.arm != "natural_baseline"
            if requires_candidates:
                refreshed = _refreshed_stack(
                    template=template, data=data, partitions=partitions,
                    global_vector=global_vector, messages=messages, params=params,
                    config=config, proximal_mu=proximal_mu, device=device,
                )
                zero_delay_integrity = zero_delay_integrity and bool(
                    refreshed["zero_delay_rows_unchanged"]
                )
                event_refresh_examples = int(refreshed["extra_examples"])
                event_refresh_steps = int(refreshed["extra_steps"])
                event_refresh_uploads = int(refreshed["refreshed_clients"])
                candidate_refresh_examples += event_refresh_examples
                candidate_refresh_steps += event_refresh_steps
                candidate_refresh_uploads += event_refresh_uploads
                for candidate in ("delay_attenuation", "single_refresh"):
                    stack, weights, cost = _candidate_stack(
                        candidate, messages=messages, refreshed=refreshed
                    )
                    vector, state, step = _apply_stack(
                        global_vector=global_vector, stack=stack, weights=weights,
                        operator=operator, pre_state=server_state,
                        server_cfg=config.get("server_optimizer", {}), eps=eps,
                    )
                    candidate_vectors[candidate] = (vector, state, step)
                    candidate_costs[candidate] = cost
                    max_candidate_replay_error = max(
                        max_candidate_replay_error,
                        float(torch.linalg.norm(vector - (global_vector + step)).item()),
                    )

            if params.arm == "fixed_refresh":
                selected_candidate = "single_refresh"
                selector_reason = "fixed_refresh"
            elif params.arm in {
                "matched_random_candidate", "task_sensitive_selector"
            }:
                decision = _selector_decision(
                    template=template, candidate_vectors=candidate_vectors,
                    candidate_costs=candidate_costs,
                    action_examples=int(messages["local_examples"]),
                    selection_probe=selection_shards[events_selected],
                    confirmation_probe=confirmation_shards[events_selected],
                    config=config, device=device,
                )
                selection_probe_examples += int(decision["selection_probe_examples"])
                confirmation_probe_examples += int(decision["confirmation_probe_examples"])
                event_selection_probe_examples = int(decision["selection_probe_examples"])
                event_confirmation_probe_examples = int(decision["confirmation_probe_examples"])
                selection_candidate = str(decision["selection_candidate"])
                selection_lcb = float(decision["selection_lcb"])
                confirmation_lcb = float(decision["confirmation_lcb"])
                if params.arm == "task_sensitive_selector":
                    selected_candidate = str(decision["selected_candidate"])
                    selector_reason = str(decision["selector_reason"])
                else:
                    selected_candidate = frozen_random_candidate(
                        seed=params.seed, operator=operator,
                        scenario=params.scenario, event_index=events_selected,
                    )
                    selector_reason = "frozen_random_choice"
            else:
                selector_reason = "natural_abstention"

            if selected_candidate != "natural":
                applied_vector = candidate_vectors[selected_candidate][0]
                applied_state = candidate_vectors[selected_candidate][1]
            selected_natural += int(selected_candidate == "natural")
            selected_attenuation += int(selected_candidate == "delay_attenuation")
            selected_refresh += int(selected_candidate == "single_refresh")

            audit_natural_loss, _ = _audit_loss_accuracy(
                template, natural_vector, data, config, device
            )
            if selected_candidate == "natural":
                audit_selected_loss = audit_natural_loss
            else:
                audit_selected_loss, _ = _audit_loss_accuracy(
                    template, applied_vector, data, config, device
                )
            audit_probe_examples += audit_examples * (
                1 if selected_candidate == "natural" else 2
            )
            audit_gain = float(audit_natural_loss - audit_selected_loss)
            audit_beneficial_actions += int(audit_gain > 0.0)
            audit_harmful_actions += int(audit_gain < 0.0)
            cumulative_audit_gain += audit_gain
            events.append({
                "dataset": dataset_name, "model": model_name,
                "seed": int(params.seed), "operator": operator,
                "scenario": params.scenario, "arm": params.arm,
                "event_id": events_selected + 1,
                "communication_round": round_index + 1,
                "compatibility_risk": float(risk["compatibility_risk"]),
                "delayed_clients": int(sum(int(value) > 0 for value in messages["delays"])),
                "selection_candidate": selection_candidate,
                "selection_lcb": selection_lcb,
                "confirmation_lcb": confirmation_lcb,
                "selected_candidate": selected_candidate,
                "selector_reason": selector_reason,
                "audit_natural_loss": float(audit_natural_loss),
                "audit_selected_loss": float(audit_selected_loss),
                "audit_gain": audit_gain,
                "audit_beneficial": int(audit_gain > 0.0),
                "audit_harmful": int(audit_gain < 0.0),
                "candidate_refresh_examples": event_refresh_examples,
                "candidate_refresh_steps": event_refresh_steps,
                "candidate_refresh_uploads": event_refresh_uploads,
                "selection_probe_examples": event_selection_probe_examples,
                "confirmation_probe_examples": event_confirmation_probe_examples,
            })
            events_selected += 1
            next_eligible_round = round_index + cooldown + 1

        global_vector = applied_vector
        server_state = applied_state
        history.append(global_vector.clone())

        validation_loss = float("nan")
        validation_accuracy = float("nan")
        if (
            round_index % max(1, int(eval_cfg.get("interval", 5))) == 0
            or round_index == params.rounds - 1
        ):
            validation_batch, validation_max = _validation_settings(config)
            validation_loss, validation_accuracy = evaluate(
                template, global_vector, data.validation,
                batch_size=validation_batch, max_batches=validation_max,
                device=device,
            )
            validation_points.append(
                (round_index, float(validation_loss), float(validation_accuracy))
            )
            if validation_loss < best_validation_loss:
                best_validation_loss = float(validation_loss)
                best_vector = global_vector.clone()

        trace.append({
            "dataset": dataset_name, "model": model_name,
            "seed": int(params.seed), "operator": operator,
            "scenario": params.scenario, "arm": params.arm,
            "round": round_index, "communication_round": round_index + 1,
            "schedule_hash": messages["schedule_hash"],
            "action_opportunity": int(opportunity),
            "compatibility_risk": float(risk["compatibility_risk"]),
            "triggered": int(trigger), "trigger_reason": trigger_reason,
            "selected_candidate": selected_candidate if trigger else "",
            "validation_loss": validation_loss,
            "validation_accuracy": validation_accuracy,
            "global_sha256": _tensor_hash(global_vector),
        })

    test_batch = int(eval_cfg.get("batch_size", 256))
    test_max = (
        None if eval_cfg.get("max_test_batches") is None
        else int(eval_cfg["max_test_batches"])
    )
    test_loss_final, test_accuracy_final = evaluate(
        template, global_vector, data.test,
        batch_size=test_batch, max_batches=test_max, device=device,
    )
    test_loss_valbest, test_accuracy_valbest = evaluate(
        template, best_vector, data.test,
        batch_size=test_batch, max_batches=test_max, device=device,
    )
    rounds_eval = np.asarray([row[0] for row in validation_points], dtype=float)
    losses_eval = np.asarray([row[1] for row in validation_points], dtype=float)
    accuracies_eval = np.asarray([row[2] for row in validation_points], dtype=float)
    if len(rounds_eval) < 2:
        raise RuntimeError("Production trajectory requires at least two validation points")
    span = rounds_eval[-1] - rounds_eval[0]
    validation_loss_auc = float(np.trapezoid(losses_eval, rounds_eval) / span)
    validation_accuracy_auc = float(np.trapezoid(accuracies_eval, rounds_eval) / span)
    deployment_extra_examples = (
        candidate_refresh_examples
        + selection_probe_examples
        + confirmation_probe_examples
    )
    summary = {
        "dataset": dataset_name, "model": model_name,
        "seed": int(params.seed), "operator": operator,
        "scenario": params.scenario, "arm": params.arm,
        "rounds": int(params.rounds), "events_selected": events_selected,
        "selected_natural": selected_natural,
        "selected_attenuation": selected_attenuation,
        "selected_refresh": selected_refresh,
        "total_local_steps": total_local_steps,
        "total_client_examples": total_client_examples,
        "candidate_refresh_steps": candidate_refresh_steps,
        "candidate_refresh_examples": candidate_refresh_examples,
        "candidate_refresh_uploads": candidate_refresh_uploads,
        "selection_probe_examples": selection_probe_examples,
        "confirmation_probe_examples": confirmation_probe_examples,
        "audit_probe_examples": audit_probe_examples,
        "deployment_extra_examples": deployment_extra_examples,
        "deployment_overhead_ratio": float(
            deployment_extra_examples / max(1, total_client_examples)
        ),
        "audit_beneficial_actions": audit_beneficial_actions,
        "audit_harmful_actions": audit_harmful_actions,
        "cumulative_audit_gain": cumulative_audit_gain,
        "control_split_overlap": control_split_overlap,
        "control_audit_overlap": control_audit_overlap,
        "zero_delay_rows_unchanged": int(zero_delay_integrity),
        "max_natural_replay_error": max_natural_replay_error,
        "max_candidate_replay_error": max_candidate_replay_error,
        "validation_loss_auc": validation_loss_auc,
        "validation_accuracy_auc": validation_accuracy_auc,
        "validation_loss_worst": float(losses_eval.max()),
        "validation_accuracy_worst": float(accuracies_eval.min()),
        "validation_loss_best": float(losses_eval.min()),
        "test_loss_final": float(test_loss_final),
        "test_accuracy_final": float(test_accuracy_final),
        "test_loss_valbest": float(test_loss_valbest),
        "test_accuracy_valbest": float(test_accuracy_valbest),
        "final_model_sha256": _tensor_hash(global_vector),
        "valbest_model_sha256": _tensor_hash(best_vector),
    }
    return summary, trace, events
