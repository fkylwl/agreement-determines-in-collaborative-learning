from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch

from .experiment import (
    CifarData,
    configure_determinism,
    evaluate,
    flatten_parameters,
    probe_loss_only,
    seed_everything,
)
from .horizon_branches import _apply_stack, _local_messages
from .model import make_cifar_model
from .phase_performance import (
    _action_round,
    _evaluation_examples,
    _tensor_hash,
    _weighted_frobenius,
    endpoint_outcomes_recorded,
    split_direction_safety_probe,
)


TASK_STEP_ROUTING_ARMS = {
    "natural_baseline",
    "risk_probe_sham",
    "random_task_routing",
    "risk_task_routing",
    "full_task_routing",
}


@dataclass(frozen=True)
class TaskStepRoutingParams:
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


def action_opportunity_rounds(rounds: int, config: dict[str, Any]) -> list[int]:
    return [index for index in range(int(rounds)) if _action_round(index, config)]


def risk_budget_decision(
    score: float,
    history: list[float],
    *,
    opportunity_index: int,
    total_opportunities: int,
    budget: int,
    used: int,
    quantile: float,
    warmup: int,
) -> tuple[bool, str]:
    if not 0.0 < float(quantile) < 1.0:
        raise ValueError("routing.risk_quantile must lie strictly between zero and one")
    if int(budget) < 0 or int(budget) > int(total_opportunities):
        raise ValueError("routing.probe_round_budget is incompatible with action opportunities")
    remaining_budget = int(budget) - int(used)
    remaining_slots = int(total_opportunities) - int(opportunity_index)
    if remaining_budget <= 0:
        return False, "budget_exhausted"
    if remaining_budget >= remaining_slots:
        return True, "budget_fill"
    finite_history = np.asarray(
        [value for value in history if np.isfinite(value)], dtype=float
    )
    if len(finite_history) < int(warmup):
        return False, "risk_warmup"
    threshold = float(np.quantile(finite_history, float(quantile)))
    return bool(float(score) >= threshold), "risk_threshold"


def choose_step_scale(
    candidate_losses: dict[float, float],
    *,
    natural_scale: float,
    minimum_gain: float,
) -> tuple[float, float, float]:
    if float(natural_scale) not in candidate_losses:
        raise ValueError("Candidate scales must include the natural scale")
    if not candidate_losses:
        raise ValueError("Candidate loss table is empty")
    if not all(np.isfinite(float(value)) for value in candidate_losses.values()):
        raise ValueError("Candidate losses must be finite")
    natural_loss = float(candidate_losses[float(natural_scale)])
    best_scale, best_loss = min(
        candidate_losses.items(),
        key=lambda item: (
            float(item[1]),
            abs(float(item[0]) - float(natural_scale)),
            float(item[0]),
        ),
    )
    gain = natural_loss - float(best_loss)
    if gain + 1e-15 < float(minimum_gain):
        return float(natural_scale), natural_loss, 0.0
    return float(best_scale), float(best_loss), float(gain)


def compatibility_risk_score(
    *,
    innovation_stack: torch.Tensor,
    received_stack: torch.Tensor,
    innovation_mean: torch.Tensor,
    received_mean: torch.Tensor,
    stale_mean: torch.Tensor,
    stale_transverse: torch.Tensor,
    weights: torch.Tensor,
    natural_step: torch.Tensor,
    observer_noise_relative: float,
    eps: float,
) -> dict[str, float]:
    if float(observer_noise_relative) <= 0.0:
        raise ValueError("routing.observer_noise_relative must be positive")
    innovation_centered = innovation_stack - innovation_mean
    received_centered = received_stack - received_mean
    observer_reference = max(
        _weighted_frobenius(innovation_centered, weights),
        _weighted_frobenius(received_centered, weights),
        float(eps),
    )
    common_norm = float(torch.linalg.norm(stale_mean).item())
    transverse_norm = _weighted_frobenius(stale_transverse, weights)
    common_dominance = common_norm / (
        transverse_norm
        + float(observer_noise_relative) * observer_reference
        + float(eps)
    )
    operator_gain = float(torch.linalg.norm(natural_step).item()) / (
        float(torch.linalg.norm(received_mean).item()) + float(eps)
    )
    return {
        "common_mode_norm": common_norm,
        "transverse_norm": transverse_norm,
        "observer_reference": observer_reference,
        "common_dominance": common_dominance,
        "operator_gain": operator_gain,
        "compatibility_risk": common_dominance * operator_gain,
    }


def _random_probe_slots(
    params: TaskStepRoutingParams,
    total_opportunities: int,
    budget: int,
) -> set[int]:
    payload = f"{params.seed}:{params.operator}:{params.scenario}:task-step-routing"
    offset = int.from_bytes(hashlib.sha256(payload.encode("ascii")).digest()[:8], "little")
    rng = np.random.default_rng(offset)
    if int(budget) == 0:
        return set()
    return set(
        int(value)
        for value in rng.choice(
            int(total_opportunities), size=int(budget), replace=False
        )
    )


def _query_candidates(
    *,
    template: torch.nn.Module,
    global_vector: torch.Tensor,
    natural_step: torch.Tensor,
    scales: list[float],
    natural_scale: float,
    minimum_gain: float,
    safety_probe: torch.utils.data.Dataset[Any],
    probe_config: dict[str, Any],
    device: torch.device,
) -> dict[str, Any]:
    losses: dict[float, float] = {}
    for scale in scales:
        losses[float(scale)] = probe_loss_only(
            template,
            global_vector + float(scale) * natural_step,
            safety_probe,
            batch_size=int(probe_config.get("safety_batch_size", 256)),
            max_batches=(
                None
                if probe_config.get("safety_max_batches") is None
                else int(probe_config.get("safety_max_batches", 1))
            ),
            device=device,
        )
    selected_scale, selected_loss, gain = choose_step_scale(
        losses,
        natural_scale=natural_scale,
        minimum_gain=minimum_gain,
    )
    return {
        "losses": losses,
        "natural_loss": float(losses[natural_scale]),
        "selected_loss": selected_loss,
        "selected_scale": selected_scale,
        "control_gain": gain,
        "candidate_evaluations": len(losses),
    }


def run_task_step_routing_cifar(
    *,
    data: CifarData,
    partitions: list[np.ndarray],
    params: TaskStepRoutingParams,
    config: dict[str, Any],
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    seed_everything(params.seed)
    if params.arm not in TASK_STEP_ROUTING_ARMS:
        raise ValueError(f"Unsupported task-step-routing arm: {params.arm}")
    train_cfg = config["training"]
    eval_cfg = config["evaluation"]
    probe_cfg = config["probe"]
    routing_cfg = config["routing"]
    server_cfg = config.get("server_optimizer", {})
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
    record_outcomes = endpoint_outcomes_recorded(config)

    _, safety_probe = split_direction_safety_probe(
        data.control_probe,
        direction_fraction=float(probe_cfg.get("direction_fraction", 0.5)),
        seed=int(probe_cfg.get("direction_split_seed", 20260816)),
        labels=np.asarray(data.labels[data.probe_indices], dtype=np.int64),
    )
    safety_examples = _evaluation_examples(
        safety_probe,
        batch_size=int(probe_cfg.get("safety_batch_size", 256)),
        max_batches=(
            None
            if probe_cfg.get("safety_max_batches") is None
            else int(probe_cfg.get("safety_max_batches", 1))
        ),
    )
    audit_examples = _evaluation_examples(
        data.audit_probe,
        batch_size=int(probe_cfg.get("audit_batch_size", 256)),
        max_batches=(
            None
            if probe_cfg.get("audit_max_batches") is None
            else int(probe_cfg.get("audit_max_batches", 1))
        ),
    )
    opportunity_rounds = action_opportunity_rounds(params.rounds, routing_cfg)
    opportunity_lookup = {round_index: index for index, round_index in enumerate(opportunity_rounds)}
    total_opportunities = len(opportunity_rounds)
    budget = int(routing_cfg["probe_round_budget"])
    if budget > total_opportunities:
        raise ValueError("routing.probe_round_budget exceeds action opportunities")
    scales = sorted({float(value) for value in routing_cfg["candidate_scales"]})
    natural_scale = float(routing_cfg.get("natural_scale", 1.0))
    if natural_scale not in scales:
        raise ValueError("routing.candidate_scales must include routing.natural_scale")
    if any(value < 0.0 for value in scales):
        raise ValueError("routing.candidate_scales must be nonnegative")
    random_slots = _random_probe_slots(params, total_opportunities, budget)
    risk_history: list[float] = []
    risk_probes_used = 0
    trace: list[dict[str, Any]] = []
    validation_points: list[tuple[int, float]] = []
    best_validation_accuracy = -1.0
    best_vector = global_vector.clone()
    total_local_steps = 0
    total_client_examples = 0
    task_query_rounds = 0
    candidate_evaluations = 0
    safety_probe_examples = 0
    audit_probe_calls = 0
    audit_probe_examples = 0
    nonunit_suggestions = 0
    nonunit_actions = 0
    skipped_actions = 0
    enlarged_actions = 0
    reduced_actions = 0
    audit_harmful_actions = 0
    audit_beneficial_actions = 0
    cumulative_audit_gain = 0.0
    max_step_replay_error = 0.0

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
        total_client_examples += int(messages["local_examples"])
        natural_vector, natural_state, natural_step = _apply_stack(
            global_vector=global_vector,
            stack=messages["received_stack"],
            weights=messages["weights"],
            operator=operator,
            pre_state=server_state,
            server_cfg=server_cfg,
            eps=eps,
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
            observer_noise_relative=float(routing_cfg["observer_noise_relative"]),
            eps=eps,
        )
        opportunity = round_index in opportunity_lookup
        probe_triggered = False
        trigger_reason = "not_opportunity"
        if opportunity:
            opportunity_index = opportunity_lookup[round_index]
            if params.arm in {"risk_probe_sham", "risk_task_routing"}:
                probe_triggered, trigger_reason = risk_budget_decision(
                    float(risk["compatibility_risk"]),
                    risk_history,
                    opportunity_index=opportunity_index,
                    total_opportunities=total_opportunities,
                    budget=budget,
                    used=risk_probes_used,
                    quantile=float(routing_cfg.get("risk_quantile", 0.65)),
                    warmup=int(routing_cfg.get("risk_warmup", 3)),
                )
                risk_probes_used += int(probe_triggered)
            elif params.arm == "random_task_routing":
                probe_triggered = opportunity_index in random_slots
                trigger_reason = "random_budget" if probe_triggered else "random_skip"
            elif params.arm == "full_task_routing":
                probe_triggered = True
                trigger_reason = "full_probe"
            else:
                trigger_reason = "natural_no_probe"
            risk_history.append(float(risk["compatibility_risk"]))

        query: dict[str, Any] | None = None
        suggested_scale = natural_scale
        applied_scale = natural_scale
        action_reason = "natural_step"
        control_natural_loss = float("nan")
        control_selected_loss = float("nan")
        control_gain = float("nan")
        audit_natural_loss = float("nan")
        audit_selected_loss = float("nan")
        audit_delta = float("nan")
        if probe_triggered:
            task_query_rounds += 1
            query = _query_candidates(
                template=template,
                global_vector=global_vector,
                natural_step=natural_step,
                scales=scales,
                natural_scale=natural_scale,
                minimum_gain=float(routing_cfg.get("minimum_control_gain", 0.0)),
                safety_probe=safety_probe,
                probe_config=probe_cfg,
                device=device,
            )
            candidate_evaluations += int(query["candidate_evaluations"])
            safety_probe_examples += safety_examples * int(query["candidate_evaluations"])
            suggested_scale = float(query["selected_scale"])
            control_natural_loss = float(query["natural_loss"])
            control_selected_loss = float(query["selected_loss"])
            control_gain = float(query["control_gain"])
            nonunit_suggestions += int(abs(suggested_scale - natural_scale) > eps)
            if params.arm != "risk_probe_sham":
                applied_scale = suggested_scale
                action_reason = "task_routed_step"
            else:
                action_reason = "probe_sham_natural_step"
            audit_natural_loss = probe_loss_only(
                template,
                natural_vector,
                data.audit_probe,
                batch_size=int(probe_cfg.get("audit_batch_size", 256)),
                max_batches=(
                    None
                    if probe_cfg.get("audit_max_batches") is None
                    else int(probe_cfg.get("audit_max_batches", 1))
                ),
                device=device,
            )
            audit_selected_loss = probe_loss_only(
                template,
                global_vector + applied_scale * natural_step,
                data.audit_probe,
                batch_size=int(probe_cfg.get("audit_batch_size", 256)),
                max_batches=(
                    None
                    if probe_cfg.get("audit_max_batches") is None
                    else int(probe_cfg.get("audit_max_batches", 1))
                ),
                device=device,
            )
            audit_probe_calls += 2
            audit_probe_examples += 2 * audit_examples
            audit_delta = float(audit_selected_loss - audit_natural_loss)
            if params.arm != "risk_probe_sham":
                audit_harmful_actions += int(audit_delta > 0.0)
                audit_beneficial_actions += int(audit_delta < 0.0)
                cumulative_audit_gain += -audit_delta
            if not record_outcomes:
                control_natural_loss = float("nan")
                control_selected_loss = float("nan")
                control_gain = float("nan")
                audit_natural_loss = float("nan")
                audit_selected_loss = float("nan")
                audit_delta = float("nan")

        actual_step = applied_scale * natural_step
        next_vector = global_vector + actual_step
        max_step_replay_error = max(
            max_step_replay_error,
            float(torch.linalg.norm(next_vector - (global_vector + applied_scale * natural_step)).item()),
        )
        if abs(applied_scale - natural_scale) > eps:
            nonunit_actions += 1
            skipped_actions += int(abs(applied_scale) <= eps)
            enlarged_actions += int(applied_scale > natural_scale + eps)
            reduced_actions += int(eps < applied_scale < natural_scale - eps)
        global_vector = next_vector
        server_state = natural_state
        history.append(global_vector.clone())

        validation_loss = float("nan")
        validation_accuracy = float("nan")
        if record_outcomes and (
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
            validation_points.append((round_index, float(validation_accuracy)))
            if validation_accuracy > best_validation_accuracy:
                best_validation_accuracy = float(validation_accuracy)
                best_vector = global_vector.clone()

        trace.append({
            "dataset": dataset_name,
            "model": model_name,
            "seed": int(params.seed),
            "operator": operator,
            "scenario": params.scenario,
            "arm": params.arm,
            "round": round_index,
            "communication_round": round_index + 1,
            "schedule_hash": messages["schedule_hash"],
            "local_steps": int(messages["local_steps"]),
            "action_opportunity": int(opportunity),
            "compatibility_risk": float(risk["compatibility_risk"]),
            "common_dominance": float(risk["common_dominance"]),
            "operator_gain": float(risk["operator_gain"]),
            "probe_triggered": int(probe_triggered),
            "trigger_reason": trigger_reason,
            "suggested_scale": suggested_scale,
            "applied_scale": applied_scale,
            "action_reason": action_reason,
            "candidate_evaluations": 0 if query is None else int(query["candidate_evaluations"]),
            "control_natural_loss": control_natural_loss,
            "control_selected_loss": control_selected_loss,
            "control_gain": control_gain,
            "audit_natural_loss": audit_natural_loss,
            "audit_selected_loss": audit_selected_loss,
            "audit_delta": audit_delta,
            "validation_loss": validation_loss,
            "validation_accuracy": validation_accuracy,
            "global_sha256": _tensor_hash(global_vector),
        })

    if record_outcomes:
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
        test_loss_final = test_accuracy_final = float("nan")
        test_loss_valbest = test_accuracy_valbest = float("nan")
    if len(validation_points) >= 2:
        rounds_eval = np.asarray([item[0] for item in validation_points], dtype=float)
        acc_eval = np.asarray([item[1] for item in validation_points], dtype=float)
        validation_accuracy_auc = float(
            np.trapezoid(acc_eval, rounds_eval) / (rounds_eval[-1] - rounds_eval[0])
        )
    else:
        validation_accuracy_auc = float("nan")
    summary = {
        "dataset": dataset_name,
        "model": model_name,
        "seed": int(params.seed),
        "operator": operator,
        "scenario": params.scenario,
        "arm": params.arm,
        "rounds": int(params.rounds),
        "endpoint_outcomes_recorded": int(record_outcomes),
        "action_opportunities": total_opportunities,
        "probe_round_budget": budget,
        "task_query_rounds": task_query_rounds,
        "candidate_evaluations": candidate_evaluations,
        "nonunit_suggestions": nonunit_suggestions,
        "nonunit_actions": nonunit_actions,
        "skipped_actions": skipped_actions,
        "reduced_actions": reduced_actions,
        "enlarged_actions": enlarged_actions,
        "audit_harmful_actions": (
            audit_harmful_actions if record_outcomes else float("nan")
        ),
        "audit_beneficial_actions": (
            audit_beneficial_actions if record_outcomes else float("nan")
        ),
        "cumulative_audit_gain": (
            cumulative_audit_gain if record_outcomes else float("nan")
        ),
        "total_local_steps": total_local_steps,
        "total_client_examples": total_client_examples,
        "safety_probe_examples": safety_probe_examples,
        "audit_probe_calls": audit_probe_calls,
        "audit_probe_examples": audit_probe_examples,
        "total_probe_examples": safety_probe_examples + audit_probe_examples,
        "probe_to_client_example_ratio": (
            float((safety_probe_examples + audit_probe_examples) / total_client_examples)
            if total_client_examples > 0
            else float("nan")
        ),
        "max_step_replay_error": max_step_replay_error,
        "validation_accuracy_auc": validation_accuracy_auc,
        "validation_accuracy_best": (
            best_validation_accuracy if record_outcomes else float("nan")
        ),
        "test_loss_final": test_loss_final,
        "test_accuracy_final": test_accuracy_final,
        "test_loss_valbest": test_loss_valbest,
        "test_accuracy_valbest": test_accuracy_valbest,
        "final_model_sha256": _tensor_hash(global_vector),
        "valbest_model_sha256": _tensor_hash(best_vector),
    }
    return summary, trace
