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
    configure_determinism,
    evaluate,
    flatten_parameters,
    probe_loss_only,
    seed_everything,
    train_local,
)
from .horizon_branches import _apply_stack, _round_learning_rate
from .model import make_cifar_model
from .phase_performance import (
    _action_round,
    _evaluation_examples,
    _tensor_hash,
    _weighted_frobenius,
    _weighted_mean,
    endpoint_outcomes_recorded,
    split_direction_safety_probe,
)
from .task_step_routing_v2 import compatibility_risk_score, risk_budget_decision


SELECTIVE_REFRESH_ARMS = {
    "natural_baseline",
    "random_confirmed_refresh",
    "dispersion_confirmed_refresh",
    "compatibility_refresh",
    "compatibility_confirmed_refresh",
    "full_confirmed_refresh",
}


@dataclass(frozen=True)
class SelectiveRefreshParams:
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


def relative_budget_decision(
    score: float,
    history: list[float],
    *,
    budget: int,
    used: int,
    quantile: float,
    warmup: int,
) -> tuple[bool, str]:
    if not 0.0 < float(quantile) < 1.0:
        raise ValueError("refresh.dispersion_quantile must lie strictly between zero and one")
    if int(used) >= int(budget):
        return False, "budget_exhausted"
    finite_history = np.asarray(
        [value for value in history if np.isfinite(value)], dtype=float
    )
    if len(finite_history) < int(warmup):
        return False, "dispersion_warmup"
    threshold = float(np.quantile(finite_history, float(quantile)))
    return bool(float(score) >= threshold), "dispersion_threshold"


def _random_refresh_slots(
    params: SelectiveRefreshParams,
    total_opportunities: int,
    budget: int,
) -> set[int]:
    payload = f"{params.seed}:{params.operator}:{params.scenario}:selective-refresh"
    offset = int.from_bytes(
        hashlib.sha256(payload.encode("ascii")).digest()[:8], "little"
    )
    rng = np.random.default_rng(offset)
    if int(budget) == 0:
        return set()
    return set(
        int(value)
        for value in rng.choice(
            int(total_opportunities), size=int(budget), replace=False
        )
    )


def _local_messages(
    *,
    template: torch.nn.Module,
    data: CifarData,
    partitions: list[np.ndarray],
    global_vector: torch.Tensor,
    history: list[torch.Tensor],
    params: SelectiveRefreshParams,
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
    local_seeds: list[int] = []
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
        local_seeds.append(local_seed)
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
    weights = torch.as_tensor(
        weights_np, dtype=innovation_stack.dtype
    ).view(-1, 1)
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
        "local_seeds": local_seeds,
        "round_learning_rate": round_lr,
        "schedule_hash": hashlib.sha256(schedule.encode("ascii")).hexdigest(),
        "local_steps": local_steps,
        "local_examples": local_examples,
    }


def _refreshed_stack(
    *,
    template: torch.nn.Module,
    data: CifarData,
    partitions: list[np.ndarray],
    global_vector: torch.Tensor,
    messages: dict[str, Any],
    params: SelectiveRefreshParams,
    config: dict[str, Any],
    proximal_mu: float,
    device: torch.device,
) -> dict[str, Any]:
    train_cfg = config["training"]
    refreshed_rows: list[torch.Tensor] = []
    extra_steps = 0
    extra_examples = 0
    refreshed_clients = 0
    for position, client_id in enumerate(messages["selected"]):
        delay = int(messages["delays"][position])
        if delay == 0:
            refreshed_rows.append(messages["received_stack"][position].clone())
            continue
        local_vector, steps = train_local(
            template,
            global_vector,
            data.train,
            partitions[int(client_id)],
            epochs=int(params.local_epochs),
            learning_rate=float(messages["round_learning_rate"]),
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
            seed=int(messages["local_seeds"][position]),
        )
        refreshed_rows.append(local_vector - global_vector)
        refreshed_clients += 1
        extra_steps += int(steps)
        examples_per_epoch = len(partitions[int(client_id)])
        if train_cfg.get("max_batches_per_epoch") is not None:
            examples_per_epoch = min(
                examples_per_epoch,
                int(train_cfg["batch_size"])
                * int(train_cfg["max_batches_per_epoch"]),
            )
        extra_examples += int(params.local_epochs) * examples_per_epoch
    stack = torch.stack(refreshed_rows)
    unchanged_zero_delay = all(
        torch.equal(stack[position], messages["received_stack"][position])
        for position, delay in enumerate(messages["delays"])
        if int(delay) == 0
    )
    return {
        "stack": stack,
        "refreshed_clients": refreshed_clients,
        "extra_steps": extra_steps,
        "extra_examples": extra_examples,
        "zero_delay_rows_unchanged": int(unchanged_zero_delay),
    }


def _binary_refresh_selection(
    *,
    template: torch.nn.Module,
    natural_vector: torch.Tensor,
    refreshed_vector: torch.Tensor,
    probe: torch.utils.data.Dataset[Any],
    batch_size: int,
    max_batches: int | None,
    minimum_gain: float,
    device: torch.device,
) -> dict[str, float | int]:
    natural_loss = probe_loss_only(
        template,
        natural_vector,
        probe,
        batch_size=batch_size,
        max_batches=max_batches,
        device=device,
    )
    refreshed_loss = probe_loss_only(
        template,
        refreshed_vector,
        probe,
        batch_size=batch_size,
        max_batches=max_batches,
        device=device,
    )
    gain = float(natural_loss - refreshed_loss)
    return {
        "natural_loss": float(natural_loss),
        "refreshed_loss": float(refreshed_loss),
        "gain": gain,
        "selected_refresh": int(gain >= float(minimum_gain)),
        "evaluations": 2,
    }


def run_selective_refresh_cifar(
    *,
    data: CifarData,
    partitions: list[np.ndarray],
    params: SelectiveRefreshParams,
    config: dict[str, Any],
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    seed_everything(params.seed)
    if params.arm not in SELECTIVE_REFRESH_ARMS:
        raise ValueError(f"Unsupported selective-refresh arm: {params.arm}")
    train_cfg = config["training"]
    eval_cfg = config["evaluation"]
    probe_cfg = config["probe"]
    refresh_cfg = config["refresh"]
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

    selection_probe, confirmation_probe = split_direction_safety_probe(
        data.control_probe,
        direction_fraction=float(probe_cfg.get("selection_fraction", 0.5)),
        seed=int(probe_cfg.get("direction_split_seed", 20260816)),
        labels=np.asarray(data.labels[data.probe_indices], dtype=np.int64),
    )
    selection_examples = _evaluation_examples(
        selection_probe,
        batch_size=int(probe_cfg.get("selection_batch_size", 256)),
        max_batches=(
            None
            if probe_cfg.get("selection_max_batches") is None
            else int(probe_cfg["selection_max_batches"])
        ),
    )
    confirmation_examples = _evaluation_examples(
        confirmation_probe,
        batch_size=int(probe_cfg.get("confirmation_batch_size", 256)),
        max_batches=(
            None
            if probe_cfg.get("confirmation_max_batches") is None
            else int(probe_cfg["confirmation_max_batches"])
        ),
    )
    audit_examples = _evaluation_examples(
        data.audit_probe,
        batch_size=int(probe_cfg.get("audit_batch_size", 256)),
        max_batches=(
            None
            if probe_cfg.get("audit_max_batches") is None
            else int(probe_cfg["audit_max_batches"])
        ),
    )
    opportunities = action_opportunity_rounds(params.rounds, refresh_cfg)
    opportunity_lookup = {value: index for index, value in enumerate(opportunities)}
    total_opportunities = len(opportunities)
    budget = int(refresh_cfg["refresh_round_budget"])
    if budget < 0 or budget > total_opportunities:
        raise ValueError("refresh.refresh_round_budget is incompatible with opportunities")
    random_slots = _random_refresh_slots(params, total_opportunities, budget)
    risk_history: list[float] = []
    dispersion_history: list[float] = []
    refreshes_used = 0

    trace: list[dict[str, Any]] = []
    validation_points: list[tuple[int, float]] = []
    best_validation_accuracy = -1.0
    best_vector = global_vector.clone()
    total_local_steps = 0
    total_client_examples = 0
    refresh_candidate_rounds = 0
    task_query_rounds = 0
    refreshed_clients_computed = 0
    refreshed_clients_applied = 0
    extra_refresh_steps = 0
    extra_refresh_examples = 0
    selected_refreshes = 0
    confirmed_refreshes = 0
    applied_refreshes = 0
    confirmation_rejections = 0
    selection_probe_examples = 0
    confirmation_probe_examples = 0
    audit_probe_examples = 0
    audit_beneficial_candidates = 0
    audit_harmful_candidates = 0
    audit_beneficial_actions = 0
    audit_harmful_actions = 0
    cumulative_audit_candidate_gain = 0.0
    cumulative_audit_applied_gain = 0.0
    max_natural_replay_error = 0.0
    max_refreshed_replay_error = 0.0
    zero_delay_integrity = True

    confirmed_arms = {
        "random_confirmed_refresh",
        "dispersion_confirmed_refresh",
        "compatibility_confirmed_refresh",
        "full_confirmed_refresh",
    }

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
            observer_noise_relative=float(refresh_cfg["observer_noise_relative"]),
            eps=eps,
        )
        received_centered = messages["received_stack"] - messages["received_mean"]
        dispersion_score = _weighted_frobenius(
            received_centered, messages["weights"]
        )
        opportunity = round_index in opportunity_lookup
        refresh_triggered = False
        trigger_reason = "not_opportunity"
        if opportunity:
            opportunity_index = opportunity_lookup[round_index]
            if params.arm in {"compatibility_refresh", "compatibility_confirmed_refresh"}:
                refresh_triggered, trigger_reason = risk_budget_decision(
                    float(risk["compatibility_risk"]),
                    risk_history,
                    opportunity_index=opportunity_index,
                    total_opportunities=total_opportunities,
                    budget=budget,
                    used=refreshes_used,
                    quantile=float(refresh_cfg.get("risk_quantile", 0.65)),
                    warmup=int(refresh_cfg.get("risk_warmup", 3)),
                    absolute_threshold=float(
                        refresh_cfg.get("absolute_risk_threshold", 1.0)
                    ),
                )
            elif params.arm == "dispersion_confirmed_refresh":
                refresh_triggered, trigger_reason = relative_budget_decision(
                    dispersion_score,
                    dispersion_history,
                    budget=budget,
                    used=refreshes_used,
                    quantile=float(refresh_cfg.get("dispersion_quantile", 0.65)),
                    warmup=int(refresh_cfg.get("dispersion_warmup", 3)),
                )
            elif params.arm == "random_confirmed_refresh":
                refresh_triggered = opportunity_index in random_slots
                trigger_reason = "random_budget" if refresh_triggered else "random_skip"
            elif params.arm == "full_confirmed_refresh":
                refresh_triggered = True
                trigger_reason = "full_refresh_candidate"
            else:
                trigger_reason = "natural_no_refresh"
            refreshes_used += int(refresh_triggered)
            risk_history.append(float(risk["compatibility_risk"]))
            dispersion_history.append(float(dispersion_score))

        refreshed_vector = natural_vector
        refreshed_state = natural_state
        applied_vector = natural_vector
        applied_state = natural_state
        refreshed_client_count = 0
        refresh_selected = 0
        refresh_confirmed = 0
        refresh_applied = 0
        action_reason = "natural_stale_action"
        selection_natural_loss = float("nan")
        selection_refreshed_loss = float("nan")
        selection_gain = float("nan")
        confirmation_natural_loss = float("nan")
        confirmation_refreshed_loss = float("nan")
        confirmation_gain = float("nan")
        audit_natural_loss = float("nan")
        audit_refreshed_loss = float("nan")
        audit_candidate_delta = float("nan")
        audit_applied_delta = float("nan")
        if refresh_triggered:
            refresh_candidate_rounds += 1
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
            refreshed_client_count = int(refreshed["refreshed_clients"])
            refreshed_clients_computed += refreshed_client_count
            extra_refresh_steps += int(refreshed["extra_steps"])
            extra_refresh_examples += int(refreshed["extra_examples"])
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
                float(
                    torch.linalg.norm(
                        refreshed_vector - (global_vector + refreshed_step)
                    ).item()
                ),
            )
            if params.arm == "compatibility_refresh":
                refresh_selected = 0
                refresh_confirmed = 0
            else:
                task_query_rounds += 1
                selection = _binary_refresh_selection(
                    template=template,
                    natural_vector=natural_vector,
                    refreshed_vector=refreshed_vector,
                    probe=selection_probe,
                    batch_size=int(probe_cfg.get("selection_batch_size", 256)),
                    max_batches=(
                        None
                        if probe_cfg.get("selection_max_batches") is None
                        else int(probe_cfg["selection_max_batches"])
                    ),
                    minimum_gain=float(refresh_cfg.get("minimum_selection_gain", 0.01)),
                    device=device,
                )
                selection_probe_examples += 2 * selection_examples
                selection_natural_loss = float(selection["natural_loss"])
                selection_refreshed_loss = float(selection["refreshed_loss"])
                selection_gain = float(selection["gain"])
                refresh_selected = int(selection["selected_refresh"])
                if refresh_selected:
                    confirmation = _binary_refresh_selection(
                        template=template,
                        natural_vector=natural_vector,
                        refreshed_vector=refreshed_vector,
                        probe=confirmation_probe,
                        batch_size=int(probe_cfg.get("confirmation_batch_size", 256)),
                        max_batches=(
                            None
                            if probe_cfg.get("confirmation_max_batches") is None
                            else int(probe_cfg["confirmation_max_batches"])
                        ),
                        minimum_gain=float(
                            refresh_cfg.get("minimum_confirmation_gain", 0.01)
                        ),
                        device=device,
                    )
                    confirmation_probe_examples += 2 * confirmation_examples
                    confirmation_natural_loss = float(confirmation["natural_loss"])
                    confirmation_refreshed_loss = float(confirmation["refreshed_loss"])
                    confirmation_gain = float(confirmation["gain"])
                    refresh_confirmed = int(confirmation["selected_refresh"])
                    confirmation_rejections += int(not refresh_confirmed)
            selected_refreshes += refresh_selected
            confirmed_refreshes += refresh_confirmed
            direct_authorized = params.arm == "compatibility_refresh"
            if direct_authorized or refresh_confirmed:
                applied_vector = refreshed_vector
                applied_state = refreshed_state
                refresh_applied = 1
                action_reason = (
                    "compatibility_direct_refresh"
                    if params.arm == "compatibility_refresh"
                    else "confirmed_refresh"
                )
                applied_refreshes += 1
                refreshed_clients_applied += refreshed_client_count
            elif refresh_selected:
                action_reason = "confirmation_fallback_to_stale"
            else:
                action_reason = "selection_retained_stale"

            audit_natural_loss = probe_loss_only(
                template,
                natural_vector,
                data.audit_probe,
                batch_size=int(probe_cfg.get("audit_batch_size", 256)),
                max_batches=(
                    None
                    if probe_cfg.get("audit_max_batches") is None
                    else int(probe_cfg["audit_max_batches"])
                ),
                device=device,
            )
            audit_refreshed_loss = probe_loss_only(
                template,
                refreshed_vector,
                data.audit_probe,
                batch_size=int(probe_cfg.get("audit_batch_size", 256)),
                max_batches=(
                    None
                    if probe_cfg.get("audit_max_batches") is None
                    else int(probe_cfg["audit_max_batches"])
                ),
                device=device,
            )
            audit_probe_examples += 2 * audit_examples
            audit_candidate_delta = float(audit_refreshed_loss - audit_natural_loss)
            audit_applied_delta = audit_candidate_delta if refresh_applied else 0.0
            audit_beneficial_candidates += int(audit_candidate_delta < 0.0)
            audit_harmful_candidates += int(audit_candidate_delta > 0.0)
            audit_beneficial_actions += int(audit_applied_delta < 0.0)
            audit_harmful_actions += int(audit_applied_delta > 0.0)
            cumulative_audit_candidate_gain += -audit_candidate_delta
            cumulative_audit_applied_gain += -audit_applied_delta
            if not record_outcomes:
                selection_natural_loss = float("nan")
                selection_refreshed_loss = float("nan")
                selection_gain = float("nan")
                confirmation_natural_loss = float("nan")
                confirmation_refreshed_loss = float("nan")
                confirmation_gain = float("nan")
                audit_natural_loss = float("nan")
                audit_refreshed_loss = float("nan")
                audit_candidate_delta = float("nan")
                audit_applied_delta = float("nan")

        max_natural_replay_error = max(
            max_natural_replay_error,
            float(
                torch.linalg.norm(
                    natural_vector - (global_vector + natural_step)
                ).item()
            ),
        )
        global_vector = applied_vector
        server_state = applied_state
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
            "action_opportunity": int(opportunity),
            "compatibility_risk": float(risk["compatibility_risk"]),
            "common_dominance": float(risk["common_dominance"]),
            "operator_gain": float(risk["operator_gain"]),
            "dispersion_score": float(dispersion_score),
            "refresh_triggered": int(refresh_triggered),
            "trigger_reason": trigger_reason,
            "delayed_clients": int(sum(int(value) > 0 for value in messages["delays"])),
            "refreshed_clients_computed": refreshed_client_count,
            "refresh_selected": refresh_selected,
            "refresh_confirmed": refresh_confirmed,
            "refresh_applied": refresh_applied,
            "action_reason": action_reason,
            "selection_natural_loss": selection_natural_loss,
            "selection_refreshed_loss": selection_refreshed_loss,
            "selection_gain": selection_gain,
            "confirmation_natural_loss": confirmation_natural_loss,
            "confirmation_refreshed_loss": confirmation_refreshed_loss,
            "confirmation_gain": confirmation_gain,
            "audit_natural_loss": audit_natural_loss,
            "audit_refreshed_loss": audit_refreshed_loss,
            "audit_candidate_delta": audit_candidate_delta,
            "audit_applied_delta": audit_applied_delta,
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
        accuracy_eval = np.asarray([item[1] for item in validation_points], dtype=float)
        validation_accuracy_auc = float(
            np.trapezoid(accuracy_eval, rounds_eval)
            / (rounds_eval[-1] - rounds_eval[0])
        )
    else:
        validation_accuracy_auc = float("nan")
    total_probe_examples = (
        selection_probe_examples + confirmation_probe_examples + audit_probe_examples
    )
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
        "refresh_round_budget": budget,
        "refresh_candidate_rounds": refresh_candidate_rounds,
        "task_query_rounds": task_query_rounds,
        "refreshed_clients_computed": refreshed_clients_computed,
        "refreshed_clients_applied": refreshed_clients_applied,
        "selected_refreshes": selected_refreshes,
        "confirmed_refreshes": confirmed_refreshes,
        "confirmation_rejections": confirmation_rejections,
        "applied_refreshes": applied_refreshes,
        "extra_refresh_steps": extra_refresh_steps,
        "extra_refresh_examples": extra_refresh_examples,
        "audit_beneficial_candidates": (
            audit_beneficial_candidates if record_outcomes else float("nan")
        ),
        "audit_harmful_candidates": (
            audit_harmful_candidates if record_outcomes else float("nan")
        ),
        "audit_beneficial_actions": (
            audit_beneficial_actions if record_outcomes else float("nan")
        ),
        "audit_harmful_actions": (
            audit_harmful_actions if record_outcomes else float("nan")
        ),
        "cumulative_audit_candidate_gain": (
            cumulative_audit_candidate_gain if record_outcomes else float("nan")
        ),
        "cumulative_audit_applied_gain": (
            cumulative_audit_applied_gain if record_outcomes else float("nan")
        ),
        "total_local_steps": total_local_steps,
        "total_client_examples": total_client_examples,
        "selection_probe_examples": selection_probe_examples,
        "confirmation_probe_examples": confirmation_probe_examples,
        "audit_probe_examples": audit_probe_examples,
        "total_probe_examples": total_probe_examples,
        "decision_probe_to_client_ratio": (
            float((selection_probe_examples + confirmation_probe_examples) / total_client_examples)
            if total_client_examples > 0
            else float("nan")
        ),
        "total_probe_to_client_ratio": (
            float(total_probe_examples / total_client_examples)
            if total_client_examples > 0
            else float("nan")
        ),
        "refresh_compute_to_client_ratio": (
            float(extra_refresh_examples / total_client_examples)
            if total_client_examples > 0
            else float("nan")
        ),
        "max_natural_replay_error": max_natural_replay_error,
        "max_refreshed_replay_error": max_refreshed_replay_error,
        "zero_delay_rows_unchanged": int(zero_delay_integrity),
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
