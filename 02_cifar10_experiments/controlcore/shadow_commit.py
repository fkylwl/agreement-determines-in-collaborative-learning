from __future__ import annotations

import copy
import hashlib
import math
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset

from .experiment import (
    CifarData,
    configure_determinism,
    evaluate,
    flatten_parameters,
    load_vector,
    seed_everything,
)
from .horizon_branches import _apply_stack
from .model import make_cifar_model
from .phase_performance import _tensor_hash, split_direction_safety_probe
from .selective_refresh import (
    _local_messages,
    _refreshed_stack,
    action_opportunity_rounds,
)
from .task_step_routing_v2 import compatibility_risk_score, risk_budget_decision


SHADOW_COMMIT_ARMS = {
    "natural_baseline",
    "immediate_confirmed_refresh",
    "random_shadow_commit",
    "compatibility_shadow_commit",
}

SHADOW_EVENT_COLUMNS = [
    "dataset",
    "model",
    "seed",
    "operator",
    "scenario",
    "arm",
    "event_id",
    "start_round",
    "decision_round",
    "trigger_reason",
    "compatibility_risk",
    "horizon",
    "selection_mean_gain",
    "selection_lcb",
    "confirmation_mean_gain",
    "confirmation_lcb",
    "audit_mean_gain",
    "audit_lcb",
    "committed",
    "delayed_clients_at_start",
    "extra_refresh_examples",
    "extra_refresh_steps",
    "extra_refresh_uploads",
    "shadow_local_examples",
    "shadow_local_steps",
    "selection_probe_examples",
    "confirmation_probe_examples",
    "audit_probe_examples",
    "branch_schedule_match",
    "commit_model_match",
    "commit_server_state_match",
    "commit_history_match",
]


@dataclass(frozen=True)
class ShadowCommitParams:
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


def lower_confidence_bound(values: np.ndarray, z_value: float) -> tuple[float, float, float]:
    array = np.asarray(values, dtype=float)
    if array.ndim != 1 or len(array) == 0 or not np.isfinite(array).all():
        raise ValueError("LCB values must be a finite nonempty vector")
    mean = float(array.mean())
    if len(array) == 1:
        return mean, float("inf"), float("-inf")
    standard_error = float(array.std(ddof=1) / math.sqrt(len(array)))
    return mean, standard_error, mean - float(z_value) * standard_error


def discounted_accumulate(
    cumulative: np.ndarray | None,
    increment: np.ndarray,
    *,
    horizon: int,
    discount: float,
) -> np.ndarray:
    if int(horizon) < 0:
        raise ValueError("horizon must be nonnegative")
    if not 0.0 < float(discount) <= 1.0:
        raise ValueError("discount must lie in (0, 1]")
    values = np.asarray(increment, dtype=float)
    if cumulative is None:
        cumulative = np.zeros_like(values, dtype=float)
    if cumulative.shape != values.shape:
        raise ValueError("cumulative and increment shapes differ")
    return cumulative + float(discount) ** int(horizon) * values


def server_state_hash(state: dict[str, Any]) -> str:
    digest = hashlib.sha256()
    for key in sorted(state):
        value = state[key]
        digest.update(str(key).encode("utf-8"))
        if isinstance(value, torch.Tensor):
            digest.update(_tensor_hash(value).encode("ascii"))
        elif isinstance(value, list) and all(
            isinstance(item, torch.Tensor) for item in value
        ):
            for item in value:
                digest.update(_tensor_hash(item).encode("ascii"))
        else:
            digest.update(repr(value).encode("utf-8"))
    return digest.hexdigest()


def split_probe_shards(
    dataset: torch.utils.data.Dataset[Any],
    *,
    shards: int,
    seed: int,
) -> list[Subset[Any]]:
    if int(shards) < 1 or int(shards) > len(dataset):
        raise ValueError("probe shard count is incompatible with dataset size")
    indices = np.arange(len(dataset), dtype=np.int64)
    rng = np.random.default_rng(int(seed))
    rng.shuffle(indices)
    parts = np.array_split(indices, int(shards))
    return [Subset(dataset, sorted(int(value) for value in part)) for part in parts]


def random_nonoverlapping_rounds(
    opportunities: list[int],
    *,
    budget: int,
    horizon: int,
    rounds: int,
    warmup_opportunities: int,
    seed: int,
) -> set[int]:
    eligible = [
        int(value)
        for index, value in enumerate(opportunities)
        if index >= int(warmup_opportunities) and int(value) + int(horizon) < int(rounds)
    ]
    if int(budget) == 0:
        return set()
    if not eligible:
        raise ValueError("No eligible random shadow rounds")
    payload = f"{seed}:{budget}:{horizon}:action-complete-shadow"
    offset = int.from_bytes(hashlib.sha256(payload.encode("ascii")).digest()[:8], "little")
    rng = np.random.default_rng(offset)
    for _ in range(2048):
        order = rng.permutation(eligible)
        selected: list[int] = []
        for value in order:
            if all(abs(int(value) - existing) > int(horizon) for existing in selected):
                selected.append(int(value))
                if len(selected) == int(budget):
                    return set(selected)
    raise ValueError("Unable to construct the frozen random nonoverlapping schedule")


def _per_example_losses(
    *,
    template: torch.nn.Module,
    vector: torch.Tensor,
    dataset: torch.utils.data.Dataset[Any],
    batch_size: int,
    max_batches: int | None,
    device: torch.device,
) -> np.ndarray:
    model = copy.deepcopy(template).to(device)
    load_vector(model, vector)
    model.eval()
    values: list[np.ndarray] = []
    loader = DataLoader(dataset, batch_size=int(batch_size), shuffle=False, num_workers=0)
    with torch.no_grad():
        for batch_index, (inputs, targets) in enumerate(loader):
            if max_batches is not None and batch_index >= int(max_batches):
                break
            logits = model(inputs.to(device, non_blocking=True))
            losses = F.cross_entropy(
                logits, targets.to(device, non_blocking=True), reduction="none"
            )
            values.append(losses.detach().cpu().numpy().astype(float, copy=False))
    if not values:
        raise ValueError("Probe evaluation produced no examples")
    return np.concatenate(values)


def paired_loss_gain(
    *,
    template: torch.nn.Module,
    natural_vector: torch.Tensor,
    candidate_vector: torch.Tensor,
    dataset: torch.utils.data.Dataset[Any],
    batch_size: int,
    max_batches: int | None,
    device: torch.device,
) -> np.ndarray:
    natural = _per_example_losses(
        template=template,
        vector=natural_vector,
        dataset=dataset,
        batch_size=batch_size,
        max_batches=max_batches,
        device=device,
    )
    candidate = _per_example_losses(
        template=template,
        vector=candidate_vector,
        dataset=dataset,
        batch_size=batch_size,
        max_batches=max_batches,
        device=device,
    )
    if natural.shape != candidate.shape:
        raise RuntimeError("Paired probe evaluations returned different shapes")
    return natural - candidate


def _probe_settings(config: dict[str, Any], prefix: str) -> tuple[int, int | None]:
    probe_cfg = config["probe"]
    maximum = probe_cfg.get(f"{prefix}_max_batches")
    return int(probe_cfg.get(f"{prefix}_batch_size", 256)), (
        None if maximum is None else int(maximum)
    )


def _response_increment(
    *,
    template: torch.nn.Module,
    natural_vector: torch.Tensor,
    candidate_vector: torch.Tensor,
    selection_probe: torch.utils.data.Dataset[Any],
    confirmation_probe: torch.utils.data.Dataset[Any],
    audit_probe: torch.utils.data.Dataset[Any],
    config: dict[str, Any],
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, int]]:
    selection_batch, selection_max = _probe_settings(config, "selection")
    confirmation_batch, confirmation_max = _probe_settings(config, "confirmation")
    audit_batch, audit_max = _probe_settings(config, "audit")
    selection = paired_loss_gain(
        template=template,
        natural_vector=natural_vector,
        candidate_vector=candidate_vector,
        dataset=selection_probe,
        batch_size=selection_batch,
        max_batches=selection_max,
        device=device,
    )
    confirmation = paired_loss_gain(
        template=template,
        natural_vector=natural_vector,
        candidate_vector=candidate_vector,
        dataset=confirmation_probe,
        batch_size=confirmation_batch,
        max_batches=confirmation_max,
        device=device,
    )
    audit = paired_loss_gain(
        template=template,
        natural_vector=natural_vector,
        candidate_vector=candidate_vector,
        dataset=audit_probe,
        batch_size=audit_batch,
        max_batches=audit_max,
        device=device,
    )
    return selection, confirmation, audit, {
        "selection": 2 * len(selection),
        "confirmation": 2 * len(confirmation),
        "audit": 2 * len(audit),
    }


def _advance_shadow(
    *,
    active: dict[str, Any],
    template: torch.nn.Module,
    data: CifarData,
    partitions: list[np.ndarray],
    params: ShadowCommitParams,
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
        global_vector=active["vector"],
        history=active["history"],
        params=params,
        config=config,
        round_index=round_index,
        proximal_mu=proximal_mu,
        device=device,
    )
    next_vector, next_state, step = _apply_stack(
        global_vector=active["vector"],
        stack=messages["received_stack"],
        weights=messages["weights"],
        operator=params.operator,
        pre_state=active["server_state"],
        server_cfg=config.get("server_optimizer", {}),
        eps=eps,
    )
    active["vector"] = next_vector
    active["server_state"] = next_state
    active["history"].append(next_vector.clone())
    active["shadow_local_examples"] += int(messages["local_examples"])
    active["shadow_local_steps"] += int(messages["local_steps"])
    return {
        "schedule_hash": messages["schedule_hash"],
        "local_steps": int(messages["local_steps"]),
        "step_hash": _tensor_hash(step),
    }


def run_shadow_commit_cifar(
    *,
    data: CifarData,
    partitions: list[np.ndarray],
    params: ShadowCommitParams,
    config: dict[str, Any],
) -> tuple[dict[str, Any], list[dict[str, Any]], list[dict[str, Any]]]:
    seed_everything(params.seed)
    if params.arm not in SHADOW_COMMIT_ARMS:
        raise ValueError(f"Unsupported shadow-commit arm: {params.arm}")
    train_cfg = config["training"]
    eval_cfg = config["evaluation"]
    probe_cfg = config["probe"]
    controller_cfg = config["shadow_controller"]
    server_cfg = config.get("server_optimizer", {})
    eps = float(config.get("eps", 1e-12))
    device = torch.device(str(train_cfg["device"]))
    configure_determinism(bool(train_cfg.get("deterministic", True)))
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(f"CUDA requested but unavailable: {device}")
    operator = str(params.operator).lower()
    if operator not in {"fedavg", "fedprox"}:
        raise ValueError("The formal shadow controller supports FedAvg and FedProx")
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

    selection_pool, confirmation_pool = split_direction_safety_probe(
        data.control_probe,
        direction_fraction=float(probe_cfg.get("selection_fraction", 0.5)),
        seed=int(probe_cfg.get("direction_split_seed", 20260816)),
        labels=np.asarray(data.labels[data.probe_indices], dtype=np.int64),
    )
    window_budget = int(controller_cfg["shadow_window_budget"])
    selection_shards = split_probe_shards(
        selection_pool,
        shards=window_budget,
        seed=int(probe_cfg.get("selection_shard_seed", 2026082101)),
    )
    confirmation_shards = split_probe_shards(
        confirmation_pool,
        shards=window_budget,
        seed=int(probe_cfg.get("confirmation_shard_seed", 2026082102)),
    )
    selection_parent_positions = set(int(value) for value in selection_pool.indices)
    confirmation_parent_positions = set(int(value) for value in confirmation_pool.indices)
    shard_overlap = len(
        selection_parent_positions.intersection(confirmation_parent_positions)
    )
    selection_reuse = sum(len(shard.indices) for shard in selection_shards) - len(
        set().union(*(set(shard.indices) for shard in selection_shards))
    )
    confirmation_reuse = sum(len(shard.indices) for shard in confirmation_shards) - len(
        set().union(*(set(shard.indices) for shard in confirmation_shards))
    )

    horizon = int(controller_cfg["horizon"])
    discount = float(controller_cfg.get("discount", 0.95))
    z_value = float(controller_cfg.get("one_sided_z", 1.645))
    minimum_lcb = float(controller_cfg.get("minimum_horizon_lcb", 0.0))
    opportunities = action_opportunity_rounds(params.rounds, controller_cfg)
    opportunity_lookup = {value: index for index, value in enumerate(opportunities)}
    random_rounds = random_nonoverlapping_rounds(
        opportunities,
        budget=window_budget,
        horizon=horizon,
        rounds=params.rounds,
        warmup_opportunities=int(controller_cfg.get("risk_warmup", 10)),
        seed=(
            int(params.seed) * 1_000_003
            + sum(ord(value) for value in params.operator)
            + 97 * sum(ord(value) for value in params.scenario)
        ),
    )

    trace: list[dict[str, Any]] = []
    events: list[dict[str, Any]] = []
    risk_history: list[float] = []
    validation_points: list[tuple[int, float, float]] = []
    best_validation_accuracy = -1.0
    best_vector = global_vector.clone()
    active: dict[str, Any] | None = None
    next_eligible_round = 0
    triggered_windows = 0
    commits = 0
    rejected_windows = 0
    total_local_steps = 0
    total_client_examples = 0
    extra_refresh_steps = 0
    extra_refresh_examples = 0
    extra_refresh_uploads = 0
    shadow_local_steps = 0
    shadow_local_examples = 0
    selection_probe_examples = 0
    confirmation_probe_examples = 0
    audit_probe_examples = 0
    cumulative_committed_audit_gain = 0.0
    committed_audit_positive = 0
    committed_audit_negative = 0
    all_branch_schedules_match = True
    all_commit_model_match = True
    all_commit_server_state_match = True
    all_commit_history_match = True
    max_natural_replay_error = 0.0
    max_refreshed_replay_error = 0.0
    zero_delay_integrity = True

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
            observer_noise_relative=float(controller_cfg["observer_noise_relative"]),
            eps=eps,
        )
        opportunity = round_index in opportunity_lookup
        trigger = False
        trigger_reason = "not_opportunity"
        event_started = 0
        event_decided = 0
        event_committed = 0
        event_selection_lcb = float("nan")
        event_confirmation_lcb = float("nan")
        event_audit_gain = float("nan")

        if active is not None:
            if opportunity and params.arm == "compatibility_shadow_commit":
                risk_history.append(float(risk["compatibility_risk"]))
            shadow_record = _advance_shadow(
                active=active,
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
            all_branch_schedules_match = all_branch_schedules_match and bool(
                shadow_record["schedule_hash"] == messages["schedule_hash"]
                and int(shadow_record["local_steps"]) == int(messages["local_steps"])
            )
            global_vector = natural_vector
            server_state = natural_state
            history.append(global_vector.clone())
            active["current_horizon"] += 1
            current_horizon = int(active["current_horizon"])
            selection, confirmation, audit, probe_counts = _response_increment(
                template=template,
                natural_vector=global_vector,
                candidate_vector=active["vector"],
                selection_probe=active["selection_probe"],
                confirmation_probe=active["confirmation_probe"],
                audit_probe=data.audit_probe,
                config=config,
                device=device,
            )
            active["selection_cumulative"] = discounted_accumulate(
                active["selection_cumulative"], selection,
                horizon=current_horizon, discount=discount,
            )
            active["confirmation_cumulative"] = discounted_accumulate(
                active["confirmation_cumulative"], confirmation,
                horizon=current_horizon, discount=discount,
            )
            active["audit_cumulative"] = discounted_accumulate(
                active["audit_cumulative"], audit,
                horizon=current_horizon, discount=discount,
            )
            active["selection_probe_examples"] += probe_counts["selection"]
            active["confirmation_probe_examples"] += probe_counts["confirmation"]
            active["audit_probe_examples"] += probe_counts["audit"]
            if current_horizon == horizon:
                selection_mean, _, selection_lcb = lower_confidence_bound(
                    active["selection_cumulative"], z_value
                )
                confirmation_mean, _, confirmation_lcb = lower_confidence_bound(
                    active["confirmation_cumulative"], z_value
                )
                audit_mean, _, audit_lcb = lower_confidence_bound(
                    active["audit_cumulative"], z_value
                )
                selected = selection_lcb > minimum_lcb
                committed = bool(selected and confirmation_lcb > minimum_lcb)
                commit_model_match = True
                commit_server_state_match = True
                commit_history_match = True
                if committed:
                    expected_model_hash = _tensor_hash(active["vector"])
                    expected_state_hash = server_state_hash(active["server_state"])
                    expected_history_length = len(active["history"])
                    expected_history_tail = _tensor_hash(active["history"][-1])
                    global_vector = active["vector"]
                    server_state = active["server_state"]
                    history = active["history"]
                    commit_model_match = _tensor_hash(global_vector) == expected_model_hash
                    commit_server_state_match = (
                        server_state_hash(server_state) == expected_state_hash
                    )
                    commit_history_match = bool(
                        len(history) == expected_history_length
                        and _tensor_hash(history[-1]) == expected_history_tail
                        and torch.equal(history[-1], global_vector)
                    )
                    all_commit_model_match = all_commit_model_match and commit_model_match
                    all_commit_server_state_match = (
                        all_commit_server_state_match and commit_server_state_match
                    )
                    all_commit_history_match = (
                        all_commit_history_match and commit_history_match
                    )
                    commits += 1
                    cumulative_committed_audit_gain += audit_mean
                    committed_audit_positive += int(audit_mean > 0.0)
                    committed_audit_negative += int(audit_mean < 0.0)
                else:
                    rejected_windows += 1
                event_decided = 1
                event_committed = int(committed)
                event_selection_lcb = selection_lcb
                event_confirmation_lcb = confirmation_lcb
                event_audit_gain = audit_mean
                shadow_local_steps += int(active["shadow_local_steps"])
                shadow_local_examples += int(active["shadow_local_examples"])
                selection_probe_examples += int(active["selection_probe_examples"])
                confirmation_probe_examples += int(active["confirmation_probe_examples"])
                audit_probe_examples += int(active["audit_probe_examples"])
                events.append({
                    "dataset": dataset_name,
                    "model": model_name,
                    "seed": int(params.seed),
                    "operator": operator,
                    "scenario": params.scenario,
                    "arm": params.arm,
                    "event_id": int(active["event_id"]),
                    "start_round": int(active["start_round"]),
                    "decision_round": round_index + 1,
                    "trigger_reason": str(active["trigger_reason"]),
                    "compatibility_risk": float(active["compatibility_risk"]),
                    "horizon": horizon,
                    "selection_mean_gain": selection_mean,
                    "selection_lcb": selection_lcb,
                    "confirmation_mean_gain": confirmation_mean,
                    "confirmation_lcb": confirmation_lcb,
                    "audit_mean_gain": audit_mean,
                    "audit_lcb": audit_lcb,
                    "committed": int(committed),
                    "delayed_clients_at_start": int(active["delayed_clients_at_start"]),
                    "extra_refresh_examples": int(active["extra_refresh_examples"]),
                    "extra_refresh_steps": int(active["extra_refresh_steps"]),
                    "extra_refresh_uploads": int(active["extra_refresh_uploads"]),
                    "shadow_local_examples": int(active["shadow_local_examples"]),
                    "shadow_local_steps": int(active["shadow_local_steps"]),
                    "selection_probe_examples": int(active["selection_probe_examples"]),
                    "confirmation_probe_examples": int(active["confirmation_probe_examples"]),
                    "audit_probe_examples": int(active["audit_probe_examples"]),
                    "branch_schedule_match": int(all_branch_schedules_match),
                    "commit_model_match": int(commit_model_match),
                    "commit_server_state_match": int(commit_server_state_match),
                    "commit_history_match": int(commit_history_match),
                })
                active = None
        else:
            eligible = bool(
                opportunity
                and round_index >= next_eligible_round
                and round_index + horizon < params.rounds
                and triggered_windows < window_budget
            )
            if params.arm in {
                "compatibility_shadow_commit",
                "immediate_confirmed_refresh",
            } and opportunity:
                if eligible:
                    force_smoke = bool(controller_cfg.get("force_first_eligible", False))
                    if force_smoke and str(config.get("protocol", {}).get("stage")) != "smoke":
                        raise ValueError("force_first_eligible is restricted to smoke tests")
                    if force_smoke and triggered_windows == 0:
                        trigger, trigger_reason = True, "smoke_forced_window"
                    else:
                        trigger, trigger_reason = risk_budget_decision(
                            float(risk["compatibility_risk"]),
                            risk_history,
                            opportunity_index=opportunity_lookup[round_index],
                            total_opportunities=len(opportunities),
                            budget=window_budget,
                            used=triggered_windows,
                            quantile=float(controller_cfg.get("risk_quantile", 0.65)),
                            warmup=int(controller_cfg.get("risk_warmup", 10)),
                            absolute_threshold=float(
                                controller_cfg.get("absolute_risk_threshold", 1.0)
                            ),
                        )
                elif round_index < next_eligible_round:
                    trigger_reason = "cooldown"
                elif triggered_windows >= window_budget:
                    trigger_reason = "budget_exhausted"
                else:
                    trigger_reason = "insufficient_future_horizon"
            elif params.arm == "random_shadow_commit" and opportunity:
                trigger = round_index in random_rounds
                trigger_reason = "frozen_random_window" if trigger else "random_skip"
            elif params.arm == "natural_baseline" and opportunity:
                trigger_reason = "natural_no_action"
            if opportunity:
                risk_history.append(float(risk["compatibility_risk"]))

            if trigger:
                event_started = 1
                event_id = triggered_windows + 1
                shard_index = triggered_windows
                triggered_windows += 1
                next_eligible_round = round_index + horizon + 1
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
                    float(
                        torch.linalg.norm(
                            refreshed_vector - (global_vector + refreshed_step)
                        ).item()
                    ),
                )
                extra_refresh_steps += int(refreshed["extra_steps"])
                extra_refresh_examples += int(refreshed["extra_examples"])
                extra_refresh_uploads += int(refreshed["refreshed_clients"])
                selection, confirmation, audit, probe_counts = _response_increment(
                    template=template,
                    natural_vector=natural_vector,
                    candidate_vector=refreshed_vector,
                    selection_probe=selection_shards[shard_index],
                    confirmation_probe=confirmation_shards[shard_index],
                    audit_probe=data.audit_probe,
                    config=config,
                    device=device,
                )
                if params.arm == "immediate_confirmed_refresh":
                    selection_mean, _, selection_lcb = lower_confidence_bound(
                        selection, z_value
                    )
                    confirmation_mean, _, confirmation_lcb = lower_confidence_bound(
                        confirmation, z_value
                    )
                    audit_mean, _, audit_lcb = lower_confidence_bound(audit, z_value)
                    committed = bool(
                        selection_lcb > minimum_lcb
                        and confirmation_lcb > minimum_lcb
                    )
                    expected_vector = refreshed_vector if committed else natural_vector
                    expected_state = refreshed_state if committed else natural_state
                    global_vector = refreshed_vector if committed else natural_vector
                    server_state = refreshed_state if committed else natural_state
                    history.append(global_vector.clone())
                    commit_model_match = torch.equal(global_vector, expected_vector)
                    commit_server_state_match = (
                        server_state_hash(server_state) == server_state_hash(expected_state)
                    )
                    commit_history_match = bool(
                        torch.equal(history[-1], global_vector)
                        and len(history) == round_index + 2
                    )
                    all_commit_model_match = all_commit_model_match and commit_model_match
                    all_commit_server_state_match = (
                        all_commit_server_state_match and commit_server_state_match
                    )
                    all_commit_history_match = (
                        all_commit_history_match and commit_history_match
                    )
                    commits += int(committed)
                    rejected_windows += int(not committed)
                    if committed:
                        cumulative_committed_audit_gain += audit_mean
                        committed_audit_positive += int(audit_mean > 0.0)
                        committed_audit_negative += int(audit_mean < 0.0)
                    selection_probe_examples += probe_counts["selection"]
                    confirmation_probe_examples += probe_counts["confirmation"]
                    audit_probe_examples += probe_counts["audit"]
                    event_decided = 1
                    event_committed = int(committed)
                    event_selection_lcb = selection_lcb
                    event_confirmation_lcb = confirmation_lcb
                    event_audit_gain = audit_mean
                    events.append({
                        "dataset": dataset_name,
                        "model": model_name,
                        "seed": int(params.seed),
                        "operator": operator,
                        "scenario": params.scenario,
                        "arm": params.arm,
                        "event_id": event_id,
                        "start_round": round_index + 1,
                        "decision_round": round_index + 1,
                        "trigger_reason": trigger_reason,
                        "compatibility_risk": float(risk["compatibility_risk"]),
                        "horizon": 0,
                        "selection_mean_gain": selection_mean,
                        "selection_lcb": selection_lcb,
                        "confirmation_mean_gain": confirmation_mean,
                        "confirmation_lcb": confirmation_lcb,
                        "audit_mean_gain": audit_mean,
                        "audit_lcb": audit_lcb,
                        "committed": int(committed),
                        "delayed_clients_at_start": int(
                            sum(int(value) > 0 for value in messages["delays"])
                        ),
                        "extra_refresh_examples": int(refreshed["extra_examples"]),
                        "extra_refresh_steps": int(refreshed["extra_steps"]),
                        "extra_refresh_uploads": int(refreshed["refreshed_clients"]),
                        "shadow_local_examples": 0,
                        "shadow_local_steps": 0,
                        "selection_probe_examples": probe_counts["selection"],
                        "confirmation_probe_examples": probe_counts["confirmation"],
                        "audit_probe_examples": probe_counts["audit"],
                        "branch_schedule_match": 1,
                        "commit_model_match": int(commit_model_match),
                        "commit_server_state_match": int(commit_server_state_match),
                        "commit_history_match": int(commit_history_match),
                    })
                else:
                    global_vector = natural_vector
                    server_state = natural_state
                    history.append(global_vector.clone())
                    active = {
                        "event_id": event_id,
                        "start_round": round_index + 1,
                        "trigger_reason": trigger_reason,
                        "compatibility_risk": float(risk["compatibility_risk"]),
                        "delayed_clients_at_start": int(
                            sum(int(value) > 0 for value in messages["delays"])
                        ),
                        "selection_probe": selection_shards[shard_index],
                        "confirmation_probe": confirmation_shards[shard_index],
                        "selection_cumulative": discounted_accumulate(
                            None, selection, horizon=0, discount=discount
                        ),
                        "confirmation_cumulative": discounted_accumulate(
                            None, confirmation, horizon=0, discount=discount
                        ),
                        "audit_cumulative": discounted_accumulate(
                            None, audit, horizon=0, discount=discount
                        ),
                        "selection_probe_examples": probe_counts["selection"],
                        "confirmation_probe_examples": probe_counts["confirmation"],
                        "audit_probe_examples": probe_counts["audit"],
                        "current_horizon": 0,
                        "vector": refreshed_vector,
                        "server_state": copy.deepcopy(refreshed_state),
                        "history": [value.clone() for value in history[:-1]]
                        + [refreshed_vector.clone()],
                        "extra_refresh_examples": int(refreshed["extra_examples"]),
                        "extra_refresh_steps": int(refreshed["extra_steps"]),
                        "extra_refresh_uploads": int(refreshed["refreshed_clients"]),
                        "shadow_local_examples": 0,
                        "shadow_local_steps": 0,
                    }
            else:
                global_vector = natural_vector
                server_state = natural_state
                history.append(global_vector.clone())

        validation_loss = float("nan")
        validation_accuracy = float("nan")
        if (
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
                (round_index, float(validation_loss), float(validation_accuracy))
            )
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
            "triggered": int(trigger),
            "trigger_reason": trigger_reason,
            "event_started": event_started,
            "shadow_active": int(active is not None),
            "event_decided": event_decided,
            "event_committed": event_committed,
            "selection_lcb": event_selection_lcb,
            "confirmation_lcb": event_confirmation_lcb,
            "audit_gain": event_audit_gain,
            "validation_loss": validation_loss,
            "validation_accuracy": validation_accuracy,
            "global_sha256": _tensor_hash(global_vector),
        })

    if active is not None:
        raise RuntimeError("A shadow window remained active after the final round")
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
    rounds_eval = np.asarray([item[0] for item in validation_points], dtype=float)
    losses_eval = np.asarray([item[1] for item in validation_points], dtype=float)
    accuracies_eval = np.asarray([item[2] for item in validation_points], dtype=float)
    if len(rounds_eval) >= 2:
        span = rounds_eval[-1] - rounds_eval[0]
        validation_loss_auc = float(np.trapezoid(losses_eval, rounds_eval) / span)
        validation_accuracy_auc = float(
            np.trapezoid(accuracies_eval, rounds_eval) / span
        )
    else:
        validation_loss_auc = validation_accuracy_auc = float("nan")
    deployment_probe_examples = selection_probe_examples + confirmation_probe_examples
    deployment_extra_examples = (
        extra_refresh_examples + shadow_local_examples + deployment_probe_examples
    )
    summary = {
        "dataset": dataset_name,
        "model": model_name,
        "seed": int(params.seed),
        "operator": operator,
        "scenario": params.scenario,
        "arm": params.arm,
        "rounds": int(params.rounds),
        "horizon": horizon,
        "action_opportunities": len(opportunities),
        "shadow_window_budget": window_budget,
        "triggered_windows": triggered_windows,
        "commits": commits,
        "rejected_windows": rejected_windows,
        "total_local_steps": total_local_steps,
        "total_client_examples": total_client_examples,
        "extra_refresh_steps": extra_refresh_steps,
        "extra_refresh_examples": extra_refresh_examples,
        "extra_refresh_uploads": extra_refresh_uploads,
        "shadow_local_steps": shadow_local_steps,
        "shadow_local_examples": shadow_local_examples,
        "selection_probe_examples": selection_probe_examples,
        "confirmation_probe_examples": confirmation_probe_examples,
        "audit_probe_examples": audit_probe_examples,
        "deployment_extra_examples": deployment_extra_examples,
        "deployment_overhead_ratio": float(
            deployment_extra_examples / total_client_examples
        ),
        "cumulative_committed_audit_gain": cumulative_committed_audit_gain,
        "committed_audit_positive": committed_audit_positive,
        "committed_audit_negative": committed_audit_negative,
        "branch_schedule_match": int(all_branch_schedules_match),
        "commit_model_match": int(all_commit_model_match),
        "commit_server_state_match": int(all_commit_server_state_match),
        "commit_history_match": int(all_commit_history_match),
        "probe_shard_overlap": shard_overlap,
        "selection_probe_reuse": selection_reuse,
        "confirmation_probe_reuse": confirmation_reuse,
        "zero_delay_rows_unchanged": int(zero_delay_integrity),
        "max_natural_replay_error": max_natural_replay_error,
        "max_refreshed_replay_error": max_refreshed_replay_error,
        "validation_loss_auc": validation_loss_auc,
        "validation_accuracy_auc": validation_accuracy_auc,
        "validation_loss_worst": float(losses_eval.max()),
        "validation_accuracy_worst": float(accuracies_eval.min()),
        "validation_accuracy_best": best_validation_accuracy,
        "test_loss_final": test_loss_final,
        "test_accuracy_final": test_accuracy_final,
        "test_loss_valbest": test_loss_valbest,
        "test_accuracy_valbest": test_accuracy_valbest,
        "final_model_sha256": _tensor_hash(global_vector),
        "valbest_model_sha256": _tensor_hash(best_vector),
    }
    return summary, trace, events
