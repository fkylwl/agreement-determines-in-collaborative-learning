from __future__ import annotations

from dataclasses import dataclass
import hashlib
from typing import Any

import numpy as np
import torch

from .accuracy_aligned_aggregation import _client_candidate_responses, _make_model
from .decentralized_signed_margin import aggregate_sufficient_margin
from .experiment import (
    CifarData,
    configure_determinism,
    evaluate,
    flatten_parameters,
    seed_everything,
)
from .horizon_branches import _apply_stack, _local_messages
from .party_selective_headroom import (
    deterministic_nonidentity_permutation,
    party_selective_weights,
    select_one_se_candidate,
)
from .phase_performance import _tensor_hash
from .response_state_aggregation import rotating_response_indices, select_response_theta
from .staleness_weight_headroom import staleness_adjusted_weights


PARTY_PROPAGATION_ARMS = {
    "natural",
    "global_ce_response",
    "party_selective_commit",
    "shuffled_party_commit",
    "confidence_party_commit",
    "shuffled_confidence_party_commit",
}

CONFIDENCE_PARTY_ARMS = {
    "confidence_party_commit",
    "shuffled_confidence_party_commit",
}

LEGACY_PARTY_ARMS = {
    "party_selective_commit",
    "shuffled_party_commit",
}


@dataclass(frozen=True)
class PartyPropagationParams:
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


def select_confident_candidate(
    correctness_means: list[float],
    correctness_ses: list[float],
    loss_means: list[float],
    *,
    z_value: float,
) -> tuple[int, list[bool], list[float]]:
    if not (
        len(correctness_means) == len(correctness_ses) == len(loss_means)
        and correctness_means
    ):
        raise ValueError("Confidence-gated response vectors are incompatible")
    if float(z_value) < 0.0:
        raise ValueError("correctness_z_value must be nonnegative")
    lcbs = [
        float(mean) - float(z_value) * float(se)
        for mean, se in zip(correctness_means, correctness_ses, strict=True)
    ]
    eligible = [False] + [value > 0.0 for value in lcbs[1:]]
    supported = [index for index, value in enumerate(eligible) if value]
    if not supported:
        return 0, eligible, lcbs
    best_loss = max(float(loss_means[index]) for index in supported)
    tied = [index for index in supported if float(loss_means[index]) == best_loss]
    selected = min(
        tied,
        key=lambda index: (-lcbs[index], index),
    )
    return selected, eligible, lcbs


def _aggregate_response(
    natural_losses: np.ndarray,
    natural_correct: np.ndarray,
    candidate_losses: np.ndarray,
    candidate_correct: np.ndarray,
    population_sizes: np.ndarray,
    *,
    samples: int,
    confidence: float,
) -> dict[str, float]:
    output: dict[str, float] = {}
    for prefix, gains in [
        ("loss", natural_losses - candidate_losses),
        ("correctness", candidate_correct - natural_correct),
    ]:
        client_means = gains.mean(axis=1)
        client_ses = gains.std(axis=1, ddof=1) / np.sqrt(int(samples))
        aggregate = aggregate_sufficient_margin(
            client_means,
            client_ses,
            population_sizes,
            samples_per_client=int(samples),
            confidence=float(confidence),
        )
        output[f"{prefix}_mean"] = float(aggregate["mean"])
        output[f"{prefix}_se"] = float(aggregate["se"])
    output["repair_rate"] = float(np.mean(
        (natural_correct == 0.0) & (candidate_correct == 1.0)
    ))
    output["harm_rate"] = float(np.mean(
        (natural_correct == 1.0) & (candidate_correct == 0.0)
    ))
    return output


def endpoint_outcomes_recorded(config: dict[str, Any]) -> bool:
    stage = str(config.get("protocol", {}).get("stage", "")).lower()
    if stage == "smoke":
        return True
    if stage == "development":
        return False
    raise ValueError(f"Unsupported party-propagation stage: {stage!r}")


def run_party_selective_propagation_cifar(
    *,
    data: CifarData,
    partitions: list[np.ndarray],
    selection_indices: list[np.ndarray],
    audit_indices: list[np.ndarray],
    params: PartyPropagationParams,
    config: dict[str, Any],
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    seed_everything(params.seed)
    if params.arm not in PARTY_PROPAGATION_ARMS:
        raise ValueError(f"Unsupported propagation arm: {params.arm}")
    cfg = config["party_selective_propagation"]
    train_cfg = config["training"]
    eval_cfg = config["evaluation"]
    eps = float(config.get("eps", 1e-12))
    device = torch.device(str(train_cfg["device"]))
    configure_determinism(bool(train_cfg.get("deterministic", True)))
    if str(params.operator).lower() != "fedadam":
        raise ValueError("Party-selective propagation is initially FedAdam-only")
    candidate_thetas = [float(value) for value in cfg["global_candidate_thetas"]]
    if candidate_thetas != [0.0, 0.25, 0.5]:
        raise ValueError("The global CE comparator requires the frozen theta grid")
    samples = int(cfg["samples_per_client"])
    confidence = float(cfg.get("response_confidence", 0.95))
    one_se_multiplier = float(cfg.get("one_se_multiplier", 1.0))
    downweight_factor = float(cfg.get("downweight_factor", 0.5))
    interval = int(cfg.get("decision_interval", 5))
    first_round = int(cfg.get("first_decision_round", 9))
    last_round = int(cfg.get("last_decision_round", params.rounds - 1))
    response_seed = int(cfg.get("response_seed", 2026082411))
    margin_temperature = float(cfg.get("margin_temperature", 1.0))
    switch_penalty = float(cfg.get("global_switch_penalty", 0.001))
    scalar_bits = int(cfg.get("scalar_bits", 32))
    correctness_z_value = float(cfg.get("correctness_z_value", 1.0))
    party_selection_mode = str(cfg.get("party_selection_mode", "one_se"))
    if party_selection_mode not in {"one_se", "confidence_gate"}:
        raise ValueError(
            f"Unsupported party_selection_mode: {party_selection_mode!r}"
        )
    allowed_party_arms = (
        CONFIDENCE_PARTY_ARMS
        if party_selection_mode == "confidence_gate"
        else LEGACY_PARTY_ARMS
    )
    if params.arm in (CONFIDENCE_PARTY_ARMS | LEGACY_PARTY_ARMS):
        if params.arm not in allowed_party_arms:
            raise ValueError(
                f"Arm {params.arm!r} is incompatible with "
                f"party_selection_mode={party_selection_mode!r}"
            )
    population_sizes = np.asarray([
        len(train) + len(selection) + len(audit)
        for train, selection, audit in zip(
            partitions, selection_indices, audit_indices, strict=True
        )
    ], dtype=float)
    selection_hash = hashlib.sha256()
    audit_hash = hashlib.sha256()
    overlap = 0
    for client_id, (train, selection, audit) in enumerate(zip(
        partitions, selection_indices, audit_indices, strict=True
    )):
        selection_hash.update(f"{client_id}:".encode("ascii"))
        selection_hash.update(np.asarray(selection, dtype=np.int64).tobytes())
        audit_hash.update(f"{client_id}:".encode("ascii"))
        audit_hash.update(np.asarray(audit, dtype=np.int64).tobytes())
        train_set = set(int(value) for value in train)
        selection_set = set(int(value) for value in selection)
        audit_set = set(int(value) for value in audit)
        overlap += len(train_set & selection_set)
        overlap += len(train_set & audit_set)
        overlap += len(selection_set & audit_set)
    template = _make_model(config)
    global_vector = flatten_parameters(template)
    initial_hash = _tensor_hash(global_vector)
    history = [global_vector.clone()]
    server_state: dict[str, Any] = {}
    previous_global_theta = 0.0
    trace: list[dict[str, Any]] = []
    validation_points: list[tuple[int, float, float]] = []
    total_local_steps = 0
    total_local_examples = 0
    total_candidate_models = 0
    total_selection_examples = 0
    total_audit_examples = 0
    total_response_upload_bits = 0
    max_step_replay_error = 0.0
    decisions = 0
    nonnatural_commits = 0
    exclusions = 0
    downweights = 0
    cumulative_audit_correctness_gain = 0.0
    cumulative_audit_loss_gain = 0.0
    audit_positive_actions = 0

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
            proximal_mu=0.0,
            device=device,
        )
        total_local_steps += int(messages["local_steps"])
        total_local_examples += int(messages["local_examples"])
        natural_vector, natural_state, natural_step = _apply_stack(
            global_vector=global_vector,
            stack=messages["received_stack"],
            weights=messages["weights"],
            operator=params.operator,
            pre_state=server_state,
            server_cfg=config.get("server_optimizer", {}),
            eps=eps,
        )
        scheduled_party_round = (
            first_round <= round_index <= last_round
            and (round_index - first_round) % interval == 0
        )
        decision_round = bool(
            params.arm == "global_ce_response"
            or (
                params.arm in (LEGACY_PARTY_ARMS | CONFIDENCE_PARTY_ARMS)
                and scheduled_party_round
            )
        )
        chosen_vector = natural_vector
        chosen_state = natural_state
        chosen_step = natural_step
        action = "natural"
        selected_client_id = -1
        selected_slot = -1
        selected_theta = 0.0
        response_source = "natural"
        response_source_indices = ""
        selected_correctness_mean = 0.0
        selected_correctness_se = 0.0
        selected_correctness_lcb = 0.0
        selected_loss_mean = 0.0
        audit_correctness_gain = 0.0
        audit_loss_gain = 0.0
        audit_repair_rate = 0.0
        audit_harm_rate = 0.0
        candidate_count = 1
        near_best_count = 1
        if decision_round:
            selection_round_indices = [
                rotating_response_indices(
                    values,
                    samples=samples,
                    round_index=round_index,
                    seed=response_seed + params.seed * 101 + client_id * 10_007,
                )
                for client_id, values in enumerate(selection_indices)
            ]
            audit_round_indices = [
                rotating_response_indices(
                    values,
                    samples=samples,
                    round_index=round_index,
                    seed=response_seed + 999_983 + params.seed * 103
                    + client_id * 10_009,
                )
                for client_id, values in enumerate(audit_indices)
            ]
            if params.arm == "global_ce_response":
                candidates = []
                for theta in candidate_thetas:
                    weights = staleness_adjusted_weights(
                        messages["weights"], messages["delays"], theta, eps=eps
                    )
                    vector, state, step = _apply_stack(
                        global_vector=global_vector,
                        stack=messages["received_stack"],
                        weights=weights,
                        operator=params.operator,
                        pre_state=server_state,
                        server_cfg=config.get("server_optimizer", {}),
                        eps=eps,
                    )
                    candidates.append((theta, vector, state, step))
                selection_responses = [
                    _client_candidate_responses(
                        template=template, vector=item[1], data=data,
                        client_indices=selection_round_indices,
                        margin_temperature=margin_temperature, device=device,
                    )
                    for item in candidates
                ]
                natural_response = selection_responses[0]
                loss_means = []
                for response in selection_responses:
                    metric = _aggregate_response(
                        natural_response[0], natural_response[2],
                        response[0], response[2], population_sizes,
                        samples=samples, confidence=confidence,
                    )
                    loss_means.append(metric["loss_mean"])
                selected_index, _ = select_response_theta(
                    candidate_thetas,
                    loss_means,
                    previous_theta=previous_global_theta,
                    switch_penalty=switch_penalty,
                )
                selected_theta, chosen_vector, chosen_state, chosen_step = candidates[selected_index]
                previous_global_theta = float(selected_theta)
                action = "global_theta"
                response_source = str(selected_theta)
                response_source_indices = ",".join(
                    str(index) for index in range(len(candidates))
                )
                candidate_count = len(candidates)
                near_best_count = 1
                total_response_upload_bits += (
                    len(partitions) * candidate_count * 2 * scalar_bits
                )
            else:
                selected_clients = [int(value) for value in messages["selected"]]
                candidates: list[dict[str, Any]] = [{
                    "id": "natural", "action": "natural", "slot": -1,
                    "client_id": -1, "vector": natural_vector,
                    "state": natural_state, "step": natural_step,
                }]
                for slot, client_id in enumerate(selected_clients):
                    for candidate_action in ["downweight", "exclude"]:
                        weights = party_selective_weights(
                            messages["weights"], slot=slot,
                            mode=candidate_action,
                            downweight_factor=downweight_factor,
                        )
                        vector, state, step = _apply_stack(
                            global_vector=global_vector,
                            stack=messages["received_stack"],
                            weights=weights,
                            operator=params.operator,
                            pre_state=server_state,
                            server_cfg=config.get("server_optimizer", {}),
                            eps=eps,
                        )
                        candidates.append({
                            "id": f"{candidate_action}_slot{slot}",
                            "action": candidate_action, "slot": slot,
                            "client_id": client_id, "vector": vector,
                            "state": state, "step": step,
                        })
                selection_responses = [
                    _client_candidate_responses(
                        template=template, vector=item["vector"], data=data,
                        client_indices=selection_round_indices,
                        margin_temperature=margin_temperature, device=device,
                    )
                    for item in candidates
                ]
                natural_response = selection_responses[0]
                metrics = [
                    _aggregate_response(
                        natural_response[0], natural_response[2],
                        response[0], response[2], population_sizes,
                        samples=samples, confidence=confidence,
                    )
                    for response in selection_responses
                ]
                correctness_means = [value["correctness_mean"] for value in metrics]
                correctness_ses = [value["correctness_se"] for value in metrics]
                loss_means = [value["loss_mean"] for value in metrics]
                response_sources = list(range(len(candidates)))
                if params.arm in {
                    "shuffled_party_commit", "shuffled_confidence_party_commit"
                }:
                    permutation = deterministic_nonidentity_permutation(
                        len(candidates) - 1,
                        seed=params.seed,
                        round_index=round_index,
                    )
                    shuffled_correctness = list(correctness_means)
                    shuffled_ses = list(correctness_ses)
                    shuffled_loss = list(loss_means)
                    for destination, source_offset in enumerate(permutation, start=1):
                        source = int(source_offset) + 1
                        shuffled_correctness[destination] = correctness_means[source]
                        shuffled_ses[destination] = correctness_ses[source]
                        shuffled_loss[destination] = loss_means[source]
                        response_sources[destination] = source
                    correctness_means = shuffled_correctness
                    correctness_ses = shuffled_ses
                    loss_means = shuffled_loss
                if params.arm in CONFIDENCE_PARTY_ARMS:
                    selected_index, near_best, correctness_lcbs = (
                        select_confident_candidate(
                            correctness_means,
                            correctness_ses,
                            loss_means,
                            z_value=correctness_z_value,
                        )
                    )
                else:
                    selected_index, near_best = select_one_se_candidate(
                        correctness_means,
                        correctness_ses,
                        loss_means,
                        one_se_multiplier=one_se_multiplier,
                    )
                    correctness_lcbs = [
                        float(mean) - correctness_z_value * float(se)
                        for mean, se in zip(
                            correctness_means, correctness_ses, strict=True
                        )
                    ]
                selected = candidates[selected_index]
                chosen_vector = selected["vector"]
                chosen_state = selected["state"]
                chosen_step = selected["step"]
                action = str(selected["action"])
                selected_client_id = int(selected["client_id"])
                selected_slot = int(selected["slot"])
                response_source = candidates[response_sources[selected_index]]["id"]
                response_source_indices = ",".join(
                    str(index) for index in response_sources
                )
                selected_correctness_mean = correctness_means[selected_index]
                selected_correctness_se = correctness_ses[selected_index]
                selected_correctness_lcb = correctness_lcbs[selected_index]
                selected_loss_mean = loss_means[selected_index]
                candidate_count = len(candidates)
                near_best_count = int(sum(near_best))
                total_response_upload_bits += (
                    len(partitions) * candidate_count * 4 * scalar_bits
                )
            audit_natural = _client_candidate_responses(
                template=template, vector=natural_vector, data=data,
                client_indices=audit_round_indices,
                margin_temperature=margin_temperature, device=device,
            )
            audit_chosen = _client_candidate_responses(
                template=template, vector=chosen_vector, data=data,
                client_indices=audit_round_indices,
                margin_temperature=margin_temperature, device=device,
            )
            audit_metric = _aggregate_response(
                audit_natural[0], audit_natural[2],
                audit_chosen[0], audit_chosen[2], population_sizes,
                samples=samples, confidence=confidence,
            )
            audit_correctness_gain = audit_metric["correctness_mean"]
            audit_loss_gain = audit_metric["loss_mean"]
            audit_repair_rate = audit_metric["repair_rate"]
            audit_harm_rate = audit_metric["harm_rate"]
            cumulative_audit_correctness_gain += audit_correctness_gain
            cumulative_audit_loss_gain += audit_loss_gain
            audit_positive_actions += int(audit_correctness_gain > 0.0)
            decisions += 1
            nonnatural_commits += int(action != "natural")
            exclusions += int(action == "exclude")
            downweights += int(action == "downweight")
            total_candidate_models += candidate_count
            total_selection_examples += candidate_count * len(partitions) * samples
            total_audit_examples += 2 * len(partitions) * samples
        replay_error = float(torch.linalg.norm(
            chosen_vector - (global_vector + chosen_step)
        ).item())
        max_step_replay_error = max(max_step_replay_error, replay_error)
        global_vector = chosen_vector
        server_state = chosen_state
        history.append(global_vector.clone())
        validation_loss = float("nan")
        validation_accuracy = float("nan")
        if (
            round_index % max(1, int(eval_cfg.get("interval", 5))) == 0
            or round_index == params.rounds - 1
        ):
            validation_loss, validation_accuracy = evaluate(
                template, global_vector, data.validation,
                batch_size=int(eval_cfg.get("batch_size", 256)),
                max_batches=(
                    None if eval_cfg.get("max_validation_batches") is None
                    else int(eval_cfg["max_validation_batches"])
                ), device=device,
            )
            validation_points.append(
                (round_index, float(validation_loss), float(validation_accuracy))
            )
        trace.append({
            "dataset": str(config["dataset"].get("name", "cifar10")),
            "model": str(train_cfg.get("model", "resnet8")),
            "seed": int(params.seed), "operator": str(params.operator),
            "scenario": params.scenario, "arm": params.arm,
            "round": round_index, "communication_round": round_index + 1,
            "schedule_hash": messages["schedule_hash"],
            "decision_round": int(decision_round), "action": action,
            "selected_client_id": selected_client_id,
            "selected_slot": selected_slot, "selected_theta": selected_theta,
            "response_source": response_source,
            "response_source_indices": response_source_indices,
            "selected_correctness_mean": selected_correctness_mean,
            "selected_correctness_se": selected_correctness_se,
            "selected_correctness_lcb": selected_correctness_lcb,
            "selected_loss_mean": selected_loss_mean,
            "candidate_count": candidate_count,
            "near_best_count": near_best_count,
            "audit_correctness_gain": audit_correctness_gain,
            "audit_loss_gain": audit_loss_gain,
            "audit_repair_rate": audit_repair_rate,
            "audit_harm_rate": audit_harm_rate,
            "validation_loss": validation_loss,
            "validation_accuracy": validation_accuracy,
        })

    final_validation_loss, final_validation_accuracy = evaluate(
        template, global_vector, data.validation,
        batch_size=int(eval_cfg.get("batch_size", 256)),
        max_batches=(
            None if eval_cfg.get("max_validation_batches") is None
            else int(eval_cfg["max_validation_batches"])
        ), device=device,
    )
    if endpoint_outcomes_recorded(config):
        final_test_loss, final_test_accuracy = evaluate(
            template, global_vector, data.test,
            batch_size=int(eval_cfg.get("batch_size", 256)),
            max_batches=(
                None if eval_cfg.get("max_test_batches") is None
                else int(eval_cfg["max_test_batches"])
            ), device=device,
        )
    else:
        final_test_loss = float("nan")
        final_test_accuracy = float("nan")
    rounds_eval = np.asarray([value[0] for value in validation_points], dtype=float)
    losses = np.asarray([value[1] for value in validation_points], dtype=float)
    accuracies = np.asarray([value[2] for value in validation_points], dtype=float)
    span = float(rounds_eval[-1] - rounds_eval[0])
    summary = {
        "dataset": str(config["dataset"].get("name", "cifar10")),
        "model": str(train_cfg.get("model", "resnet8")),
        "seed": int(params.seed), "operator": str(params.operator),
        "scenario": params.scenario, "arm": params.arm,
        "rounds": int(params.rounds), "decisions": decisions,
        "initial_model_sha256": initial_hash,
        "final_model_sha256": _tensor_hash(global_vector),
        "selection_partition_sha256": selection_hash.hexdigest(),
        "audit_partition_sha256": audit_hash.hexdigest(),
        "response_overlap": overlap,
        "total_local_steps": total_local_steps,
        "total_local_examples": total_local_examples,
        "total_candidate_models": total_candidate_models,
        "total_selection_examples": total_selection_examples,
        "total_audit_examples": total_audit_examples,
        "total_response_upload_bits": total_response_upload_bits,
        "nonnatural_commits": nonnatural_commits,
        "exclusions": exclusions, "downweights": downweights,
        "mean_audit_correctness_gain": (
            cumulative_audit_correctness_gain / max(1, decisions)
        ),
        "mean_audit_loss_gain": cumulative_audit_loss_gain / max(1, decisions),
        "positive_audit_actions": audit_positive_actions,
        "final_validation_loss": float(final_validation_loss),
        "final_validation_accuracy": float(final_validation_accuracy),
        "validation_loss_auc": float(np.trapezoid(losses, rounds_eval) / span),
        "validation_accuracy_auc": float(np.trapezoid(accuracies, rounds_eval) / span),
        "final_test_loss": float(final_test_loss),
        "final_test_accuracy": float(final_test_accuracy),
        "test_outcomes_recorded": int(endpoint_outcomes_recorded(config)),
        "max_step_replay_error": max_step_replay_error,
    }
    return summary, trace
