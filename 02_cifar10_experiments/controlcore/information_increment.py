from __future__ import annotations

from dataclasses import asdict
from pathlib import Path
import time
from typing import Any

import numpy as np
import torch

from .accuracy_aligned_aggregation import _make_model
from .decentralized_task_bit import split_client_validation_partitions
from .experiment import configure_determinism, dirichlet_partition, evaluate, flatten_parameters, load_cifar, seed_everything
from .horizon_branches import HorizonBranchParams, _apply_stack, _local_messages
from .information_io import object_hash, save_checkpoint, write_csv, write_json
from .information_selectors import select_with_bundle
from .natural_information import (
    FEATURE_VERSION, INFORMATION_SETS, InformationObservation, assert_disjoint_partitions,
    decoder_measurement, history_context, instantaneous_regret, isolated_rng, mean_features,
    response_summary, restore_rng, rng_state, weighted_geometry, weighted_norm,
)
from .phase_performance import _tensor_hash
from .response_state_aggregation import _client_candidate_losses, rotating_response_indices
from .staleness_weight_headroom import staleness_adjusted_weights


ALL_ARMS = {"natural", "static", "random", *INFORMATION_SETS}
FORMAL_ARMS = {"natural", "static", *INFORMATION_SETS}


def validate_config(config: dict[str, Any]) -> None:
    stage = config["protocol"]["stage"]
    if stage not in {"smoke", "development", "formal_holdout"}:
        raise ValueError("Unknown experiment stage")
    if config["dataset"]["name"] != "cifar10" or config["training"]["model"] != "tinyvgg_bn":
        raise ValueError("This protocol currently supports CIFAR-10 / stateless TinyVGG-BN")
    cfg = config["information_increment"]
    if cfg["response_examples"] != 4 or cfg["response_pool_size"] < 4:
        raise ValueError("Four response examples and a pool of at least four are required")
    if cfg["history_window"] < 1 or config["experiment"]["rounds"] < 1:
        raise ValueError("History and training budget must be positive")
    if cfg["checkpoint_interval"] < 1 or config["evaluation"]["interval"] < 1:
        raise ValueError("Checkpoint and evaluation intervals must be positive")
    if any(p["delay"] < 0 for p in config["experiment"]["profiles"]):
        raise ValueError("Message delays cannot be negative")
    if config["partition"]["min_examples_per_client"] <= cfg["response_pool_size"]:
        raise ValueError("Minimum client population must exceed the response reserve")
    if not config["training"].get("deterministic", True):
        raise ValueError("This paired protocol requires deterministic training")
    if not set(config["experiment"]["operators"]) <= {"fedavg", "fedadam"}:
        raise ValueError("Only FedAvg and FedAdam are supported")
    if cfg.get("measurement_mode", "attribution") not in {"attribution", "deployment_timing"}:
        raise ValueError("Unknown measurement mode")
    if stage == "formal_holdout":
        if not cfg["audit_enabled"] or not cfg["diagnostics"] or cfg.get("measurement_mode", "attribution") != "attribution":
            raise ValueError("Formal inference requires the attribution measurements")
        if config["evaluation"].get("max_test_batches") is not None:
            raise ValueError("Formal endpoint must evaluate the full official test set")
        if any(set(profile["arms"]) != FORMAL_ARMS or profile["delay"] != 2 for profile in config["experiment"]["profiles"]):
            raise ValueError("Formal profiles require all five arms at the registered delay")
    if len(set(config["experiment"]["seeds"])) != len(config["experiment"]["seeds"]):
        raise ValueError("Duplicate seeds")


def build_jobs(config: dict[str, Any]) -> list[dict[str, Any]]:
    validate_config(config)
    exp = config["experiment"]
    jobs = []
    for seed in exp["seeds"]:
        for operator in exp["operators"]:
            for profile in exp["profiles"]:
                for arm in profile["arms"]:
                    if arm not in ALL_ARMS:
                        raise ValueError(f"Unknown policy: {arm}")
                    params = HorizonBranchParams(
                        scenario=profile["name"], seed=int(seed), operator=operator,
                        dirichlet_alpha=float(exp["dirichlet_alpha"]), learning_rate=float(exp["learning_rate"]),
                        local_epochs=int(exp["local_epochs"]), client_fraction=float(exp["client_fraction"]),
                        delay=int(profile["delay"]), rounds=int(exp["rounds"]),
                    )
                    jobs.append({**asdict(params), "arm": arm})
    names = [job_name(j) for j in jobs]
    if len(set(names)) != len(names):
        raise ValueError("Duplicate job identity")
    if len(jobs) != config["protocol"]["expected_jobs"]:
        raise ValueError("Expected job count does not match the configured design")
    return jobs


def job_name(job: dict[str, Any]) -> str:
    for value in (job["operator"], job["scenario"], job["arm"]):
        if not str(value).replace("_", "").isalnum():
            raise ValueError("Unsafe job identity")
    return f"{job['operator']}_{job['scenario']}_seed{job['seed']}_{job['arm']}"


def _sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def run_job(
    config: dict[str, Any], job: dict[str, Any], directory: Path, signature: str,
    bundle: dict[str, Any] | None = None, *, resume: bool = False,
    stop_after_round: int | None = None, data_override: Any = None,
) -> dict[str, Any]:
    validate_config(config)
    directory.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(int(config["training"].get("threads", 1)))
    configure_determinism(True)
    seed_everything(int(job["seed"]))
    cfg, stage = config["information_increment"], config["protocol"]["stage"]
    device = torch.device(config["training"]["device"])
    params = HorizonBranchParams(**{k: v for k, v in job.items() if k != "arm"})
    arm = job["arm"]
    fitted = None if bundle is None else bundle["operators"][job["operator"]]
    if (arm in INFORMATION_SETS or stage == "formal_holdout") and fitted is None:
        raise ValueError("A frozen selector/decoder bundle is required")
    data = load_cifar(config["dataset"]) if data_override is None else data_override
    full = dirichlet_partition(data.labels, data.train_indices, clients=int(config["partition"]["clients"]), alpha=params.dirichlet_alpha, seed=params.seed, min_examples=int(config["partition"]["min_examples_per_client"]))
    train, response = split_client_validation_partitions(full, validation_examples=int(cfg["response_pool_size"]), seed=int(cfg["response_seed"]) + params.seed * 101)
    assert_disjoint_partitions(data, train, response)
    split_hash = object_hash({"train": [v.tolist() for v in train], "response": [v.tolist() for v in response], "calibration": data.probe_indices.tolist(), "audit": data.audit_indices.tolist(), "validation": data.validation_indices.tolist()})
    template = _make_model(config)
    if any(isinstance(m, torch.nn.modules.batchnorm._BatchNorm) and m.track_running_stats for m in template.modules()):
        raise ValueError("Parameter-vector transport does not support stateful BatchNorm buffers")
    vector = flatten_parameters(template)
    population = np.asarray([len(t) + len(r) for t, r in zip(train, response, strict=True)], dtype=float)
    identity = object_hash({"signature": signature, "job": job, "split": split_hash, "device": str(device)})
    checkpoint = directory / "checkpoint.pt"
    state: dict[str, Any] = {
        "identity": identity, "next_round": 0, "vector": vector, "history": [vector.clone()],
        "server": {}, "previous_step": None, "previous_theta": 0.0,
        "shadow_previous": {name: 0.0 for name in INFORMATION_SETS}, "geometry_history": [],
        "decisions": [], "pairs": [], "metrics": [], "initial_hash": _tensor_hash(vector),
        "totals": {key: 0.0 for key in ("local_examples", "local_steps", "response_examples", "response_upload_bytes", "candidate_downlink_reference_bytes", "candidate_total_downlink_reference_bytes", "candidate_operator_calls", "local_seconds", "geometry_seconds", "policy_seconds", "candidate_seconds", "response_seconds", "diagnostic_seconds", "audit_seconds", "calibration_seconds", "validation_seconds")},
    }
    if checkpoint.exists():
        if not resume:
            raise ValueError("Existing checkpoint requires --resume")
        # Only load checkpoints produced in this trusted local result directory.
        state = torch.load(checkpoint, map_location="cpu", weights_only=False)
        if state["identity"] != identity:
            raise ValueError("Checkpoint config, code, data split, model, or runtime changed")
        template.load_state_dict(state["template"])
        restore_rng(state["rng"])
    elif resume and (directory / "summary.json").exists():
        raise ValueError("Summary exists without its resumable checkpoint")
    stage_development = stage != "formal_holdout"
    deployment = cfg.get("measurement_mode", "attribution") == "deployment_timing"
    collect_calibration = stage_development and not deployment
    audit_enabled = bool(cfg["audit_enabled"]) and not deployment
    diagnostic = arm == "natural" and bool(cfg["diagnostics"]) and not deployment
    response_enabled = not deployment or arm == "gmr"
    eval_cfg = config["evaluation"]
    eps = float(config.get("eps", 1e-12))
    atol = float(config["protocol"].get("integrity_atol", 2e-6))
    parameter_count = vector.numel()

    def losses(vectors: list[torch.Tensor], dataset: Any) -> list[float]:
        with isolated_rng():
            return [evaluate(template, v, dataset, batch_size=int(eval_cfg["batch_size"]), max_batches=None, device=device)[0] for v in vectors]

    def persist() -> None:
        state["rng"] = rng_state()
        state["template"] = template.state_dict()
        save_checkpoint(checkpoint, state)
        write_csv(directory / "candidate_decisions.csv", state["decisions"])
        write_csv(directory / "natural_pairs.csv", state["pairs"])
        write_csv(directory / "training_metrics.csv", state["metrics"])

    last_round = params.rounds if stop_after_round is None else min(params.rounds, stop_after_round)
    for t in range(state["next_round"], last_round):
        vector = state["vector"]
        _sync(device)
        start = time.perf_counter()
        messages = _local_messages(template=template, data=data, partitions=train, global_vector=vector, history=state["history"], params=params, config=config, round_index=t, proximal_mu=0.0, device=device)
        _sync(device)
        state["totals"]["local_seconds"] += time.perf_counter() - start
        state["totals"]["local_examples"] += messages["local_examples"]
        state["totals"]["local_steps"] += messages["local_steps"]
        a, received = messages["weights"], messages["received_stack"]
        start = time.perf_counter()
        geom, mean = weighted_geometry(received, a)
        context = history_context(state["geometry_history"], geom, a, messages["delays"], window=int(cfg["history_window"]), round_index=t, rounds=params.rounds)
        state["totals"]["geometry_seconds"] += time.perf_counter() - start
        same_delay = len(set(messages["delays"])) == 1
        static_weights = a.clone() if same_delay else staleness_adjusted_weights(a, messages["delays"], 0.5, eps=eps)
        start = time.perf_counter()
        candidates = [_apply_stack(global_vector=vector, stack=received, weights=weight, operator=params.operator, pre_state=state["server"], server_cfg=config.get("server_optimizer", {}), eps=eps) for weight in (a, static_weights)]
        _sync(device)
        state["totals"]["candidate_seconds"] += time.perf_counter() - start
        state["totals"]["candidate_operator_calls"] += 2
        q0, q1 = candidates[0][2], candidates[1][2]
        if same_delay and not torch.equal(q0, q1):
            raise ValueError("Equal delays must produce identical candidates")
        extra = mean_features(mean, [q0, q1], state["previous_step"])
        response_values = np.zeros(2)
        if response_enabled:
            indices = [rotating_response_indices(values, samples=4, round_index=t, seed=int(cfg["response_seed"]) + params.seed * 101 + i * 10007) for i, values in enumerate(response)]
            start = time.perf_counter()
            with isolated_rng():
                local_losses = [_client_candidate_losses(template=template, vector=c[0], data=data, client_indices=indices, device=device) for c in candidates]
            _sync(device)
            state["totals"]["response_seconds"] += time.perf_counter() - start
            response_values = response_summary(*local_losses, population)
            state["totals"]["response_examples"] += len(train) * 4 * 2
            state["totals"]["response_upload_bytes"] += len(train) * 2 * int(cfg.get("scalar_bits", 32)) // 8
            state["totals"]["candidate_downlink_reference_bytes"] += len(train) * parameter_count * 4
            state["totals"]["candidate_total_downlink_reference_bytes"] += len(train) * parameter_count * 4 * 2
        observation = InformationObservation(geom, context, extra, response_values)
        start = time.perf_counter()
        predictions, suggestions = {}, {}
        if fitted is not None:
            for name in INFORMATION_SETS:
                theta, gain = select_with_bundle(fitted["selectors"], name, observation, state["shadow_previous"][name])
                suggestions[name], predictions[name] = theta, gain
                state["shadow_previous"][name] = theta
        if arm == "natural":
            theta = 0.0
        elif arm == "static":
            theta = 0.5
        elif arm == "random":
            theta = 0.5 if np.random.default_rng(params.seed * 1000003 + t * 9176 + 20260912).random() < 0.5 else 0.0
        else:
            theta = suggestions[arm]
        selected = candidates[int(theta > 0)]
        state["totals"]["policy_seconds"] += time.perf_counter() - start
        row: dict[str, Any] = {
            "seed": params.seed, "operator": params.operator, "scenario": params.scenario, "arm": arm,
            "round": t + 1, "theta": theta, "previous_theta": state["previous_theta"],
            "switched": int(theta != state["previous_theta"]), "schedule_hash": messages["schedule_hash"],
            "same_delay": int(same_delay), "delay_class": "zero" if max(messages["delays"]) == 0 else ("equal_positive" if same_delay else "heterogeneous"),
            "candidate_step_distance": float(torch.linalg.vector_norm(q1 - q0)),
            "calibration_gain": None, "audit_loss_zero": None, "audit_loss_static": None,
            "audit_regret": None, "audit_headroom": None, **observation.record(),
            "response_observed": int(response_enabled), "committed_model_hash": _tensor_hash(selected[0]),
        }
        for name in suggestions:
            row[f"shadow_theta_{name}"] = suggestions[name]
            row[f"prediction_{name}"] = predictions[name]
        start = time.perf_counter()
        cal_losses = losses([c[0] for c in candidates], data.control_probe) if collect_calibration else None
        state["totals"]["calibration_seconds"] += time.perf_counter() - start
        if cal_losses is not None:
            row["calibration_gain"] = cal_losses[0] - cal_losses[1]
        audit_losses = None
        if audit_enabled:
            start = time.perf_counter()
            audit_losses = losses([c[0] for c in candidates], data.audit_probe)
            state["totals"]["audit_seconds"] += time.perf_counter() - start
            row.update(audit_loss_zero=audit_losses[0], audit_loss_static=audit_losses[1], audit_regret=instantaneous_regret(*audit_losses, theta), audit_headroom=max(0.0, audit_losses[0] - audit_losses[1]))
            for name in suggestions:
                row[f"shadow_regret_{name}"] = instantaneous_regret(*audit_losses, suggestions[name])
        state["decisions"].append(row)
        if diagnostic:
            start = time.perf_counter()
            u = messages["innovation_stack"]
            geom_u, _ = weighted_geometry(u, a)
            delta = received.double() - u.double()
            aw = a.double() / a.double().sum()
            common = torch.sum(aw * delta, dim=0)
            residual = delta - common
            if weighted_norm(residual - messages["stale_transverse"], a) > atol * (1 + weighted_norm(delta, a)):
                raise ValueError("Natural stale decomposition failed")
            visible = float(np.linalg.norm(geom - geom_u))
            transverse = weighted_norm(residual, a)
            if visible > transverse + atol * (1 + transverse):
                raise ValueError("Analytic geometry Lipschitz bound failed")
            u_candidate = _apply_stack(global_vector=vector, stack=u, weights=a, operator=params.operator, pre_state=state["server"], server_cfg=config.get("server_optimizer", {}), eps=eps)
            pair: dict[str, Any] = {key: row[key] for key in ("seed", "operator", "scenario", "arm", "round", "delay_class")}
            pair.update(geometry_u=geom_u.tolist(), geometry_r=geom.tolist(), context=context.tolist(), transverse_norm=transverse, common_norm=float(torch.linalg.vector_norm(common)), has_actual_stale_offset=int(weighted_norm(delta, a) > eps), visible_distance=visible, calibration_m_u=None, calibration_m_r=None, audit_m_u=None, audit_m_r=None)
            if collect_calibration:
                cal_base, cal_u = losses([vector, u_candidate[0]], data.control_probe)
                pair.update(calibration_m_u=cal_base - cal_u, calibration_m_r=cal_base - cal_losses[0])
            if audit_enabled:
                base, audit_u = losses([vector, u_candidate[0]], data.audit_probe)
                pair.update(audit_m_u=base - audit_u, audit_m_r=base - audit_losses[0])
                if fitted is not None:
                    model = fitted["decoders"]["models"][fitted["decoders"]["selected"]]
                    measured = decoder_measurement(model, pair)
                    if measured["error"] + atol * (1 + abs(base)) < measured["bound"]:
                        raise ValueError("Numerical decoder error fell below its analytic bound")
                    pair.update(measured)
            state["pairs"].append(pair)
            state["totals"]["diagnostic_seconds"] += time.perf_counter() - start
        state["vector"], state["server"] = selected[0], selected[1]
        state["previous_step"], state["previous_theta"] = selected[2], theta
        state["history"].append(selected[0].clone())
        state["history"] = state["history"][-(params.delay + 1):]
        state["geometry_history"].append(geom.tolist())
        state["geometry_history"] = state["geometry_history"][-int(cfg["history_window"]):]
        state["next_round"] = t + 1
        if (t + 1) % int(eval_cfg["interval"]) == 0 or t + 1 == params.rounds:
            start = time.perf_counter()
            with isolated_rng():
                loss, accuracy = evaluate(template, selected[0], data.validation, batch_size=int(eval_cfg["batch_size"]), max_batches=None, device=device)
            state["totals"]["validation_seconds"] += time.perf_counter() - start
            state["metrics"].append({"round": t + 1, "validation_loss": loss, "validation_accuracy": accuracy})
        if (t + 1) % int(cfg["checkpoint_interval"]) == 0:
            persist()
            print(f"[{job_name(job)}] {t + 1}/{params.rounds} rounds", flush=True)
    persist()
    complete = state["next_round"] == params.rounds
    test_loss = test_accuracy = None
    if complete and stage == "formal_holdout":
        with isolated_rng():
            test_loss, test_accuracy = evaluate(template, state["vector"], data.test, batch_size=int(eval_cfg["batch_size"]), max_batches=None, device=device)
    summary = {
        **job, "status": "complete" if complete else "partial", "completed_rounds": state["next_round"],
        "signature": signature, "identity": identity, "partition_hash": split_hash,
        "initial_model_hash": state["initial_hash"], "final_model_hash": _tensor_hash(state["vector"]),
        "feature_version": FEATURE_VERSION, "test_loss": test_loss, "test_accuracy": test_accuracy,
        "validation_loss": state["metrics"][-1]["validation_loss"] if state["metrics"] else None,
        "validation_accuracy": state["metrics"][-1]["validation_accuracy"] if state["metrics"] else None,
        "mean_theta": float(np.mean([r["theta"] for r in state["decisions"]])) if state["decisions"] else None,
        "switches": sum(r["switched"] for r in state["decisions"]),
        "response_reuse_cycles": state["next_round"] * 4 / int(cfg["response_pool_size"]),
        "measurement_mode": cfg.get("measurement_mode", "attribution"), **state["totals"],
        "downlink_reference_assumption": "total: two dense FP32 candidates per response client; incremental: one extra versus an all-client single-candidate broadcast",
    }
    write_json(directory / "summary.json", summary)
    return summary
