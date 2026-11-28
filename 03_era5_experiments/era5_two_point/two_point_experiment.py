"""
ERA5 two-point (common-mode fiber) construction.

Replicates the S23 CIFAR paired construction in the ERA5 GRU federation, to
test whether the central centered-observer ambiguity is domain general:

  At prespecified event rounds of an otherwise-unmodified FedAvg observer run,
  the completed client messages x_i are copied into two NON-PROPAGATING
  branches x_i + c and x_i - c, where c follows the descent direction
  estimated from the CONTROL probe only (the audit probe is unavailable to
  the construction). Adding the same c to every message leaves every
  weighted-centered statistic unchanged (identical centered geometry), while
  the applied mean shifts by +/- c. If the ambiguity is domain general, the
  audit response must separate: L(+) < L(0) < L(-).

Frozen code under era5_frozen_mechanism_validation/ is imported READ-ONLY;
all new logic lives in this module. The training trajectory is bit-identical
to the plain observer run because branches never propagate.

Deterministic integrity checks per event (mirroring S23):
  centered_pair_error   max |centered(+) - centered(-)|      (algebraically 0)
  mean_separation_error || (mean(+) - mean(-)) - 2c ||
  norm_imbalance        | ||c(+)|| - ||c(-)|| |              (identical c)
"""
from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch

FROZEN_ROOT = Path(__file__).resolve().parents[1] / "era5_frozen_mechanism_validation"
if str(FROZEN_ROOT) not in sys.path:
    sys.path.insert(0, str(FROZEN_ROOT))

from era5e7.data import Era5Data, load_era5_data  # noqa: E402
from era5e7.metrics import cosine, weighted_mean  # noqa: E402
from era5e7.model import (  # noqa: E402
    configure_determinism,
    flatten_parameters,
    make_model,
    normalized_mse,
    probe_loss_and_gradient,
    seed_everything,
    train_local,
)


@dataclass(frozen=True)
class TwoPointSpec:
    seed: int
    scenario: str
    client_fraction: float
    max_delay: int
    rounds: int
    event_rounds: tuple[int, ...]
    relative_dose: float
    direction_mode: str = "pre_step"  # "pre_step" | "post_step"


def _learning_rate(round_index: int, rounds: int, config: dict[str, Any]) -> float:
    base = float(config["learning_rate"])
    schedule = str(config.get("lr_schedule", "constant"))
    if schedule == "cosine":
        floor = base * float(config.get("lr_min_factor", 0.1))
        progress = round_index / max(1, rounds - 1)
        return floor + 0.5 * (base - floor) * (1.0 + np.cos(np.pi * progress))
    return base


def run_two_point_experiment(
    *,
    data: Era5Data,
    spec: TwoPointSpec,
    config: dict[str, Any],
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    training = config["training"]
    observer = config["observer"]
    device = torch.device(str(training["device"]))
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(f"CUDA requested but unavailable: {device}")
    configure_determinism(bool(training.get("deterministic", True)))
    seed_everything(spec.seed)

    template = make_model(
        input_dim=data.input_dim,
        output_dim=data.output_dim,
        config=training,
        seed=spec.seed,
        device=device,
    )
    global_vector = flatten_parameters(template)
    history = [global_vector.clone()]
    rng = np.random.default_rng(spec.seed + 900_001)
    client_count = len(data.clients)
    selected_count = max(1, int(round(spec.client_fraction * client_count)))
    eps = float(observer.get("epsilon", 1.0e-12))

    control_sets = [client.control for client in data.clients]
    audit_sets = [client.audit for client in data.clients]
    probe_common = {
        "batch_size": int(observer["probe_batch_size"]),
        "max_batches_per_client": int(observer["probe_batches_per_client"]),
        "device": device,
    }

    events: list[dict[str, Any]] = []
    event_set = set(int(r) for r in spec.event_rounds)

    for round_index in range(spec.rounds):
        selected = rng.choice(client_count, size=selected_count, replace=False)
        delays = (
            np.zeros(selected_count, dtype=np.int64)
            if spec.max_delay <= 0
            else rng.integers(0, spec.max_delay + 1, size=selected_count)
        )
        round_lr = _learning_rate(round_index, spec.rounds, training)
        received_updates: list[torch.Tensor] = []
        sizes: list[float] = []
        last_history_index = len(history) - 1
        for position, client_index in enumerate(selected):
            delay = int(delays[position])
            start_vector = history[max(0, last_history_index - delay)]
            local_seed = (
                spec.seed * 10_000_019 + round_index * 1009 + int(client_index) * 37
            )
            trained, _, _ = train_local(
                template,
                start_vector,
                data.clients[int(client_index)].train,
                epochs=int(training["local_epochs"]),
                learning_rate=round_lr,
                batch_size=int(training["batch_size"]),
                max_batches_per_epoch=int(training["max_batches_per_client"]),
                momentum=float(training.get("momentum", 0.9)),
                weight_decay=float(training.get("weight_decay", 1.0e-4)),
                device=device,
                seed=local_seed,
            )
            received_updates.append(trained - global_vector)
            sizes.append(float(len(data.clients[int(client_index)].train)))

        weights_np = np.asarray(sizes, dtype=float)
        weights_np /= weights_np.sum()
        received_stack = torch.stack(received_updates)
        weights = torch.tensor(
            weights_np, dtype=received_stack.dtype, device=received_stack.device
        )
        raw_step = weighted_mean(received_stack, weights)
        raw_step_norm = float(torch.linalg.norm(raw_step).item())

        if round_index in event_set:
            # Direction from the CONTROL probe only. "pre_step" estimates the
            # descent direction at the pre-state w (the S23 convention);
            # "post_step" estimates it at w + raw_step, the point where the
            # branches are actually evaluated -- the paired difference
            # L(+) - L(-) is 2<g(w+r), c> to second order (the quadratic term
            # cancels in the pair), so gradient rotation across the step can
            # flip the pre_step sign but not the post_step one.
            control_mse, control_gradient = probe_loss_and_gradient(
                template, global_vector, control_sets, **probe_common
            )
            if spec.direction_mode == "post_step":
                _, direction_gradient = probe_loss_and_gradient(
                    template, global_vector + raw_step, control_sets, **probe_common
                )
            else:
                direction_gradient = control_gradient
            grad_norm = float(torch.linalg.norm(direction_gradient).item())
            unit = -direction_gradient / (grad_norm + eps)
            c = float(spec.relative_dose) * raw_step_norm * unit

            plus_stack = received_stack + c.unsqueeze(0)
            minus_stack = received_stack - c.unsqueeze(0)
            mean_plus = weighted_mean(plus_stack, weights)
            mean_minus = weighted_mean(minus_stack, weights)
            centered_plus = plus_stack - mean_plus.unsqueeze(0)
            centered_minus = minus_stack - mean_minus.unsqueeze(0)
            centered_pair_error = float(
                (centered_plus - centered_minus).abs().max().item()
            )
            mean_separation_error = float(
                torch.linalg.norm((mean_plus - mean_minus) - 2.0 * c).item()
            )
            norm_imbalance = abs(
                float(torch.linalg.norm(plus_stack - received_stack).item())
                - float(torch.linalg.norm(minus_stack - received_stack).item())
            )

            v_zero = global_vector + raw_step
            v_plus = global_vector + mean_plus
            v_minus = global_vector + mean_minus
            control_zero = normalized_mse(template, v_zero, control_sets, **probe_common)
            control_p = normalized_mse(template, v_plus, control_sets, **probe_common)
            control_m = normalized_mse(template, v_minus, control_sets, **probe_common)
            audit_zero = normalized_mse(template, v_zero, audit_sets, **probe_common)
            audit_p = normalized_mse(template, v_plus, audit_sets, **probe_common)
            audit_m = normalized_mse(template, v_minus, audit_sets, **probe_common)

            events.append(
                {
                    "seed": spec.seed,
                    "scenario": spec.scenario,
                    "round": round_index,
                    "relative_dose": spec.relative_dose,
                    "raw_step_norm": raw_step_norm,
                    "perturbation_norm": float(torch.linalg.norm(c).item()),
                    "control_gradient_norm": grad_norm,
                    "direction_task_alignment": cosine(raw_step, unit, eps),
                    "centered_pair_error": centered_pair_error,
                    "mean_separation_error": mean_separation_error,
                    "norm_imbalance": norm_imbalance,
                    "control_mse_pre": control_mse,
                    "control_zero": control_zero,
                    "control_plus": control_p,
                    "control_minus": control_m,
                    "audit_zero": audit_zero,
                    "audit_plus": audit_p,
                    "audit_minus": audit_m,
                    "control_plus_minus": control_p - control_m,
                    "audit_plus_minus": audit_p - audit_m,
                    "control_ordered": int(control_p < control_zero < control_m),
                    "audit_ordered": int(audit_p < audit_zero < audit_m),
                }
            )

        # Non-propagating: training continues from the UNPERTURBED step.
        global_vector = (global_vector + raw_step).detach().cpu().clone()
        history.append(global_vector.clone())

    summary = {
        "seed": spec.seed,
        "scenario": spec.scenario,
        "rounds": spec.rounds,
        "events": len(events),
        "relative_dose": spec.relative_dose,
        "max_centered_pair_error": max(
            (e["centered_pair_error"] for e in events), default=float("nan")
        ),
        "max_mean_separation_error": max(
            (e["mean_separation_error"] for e in events), default=float("nan")
        ),
        "max_norm_imbalance": max(
            (e["norm_imbalance"] for e in events), default=float("nan")
        ),
        "audit_ordered_events": int(sum(e["audit_ordered"] for e in events)),
        "control_ordered_events": int(sum(e["control_ordered"] for e in events)),
        "mean_audit_plus_minus": float(
            np.mean([e["audit_plus_minus"] for e in events])
        ) if events else float("nan"),
    }
    return summary, events


def load_frozen_observer_config(path: str | Path) -> dict[str, Any]:
    import yaml

    with Path(path).open("r", encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def load_data_from_config(config: dict[str, Any]) -> Era5Data:
    # dataset.root is repo-root relative (data/ lives at the repo root)
    return load_era5_data(config, FROZEN_ROOT.parent)
