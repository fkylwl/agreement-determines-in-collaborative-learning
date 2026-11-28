from __future__ import annotations

import copy
import hashlib
import math
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch

from .experiment import (
    CifarData,
    apply_server_operator,
    configure_determinism,
    flatten_parameters,
    seed_everything,
    train_local,
)
from .model import CifarResNet20GN


@dataclass(frozen=True)
class RandomizedMaskingParams:
    scenario: str
    seed: int
    dirichlet_alpha: float
    learning_rate: float
    local_epochs: int
    client_fraction: float
    delay: int
    rounds: int
    operator: str


INTEGRITY_COLUMNS = (
    "dataset",
    "operator",
    "scenario",
    "seed",
    "round",
    "dose",
    "clients",
    "history_lag",
    "history_direction_sign",
    "history_direction_norm",
    "checkpoint_sha256",
    "local_updates_sha256",
    "received_updates_sha256",
    "client_schedule_sha256",
    "local_randomness_sha256",
    "server_pre_state_sha256",
    "projection_sha256",
    "balanced_coefficient_seed",
    "balanced_coefficient_attempts",
    "balanced_weighted_mean_error",
    "balanced_weighted_second_moment_error",
    "local_energy_branch_max_abs_error",
    "injected_energy_relative_error",
    "common_mean_shift_relative_error",
    "balanced_weighted_mean_relative_norm",
    "dose_zero_sketch_max_abs_error",
    "dose_zero_sketch_exact",
    "all_finite",
)


def stable_seed(base: int, *parts: object) -> int:
    digest = hashlib.sha256(str(int(base)).encode("ascii"))
    for part in parts:
        digest.update(b"\0")
        digest.update(str(part).encode("utf-8"))
    return int.from_bytes(digest.digest()[:8], "little") % (2**63 - 1)


def tensor_hash(*tensors: torch.Tensor) -> str:
    digest = hashlib.sha256()
    for tensor in tensors:
        array = tensor.detach().cpu().contiguous().numpy()
        digest.update(str(array.dtype).encode("ascii"))
        digest.update(str(array.shape).encode("ascii"))
        digest.update(array.tobytes())
    return digest.hexdigest()


def state_hash(state: dict[str, Any]) -> str:
    digest = hashlib.sha256()
    for key in sorted(state):
        value = state[key]
        digest.update(str(key).encode("utf-8"))
        if isinstance(value, torch.Tensor):
            digest.update(tensor_hash(value).encode("ascii"))
        elif value is None:
            digest.update(b"none")
        elif isinstance(value, (int, float, str, bool)):
            digest.update(repr(value).encode("utf-8"))
        else:
            digest.update(repr(type(value)).encode("utf-8"))
    return digest.hexdigest()


def weighted_mean(stack: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
    return torch.sum(weights.view(-1, 1) * stack, dim=0)


def weighted_energy(stack: torch.Tensor, weights: torch.Tensor) -> float:
    return float(torch.sum(weights.view(-1, 1) * stack.square()).item())


def mean_pairwise_cosine(stack: torch.Tensor, eps: float) -> float:
    clients = int(stack.shape[0])
    if clients < 2:
        return 1.0
    norms = torch.linalg.norm(stack, dim=1, keepdim=True)
    normalized = stack / torch.clamp(norms, min=eps)
    gram = normalized @ normalized.T
    indices = torch.triu_indices(clients, clients, offset=1)
    return float(gram[indices[0], indices[1]].mean().item())


def balanced_coefficients(
    weights: torch.Tensor,
    *,
    seed: int,
    eps: float,
    max_attempts: int = 1024,
) -> tuple[torch.Tensor, int]:
    """Generate frozen weighted-mean-zero, unit-second-moment coefficients."""
    weights64 = weights.detach().cpu().to(torch.float64).view(-1)
    weights64 = weights64 / torch.sum(weights64)
    rng = np.random.default_rng(int(seed) % (2**63 - 1))
    for attempt in range(1, max_attempts + 1):
        eta = torch.as_tensor(
            rng.choice([-1.0, 1.0], size=len(weights64)), dtype=torch.float64
        )
        centered = eta - torch.dot(weights64, eta)
        variance = torch.dot(weights64, centered.square())
        if float(variance.item()) > eps:
            coefficients = centered / torch.sqrt(variance)
            return coefficients, attempt
    raise RuntimeError("Could not generate nondegenerate balanced coefficients")


class CountSketchSignProjector:
    def __init__(
        self,
        dimension: int,
        *,
        panels: int,
        buckets: int,
        hash_seed: int,
        sign_seed: int,
        zero_sign: int,
    ) -> None:
        if dimension <= 0 or panels <= 0 or buckets <= 0:
            raise ValueError("CountSketch dimensions must be positive")
        if zero_sign not in {-1, 1}:
            raise ValueError("zero_sign must be -1 or +1")
        self.dimension = int(dimension)
        self.panels = int(panels)
        self.buckets = int(buckets)
        self.zero_sign = int(zero_sign)
        bucket_rows = []
        sign_rows = []
        for panel in range(self.panels):
            bucket_rng = np.random.default_rng(
                stable_seed(hash_seed, "countsketch-buckets", panel)
            )
            sign_rng = np.random.default_rng(
                stable_seed(sign_seed, "countsketch-signs", panel)
            )
            bucket_rows.append(
                torch.as_tensor(
                    bucket_rng.integers(0, self.buckets, size=self.dimension),
                    dtype=torch.int64,
                )
            )
            sign_rows.append(
                torch.as_tensor(
                    sign_rng.choice([-1.0, 1.0], size=self.dimension),
                    dtype=torch.float32,
                )
            )
        self.bucket_index = torch.stack(bucket_rows)
        self.coordinate_sign = torch.stack(sign_rows)
        self.sha256 = tensor_hash(self.bucket_index, self.coordinate_sign)

    def project_stack(self, stack: torch.Tensor) -> torch.Tensor:
        stack_cpu = stack.detach().cpu().to(torch.float32)
        if stack_cpu.ndim != 2 or int(stack_cpu.shape[1]) != self.dimension:
            raise ValueError("CountSketch stack has the wrong shape")
        clients = int(stack_cpu.shape[0])
        output = torch.zeros(
            (self.panels, clients, self.buckets), dtype=torch.float32
        )
        for panel in range(self.panels):
            indices = self.bucket_index[panel].view(1, -1).expand(clients, -1)
            signed = stack_cpu * self.coordinate_sign[panel].view(1, -1)
            output[panel].scatter_add_(1, indices, signed)
        return output

    def project_vector(self, vector: torch.Tensor) -> torch.Tensor:
        return self.project_stack(vector.view(1, -1))[:, 0, :]

    def dispersion(self, sketches: torch.Tensor) -> tuple[float, np.ndarray]:
        if sketches.ndim != 3 or int(sketches.shape[0]) != self.panels:
            raise ValueError("CountSketch panel tensor has the wrong shape")
        clients = int(sketches.shape[1])
        if clients < 2:
            panels = np.zeros(self.panels, dtype=float)
            return 0.0, panels
        if self.zero_sign > 0:
            binary = sketches >= 0.0
        else:
            binary = sketches > 0.0
        positive = binary.sum(dim=1).to(torch.float64)
        disagreements = positive * (clients - positive)
        denominator = (clients * (clients - 1) / 2.0) * self.buckets
        panel_values = (
            disagreements.sum(dim=1) / max(1.0, float(denominator))
        ).cpu().numpy()
        return float(np.mean(panel_values)), panel_values.astype(float)


def _measurement_round(round_index: int, config: dict[str, Any]) -> bool:
    measurement = config["measurement"]
    first = int(measurement["first_round"])
    last = int(measurement["last_round"])
    interval = max(1, int(measurement["interval"]))
    return first <= round_index <= last and (round_index - first) % interval == 0


def _mapped_stack(
    stack: torch.Tensor,
    weights: torch.Tensor,
    *,
    operator: str,
    pre_state: dict[str, Any],
    server_config: dict[str, Any],
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    branch_state = copy.deepcopy(pre_state)
    mean = weighted_mean(stack, weights)
    step = apply_server_operator(
        mean,
        received_stack=stack,
        operator=operator,
        state=branch_state,
        config=server_config,
        eps=eps,
    )
    mapped = branch_state.get("last_client_steps")
    if mapped is None:
        raise RuntimeError("Server operator did not expose client-wise mapped steps")
    return step, mapped.detach().cpu()


def _panel_columns(prefix: str, values: np.ndarray) -> dict[str, float]:
    return {
        f"{prefix}_panel_{index}": float(value)
        for index, value in enumerate(values)
    }


def run_randomized_masking_cifar(
    *,
    data: CifarData,
    partitions: list[np.ndarray],
    params: RandomizedMaskingParams,
    config: dict[str, Any],
) -> tuple[dict[str, Any], list[dict[str, Any]], list[dict[str, Any]]]:
    """Run one FL trajectory with nonpropagating equal-energy masking branches."""
    seed_everything(params.seed)
    train_cfg = config["training"]
    measurement_cfg = config["measurement"]
    projection_cfg = config["projection"]
    server_cfg = config.get("server_optimizer", {})
    federated_cfg = config.get("federated", {})
    eps = float(config.get("eps", 1e-12))
    device = torch.device(str(train_cfg["device"]))
    configure_determinism(bool(train_cfg.get("deterministic", True)))
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(f"CUDA requested but unavailable: {device}")

    operator = params.operator.lower()
    if operator not in {"fedavg", "fedprox", "fedadam"}:
        raise ValueError(f"Unsupported operator: {operator}")
    proximal_mu = (
        float(federated_cfg.get("fedprox_mu", 0.01))
        if operator == "fedprox"
        else 0.0
    )
    dataset_name = str(config["dataset"].get("name", "cifar10")).lower()
    num_classes = 10 if dataset_name == "cifar10" else 100
    template = CifarResNet20GN(
        num_classes=num_classes,
        width=int(train_cfg.get("width", 16)),
        norm_groups=int(train_cfg.get("norm_groups", 8)),
    )
    global_vector = flatten_parameters(template)
    projector = CountSketchSignProjector(
        int(global_vector.numel()),
        panels=int(projection_cfg["panels"]),
        buckets=int(projection_cfg["buckets"]),
        hash_seed=int(projection_cfg["hash_seed"]),
        sign_seed=int(projection_cfg["sign_seed"]),
        zero_sign=int(projection_cfg.get("zero_sign", 1)),
    )
    history = [global_vector.clone()]
    server_state: dict[str, Any] = {}
    measurement_rows: list[dict[str, Any]] = []
    trace_rows: list[dict[str, Any]] = []
    total_steps = 0
    doses = [float(value) for value in measurement_cfg["doses"]]
    history_lags = [int(value) for value in measurement_cfg["history_lags"]]

    for round_index in range(params.rounds):
        round_lr = params.learning_rate
        if str(train_cfg.get("lr_schedule", "constant")) == "cosine":
            minimum = float(train_cfg.get("lr_min_factor", 0.05))
            phase = round_index / max(1, params.rounds - 1)
            round_lr *= minimum + (1.0 - minimum) * 0.5 * (
                1.0 + math.cos(math.pi * phase)
            )

        clients_per_round = max(
            1, int(math.ceil(len(partitions) * params.client_fraction))
        )
        selection_rng = np.random.default_rng(
            stable_seed(params.seed, params.scenario, round_index, "clients")
        )
        selected = np.sort(
            selection_rng.choice(
                len(partitions), size=clients_per_round, replace=False
            )
        )
        local_updates: list[torch.Tensor] = []
        received_updates: list[torch.Tensor] = []
        sizes: list[int] = []
        delays: list[int] = []
        local_seeds: list[int] = []
        round_steps = 0
        for client_id in selected:
            delay_rng = np.random.default_rng(
                stable_seed(
                    params.seed,
                    params.scenario,
                    round_index,
                    int(client_id),
                    "delay",
                )
            )
            delay = (
                int(delay_rng.integers(0, params.delay + 1))
                if params.delay > 0
                else 0
            )
            start_index = max(0, len(history) - 1 - delay)
            start_vector = history[start_index]
            local_seed = stable_seed(
                params.seed,
                params.scenario,
                round_index,
                int(client_id),
                "local",
            )
            local_vector, steps = train_local(
                template,
                start_vector,
                data.train,
                partitions[int(client_id)],
                epochs=params.local_epochs,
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
            local_updates.append(local_vector - start_vector)
            received_updates.append(local_vector - global_vector)
            sizes.append(len(partitions[int(client_id)]))
            delays.append(delay)
            local_seeds.append(local_seed)
            round_steps += steps

        weights_np = np.asarray(sizes, dtype=float)
        weights_np /= weights_np.sum()
        weights = torch.as_tensor(weights_np, dtype=torch.float32)
        local_stack = torch.stack(local_updates).to(torch.float32)
        received_stack = torch.stack(received_updates).to(torch.float32)
        pre_operator_state = copy.deepcopy(server_state)
        received_mean = weighted_mean(received_stack, weights)
        base_step = apply_server_operator(
            received_mean,
            received_stack=received_stack,
            operator=operator,
            state=server_state,
            config=server_cfg,
            eps=eps,
        )
        base_candidate = global_vector + base_step

        checkpoint_sha256 = tensor_hash(global_vector)
        local_update_sha256 = tensor_hash(local_stack)
        received_update_sha256 = tensor_hash(received_stack)
        schedule_sha256 = hashlib.sha256(
            np.asarray(selected, dtype=np.int64).tobytes()
            + np.asarray(delays, dtype=np.int64).tobytes()
            + np.asarray(weights_np, dtype=np.float64).tobytes()
        ).hexdigest()
        local_randomness_sha256 = hashlib.sha256(
            np.asarray(local_seeds, dtype=np.int64).tobytes()
        ).hexdigest()
        pre_state_sha256 = state_hash(pre_operator_state)

        if _measurement_round(round_index, config):
            lag_rng = np.random.default_rng(
                stable_seed(
                    int(measurement_cfg["history_lag_seed"]),
                    params.seed,
                    params.scenario,
                    round_index,
                )
            )
            lag = int(history_lags[int(lag_rng.integers(0, len(history_lags)))])
            history_index = max(0, round_index - lag)
            history_displacement = history[history_index] - global_vector
            history_norm = float(torch.linalg.norm(history_displacement).item())
            if history_norm > eps:
                direction = history_displacement / history_norm
            else:
                direction = torch.zeros_like(global_vector)
            sign_rng = np.random.default_rng(
                stable_seed(
                    int(measurement_cfg["direction_sign_seed"]),
                    params.seed,
                    params.scenario,
                    round_index,
                )
            )
            direction_sign = float(sign_rng.choice([-1.0, 1.0]))
            direction = direction_sign * direction
            client_norms = torch.linalg.norm(local_stack, dim=1)
            scale = float(torch.median(client_norms).item())
            coefficient_seed = stable_seed(
                int(measurement_cfg["balanced_coefficient_seed"]),
                params.seed,
                params.scenario,
                round_index,
            )
            coefficients, coefficient_attempts = balanced_coefficients(
                weights, seed=coefficient_seed, eps=eps
            )
            weights64 = weights.to(torch.float64)
            weights64 = weights64 / torch.sum(weights64)
            coefficient_mean = float(torch.dot(weights64, coefficients).item())
            coefficient_second = float(
                torch.dot(weights64, coefficients.square()).item()
            )
            coefficients32 = coefficients.to(local_stack.dtype)

            local_sketch = projector.project_stack(local_stack)
            local_dispersion, local_panels = projector.dispersion(local_sketch)
            local_angular = mean_pairwise_cosine(local_stack, eps)
            _, mapped_local_stack = _mapped_stack(
                local_stack,
                weights,
                operator=operator,
                pre_state=pre_operator_state,
                server_config=server_cfg,
                eps=eps,
            )
            mapped_local_sketch = projector.project_stack(mapped_local_stack)
            mapped_local_dispersion, mapped_local_panels = projector.dispersion(
                mapped_local_sketch
            )

            dose_rng = np.random.default_rng(
                stable_seed(
                    int(measurement_cfg["dose_seed"]),
                    params.seed,
                    params.scenario,
                    round_index,
                )
            )
            dose_order = list(doses)
            dose_rng.shuffle(dose_order)
            local_energy = weighted_energy(local_stack, weights)
            local_mean = weighted_mean(local_stack, weights)

            for dose_position, dose in enumerate(dose_order):
                common_vector = direction * (dose * scale)
                common_stack = local_stack + common_vector.view(1, -1)
                balanced_stack = local_stack + coefficients32.view(-1, 1) * common_vector.view(1, -1)
                common_vector_sketch = projector.project_vector(common_vector)
                common_sketch = local_sketch + common_vector_sketch.view(
                    projector.panels, 1, projector.buckets
                )
                balanced_sketch = local_sketch + coefficients32.view(
                    1, -1, 1
                ) * common_vector_sketch.view(
                    projector.panels, 1, projector.buckets
                )
                common_dispersion, common_panels = projector.dispersion(common_sketch)
                balanced_dispersion, balanced_panels = projector.dispersion(
                    balanced_sketch
                )
                masking_common_panels = local_panels - common_panels
                masking_balanced_panels = local_panels - balanced_panels

                _, mapped_common_stack = _mapped_stack(
                    common_stack,
                    weights,
                    operator=operator,
                    pre_state=pre_operator_state,
                    server_config=server_cfg,
                    eps=eps,
                )
                _, mapped_balanced_stack = _mapped_stack(
                    balanced_stack,
                    weights,
                    operator=operator,
                    pre_state=pre_operator_state,
                    server_config=server_cfg,
                    eps=eps,
                )
                mapped_common_dispersion, mapped_common_panels = projector.dispersion(
                    projector.project_stack(mapped_common_stack)
                )
                mapped_balanced_dispersion, mapped_balanced_panels = projector.dispersion(
                    projector.project_stack(mapped_balanced_stack)
                )
                mapped_masking_common_panels = (
                    mapped_local_panels - mapped_common_panels
                )
                mapped_masking_balanced_panels = (
                    mapped_local_panels - mapped_balanced_panels
                )

                common_injection = common_stack - local_stack
                balanced_injection = balanced_stack - local_stack
                common_injected_energy = weighted_energy(common_injection, weights)
                balanced_injected_energy = weighted_energy(
                    balanced_injection, weights
                )
                injected_denominator = max(
                    common_injected_energy, balanced_injected_energy, eps
                )
                common_mean = weighted_mean(common_stack, weights)
                balanced_mean = weighted_mean(balanced_stack, weights)
                common_norm = float(torch.linalg.norm(common_vector).item())
                common_shift_error = float(
                    torch.linalg.norm((common_mean - local_mean) - common_vector).item()
                )
                balanced_mean_norm = float(
                    torch.linalg.norm(balanced_mean - local_mean).item()
                )
                # Branches reuse the exact same frozen local-update tensor.
                local_energy_error = 0.0
                dose_zero_sketch_error = 0.0
                if dose == 0.0:
                    dose_zero_sketch_error = max(
                        float(torch.max(torch.abs(common_sketch - local_sketch)).item()),
                        float(torch.max(torch.abs(balanced_sketch - local_sketch)).item()),
                    )
                values_for_finite_check = [
                    local_dispersion,
                    common_dispersion,
                    balanced_dispersion,
                    mapped_local_dispersion,
                    mapped_common_dispersion,
                    mapped_balanced_dispersion,
                    local_energy,
                    common_injected_energy,
                    balanced_injected_energy,
                    common_shift_error,
                    balanced_mean_norm,
                ]

                common_angular = mean_pairwise_cosine(common_stack, eps)
                balanced_angular = mean_pairwise_cosine(balanced_stack, eps)
                row = {
                    "dataset": dataset_name,
                    "operator": operator,
                    "scenario": params.scenario,
                    "seed": params.seed,
                    "round": round_index,
                    "dose": float(dose),
                    "dose_evaluation_position": dose_position,
                    "clients": len(selected),
                    "selected_clients": ",".join(str(int(value)) for value in selected),
                    "mean_delay": float(np.mean(delays)),
                    "history_lag": lag,
                    "history_direction_sign": direction_sign,
                    "history_direction_norm": history_norm,
                    "scale_reference": scale,
                    "common_norm": common_norm,
                    "checkpoint_sha256": checkpoint_sha256,
                    "local_updates_sha256": local_update_sha256,
                    "received_updates_sha256": received_update_sha256,
                    "client_schedule_sha256": schedule_sha256,
                    "local_randomness_sha256": local_randomness_sha256,
                    "server_pre_state_sha256": pre_state_sha256,
                    "projection_sha256": projector.sha256,
                    "balanced_coefficient_seed": coefficient_seed,
                    "balanced_coefficient_attempts": coefficient_attempts,
                    "balanced_weighted_mean_error": abs(coefficient_mean),
                    "balanced_weighted_second_moment_error": abs(
                        coefficient_second - 1.0
                    ),
                    "local_energy": local_energy,
                    "local_energy_branch_max_abs_error": local_energy_error,
                    "common_injected_energy": common_injected_energy,
                    "balanced_injected_energy": balanced_injected_energy,
                    "injected_energy_relative_error": abs(
                        common_injected_energy - balanced_injected_energy
                    )
                    / injected_denominator,
                    "common_mean_shift_abs_error": common_shift_error,
                    "common_mean_shift_relative_error": common_shift_error
                    / max(common_norm, eps),
                    "balanced_weighted_mean_norm": balanced_mean_norm,
                    "balanced_weighted_mean_relative_norm": balanced_mean_norm
                    / max(common_norm, eps),
                    "dose_zero_sketch_max_abs_error": dose_zero_sketch_error,
                    "dose_zero_sketch_exact": int(
                        dose != 0.0 or dose_zero_sketch_error == 0.0
                    ),
                    "all_finite": int(np.isfinite(values_for_finite_check).all()),
                    "countsketch_dispersion_local": local_dispersion,
                    "countsketch_dispersion_common": common_dispersion,
                    "countsketch_dispersion_balanced": balanced_dispersion,
                    "masking_common": local_dispersion - common_dispersion,
                    "masking_balanced": local_dispersion - balanced_dispersion,
                    "masking_common_minus_balanced": balanced_dispersion
                    - common_dispersion,
                    "angular_coherence_local": local_angular,
                    "angular_coherence_common": common_angular,
                    "angular_coherence_balanced": balanced_angular,
                    "angular_masking_common": common_angular - local_angular,
                    "angular_masking_balanced": balanced_angular - local_angular,
                    "mapped_countsketch_dispersion_local": mapped_local_dispersion,
                    "mapped_countsketch_dispersion_common": mapped_common_dispersion,
                    "mapped_countsketch_dispersion_balanced": mapped_balanced_dispersion,
                    "mapped_masking_common": mapped_local_dispersion
                    - mapped_common_dispersion,
                    "mapped_masking_balanced": mapped_local_dispersion
                    - mapped_balanced_dispersion,
                    "mapped_masking_common_minus_balanced": mapped_balanced_dispersion
                    - mapped_common_dispersion,
                    **_panel_columns(
                        "masking_common", masking_common_panels
                    ),
                    **_panel_columns(
                        "masking_balanced", masking_balanced_panels
                    ),
                    **_panel_columns(
                        "mapped_masking_common", mapped_masking_common_panels
                    ),
                    **_panel_columns(
                        "mapped_masking_balanced", mapped_masking_balanced_panels
                    ),
                }
                measurement_rows.append(row)

        global_vector = base_candidate
        history.append(global_vector.clone())
        total_steps += round_steps
        trace_rows.append(
            {
                "dataset": dataset_name,
                "operator": operator,
                "scenario": params.scenario,
                "seed": params.seed,
                "round": round_index,
                "learning_rate": round_lr,
                "clients": len(selected),
                "mean_delay": float(np.mean(delays)),
                "local_steps": round_steps,
                "checkpoint_sha256": checkpoint_sha256,
                "local_updates_sha256": local_update_sha256,
                "received_updates_sha256": received_update_sha256,
                "client_schedule_sha256": schedule_sha256,
                "local_randomness_sha256": local_randomness_sha256,
                "server_pre_state_sha256": pre_state_sha256,
                "global_step_norm": float(torch.linalg.norm(base_step).item()),
            }
        )

    summary = {
        "dataset": dataset_name,
        "operator": operator,
        "scenario": params.scenario,
        "seed": params.seed,
        "dirichlet_alpha": params.dirichlet_alpha,
        "client_fraction": params.client_fraction,
        "delay": params.delay,
        "rounds": params.rounds,
        "local_epochs": params.local_epochs,
        "learning_rate": params.learning_rate,
        "measurement_events": len(measurement_rows),
        "measurement_rounds": len({row["round"] for row in measurement_rows}),
        "doses": ",".join(f"{dose:.8g}" for dose in sorted(doses)),
        "total_local_steps": total_steps,
        "projection_sha256": projector.sha256,
        "max_local_energy_branch_error": max(
            (row["local_energy_branch_max_abs_error"] for row in measurement_rows),
            default=float("nan"),
        ),
        "max_injected_energy_relative_error": max(
            (row["injected_energy_relative_error"] for row in measurement_rows),
            default=float("nan"),
        ),
        "max_common_mean_shift_relative_error": max(
            (row["common_mean_shift_relative_error"] for row in measurement_rows),
            default=float("nan"),
        ),
        "max_balanced_mean_relative_norm": max(
            (row["balanced_weighted_mean_relative_norm"] for row in measurement_rows),
            default=float("nan"),
        ),
        "max_balanced_coefficient_mean_error": max(
            (row["balanced_weighted_mean_error"] for row in measurement_rows),
            default=float("nan"),
        ),
        "max_balanced_coefficient_second_moment_error": max(
            (
                row["balanced_weighted_second_moment_error"]
                for row in measurement_rows
            ),
            default=float("nan"),
        ),
        "dose_zero_sketch_exact": int(
            all(row["dose_zero_sketch_exact"] for row in measurement_rows)
        ),
        "all_finite": int(all(row["all_finite"] for row in measurement_rows)),
    }
    return summary, measurement_rows, trace_rows
