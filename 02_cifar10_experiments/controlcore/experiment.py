from __future__ import annotations

import copy
import hashlib
import math
import os
import random
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Any

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms

from .model import CifarResNet20GN
from .observer import (
    EpochInterventionPolicy,
    RoundOrderParameters,
    SelfCalibratedObserver,
    rolling_causal_midrank,
)

warnings.filterwarnings(
    "ignore",
    message=r"dtype\(\): align should be passed as Python or NumPy boolean.*",
    category=np.exceptions.VisibleDeprecationWarning,
)


SAFE_STEP_METHODS = {
    "current_task_safe",
    "current_cross_task_safe",
    "current_safe_no_cross",
    "current_cross_binary_safe",
    "current_cross_soft_safe",
    "current_cross_lagged_soft_safe",
}


@dataclass(frozen=True)
class CifarData:
    train: torch.utils.data.Dataset[Any]
    train_eval: torch.utils.data.Dataset[Any]
    control_probe: torch.utils.data.Dataset[Any]
    audit_probe: torch.utils.data.Dataset[Any]
    validation: torch.utils.data.Dataset[Any]
    test: torch.utils.data.Dataset[Any]
    train_indices: np.ndarray
    probe_indices: np.ndarray
    audit_indices: np.ndarray
    validation_indices: np.ndarray
    labels: np.ndarray


@dataclass(frozen=True)
class RunParams:
    method: str
    scenario: str
    seed: int
    dirichlet_alpha: float
    learning_rate: float
    local_epochs: int
    client_fraction: float
    delay: int
    rounds: int
    target_transport_fraction: float
    operator: str = "fedavg"
    operator_explicit: bool = False


def seed_everything(seed: int) -> None:
    numpy_seed = int(seed) % (2**32)
    torch_seed = int(seed) % (2**63 - 1)
    random.seed(numpy_seed)
    np.random.seed(numpy_seed)
    torch.manual_seed(torch_seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(torch_seed)


def configure_determinism(enabled: bool) -> None:
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = bool(enabled)
    if hasattr(torch.backends.cuda.matmul, "allow_tf32"):
        torch.backends.cuda.matmul.allow_tf32 = False
    if hasattr(torch.backends.cudnn, "allow_tf32"):
        torch.backends.cudnn.allow_tf32 = False
    torch.use_deterministic_algorithms(bool(enabled), warn_only=False)


def _stratified_holdout_split(
    labels: np.ndarray,
    *,
    holdout_size: int,
    seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    holdout: list[int] = []
    classes = np.unique(labels)
    per_class = holdout_size // len(classes)
    remainder = holdout_size % len(classes)
    for position, label in enumerate(classes):
        indices = np.flatnonzero(labels == label)
        rng.shuffle(indices)
        take = per_class + (1 if position < remainder else 0)
        holdout.extend(int(index) for index in indices[:take])
    holdout_indices = np.asarray(sorted(holdout), dtype=np.int64)
    mask = np.ones(len(labels), dtype=bool)
    mask[holdout_indices] = False
    return np.flatnonzero(mask).astype(np.int64), holdout_indices


def load_cifar(config: dict[str, Any]) -> CifarData:
    dataset_name = str(config.get("name", "cifar10")).lower()
    if dataset_name == "cifar10":
        dataset_class = datasets.CIFAR10
        num_classes = 10
        mean = (0.4914, 0.4822, 0.4465)
        std = (0.2470, 0.2435, 0.2616)
    elif dataset_name == "cifar100":
        dataset_class = datasets.CIFAR100
        num_classes = 100
        mean = (0.5071, 0.4867, 0.4408)
        std = (0.2675, 0.2565, 0.2761)
    else:
        raise ValueError(f"Unsupported dataset: {dataset_name}")
    root = Path(config["root"])
    normalize = transforms.Normalize(mean, std)
    train_transform = transforms.Compose([
        transforms.RandomCrop(32, padding=4),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        normalize,
    ])
    eval_transform = transforms.Compose([transforms.ToTensor(), normalize])
    train = dataset_class(root=root, train=True, download=bool(config.get("download", False)), transform=train_transform)
    train_eval = dataset_class(root=root, train=True, download=False, transform=eval_transform)
    test = dataset_class(root=root, train=False, download=False, transform=eval_transform)
    labels = np.asarray(train.targets, dtype=np.int64)

    max_train = config.get("max_train_examples")
    if max_train is not None and int(max_train) < len(labels):
        rng = np.random.default_rng(int(config.get("subset_seed", 1729)))
        selected: list[int] = []
        per_class = int(max_train) // num_classes
        for label in range(num_classes):
            candidates = np.flatnonzero(labels == label)
            rng.shuffle(candidates)
            selected.extend(int(index) for index in candidates[:per_class])
        selected_indices = np.asarray(sorted(selected), dtype=np.int64)
        train = Subset(train, selected_indices.tolist())
        train_eval = Subset(train_eval, selected_indices.tolist())
        labels = labels[selected_indices]

    validation_size = min(int(config.get("validation_size", 5000)), max(10, len(labels) // 5))
    remaining_indices, validation_indices = _stratified_holdout_split(
        labels,
        holdout_size=validation_size,
        seed=int(config.get("split_seed", 20260715)),
    )
    control_size = min(
        int(config.get("server_probe_size", 1000)),
        max(10, len(remaining_indices) // 10),
    )
    remaining_labels = labels[remaining_indices]
    train_relative, control_relative = _stratified_holdout_split(
        remaining_labels,
        holdout_size=control_size,
        seed=int(config.get("probe_split_seed", 20260716)),
    )
    train_candidate = remaining_indices[train_relative]
    control_indices = remaining_indices[control_relative]
    audit_size = min(
        int(config.get("server_audit_probe_size", 1000)),
        max(10, len(train_candidate) // 10),
    )
    train_candidate_labels = labels[train_candidate]
    train_relative, audit_relative = _stratified_holdout_split(
        train_candidate_labels,
        holdout_size=audit_size,
        seed=int(config.get("audit_split_seed", 20260717)),
    )
    train_indices = train_candidate[train_relative]
    audit_indices = train_candidate[audit_relative]
    if np.intersect1d(train_indices, control_indices).size:
        raise RuntimeError("Client training and control probe splits overlap.")
    if np.intersect1d(train_indices, audit_indices).size:
        raise RuntimeError("Client training and audit probe splits overlap.")
    if np.intersect1d(control_indices, audit_indices).size:
        raise RuntimeError("Control and audit probe splits overlap.")
    if np.intersect1d(train_indices, validation_indices).size:
        raise RuntimeError("Client training and validation splits overlap.")
    if np.intersect1d(control_indices, validation_indices).size:
        raise RuntimeError("Control probe and validation splits overlap.")
    if np.intersect1d(audit_indices, validation_indices).size:
        raise RuntimeError("Audit probe and validation splits overlap.")
    if len(train_indices) + len(control_indices) + len(audit_indices) + len(validation_indices) != len(labels):
        raise RuntimeError(f"{dataset_name} split does not cover the selected training set exactly once.")
    control_probe = Subset(train_eval, control_indices.tolist())
    audit_probe = Subset(train_eval, audit_indices.tolist())
    validation = Subset(train_eval, validation_indices.tolist())
    return CifarData(
        train=train,
        train_eval=train_eval,
        control_probe=control_probe,
        audit_probe=audit_probe,
        validation=validation,
        test=test,
        train_indices=train_indices,
        probe_indices=control_indices,
        audit_indices=audit_indices,
        validation_indices=validation_indices,
        labels=labels,
    )


def dirichlet_partition(
    labels: np.ndarray,
    available_indices: np.ndarray,
    *,
    clients: int,
    alpha: float,
    seed: int,
    min_examples: int,
    retries: int = 500,
) -> list[np.ndarray]:
    rng = np.random.default_rng(seed)
    available_labels = labels[available_indices]
    for _ in range(retries):
        partitions: list[list[int]] = [[] for _ in range(clients)]
        for label in np.unique(available_labels):
            class_indices = available_indices[available_labels == label].copy()
            rng.shuffle(class_indices)
            proportions = rng.dirichlet(np.full(clients, alpha, dtype=float))
            boundaries = (np.cumsum(proportions)[:-1] * len(class_indices)).astype(int)
            for client_id, chunk in enumerate(np.split(class_indices, boundaries)):
                partitions[client_id].extend(int(index) for index in chunk)
        if min(map(len, partitions)) >= min_examples:
            return [np.asarray(sorted(indices), dtype=np.int64) for indices in partitions]
    raise RuntimeError("Could not construct a valid Dirichlet partition.")


def flatten_parameters(model: nn.Module) -> torch.Tensor:
    return torch.cat([parameter.detach().reshape(-1).cpu() for parameter in model.parameters()])


def load_vector(model: nn.Module, vector: torch.Tensor) -> None:
    offset = 0
    with torch.no_grad():
        for parameter in model.parameters():
            count = parameter.numel()
            parameter.copy_(vector[offset : offset + count].view_as(parameter).to(parameter.device))
            offset += count
    if offset != vector.numel():
        raise ValueError("Parameter vector length does not match model.")


def cosine(left: torch.Tensor, right: torch.Tensor, eps: float) -> float:
    denominator = float(torch.linalg.norm(left) * torch.linalg.norm(right))
    if denominator <= eps:
        return 0.0
    return float(torch.dot(left, right) / (denominator + eps))


def train_local(
    template: nn.Module,
    start_vector: torch.Tensor,
    dataset: torch.utils.data.Dataset[Any],
    indices: np.ndarray,
    *,
    epochs: int,
    learning_rate: float,
    batch_size: int,
    max_batches_per_epoch: int | None,
    momentum: float,
    weight_decay: float,
    proximal_mu: float,
    device: torch.device,
    seed: int,
) -> tuple[torch.Tensor, int]:
    seed_everything(seed)
    model = copy.deepcopy(template).to(device)
    load_vector(model, start_vector)
    model.train()
    optimizer = torch.optim.SGD(
        model.parameters(),
        lr=learning_rate,
        momentum=momentum,
        weight_decay=weight_decay,
    )
    generator = torch.Generator().manual_seed(int(seed) % (2**63 - 1))
    loader = DataLoader(
        Subset(dataset, indices.tolist()),
        batch_size=batch_size,
        shuffle=True,
        num_workers=0,
        generator=generator,
        drop_last=False,
    )
    criterion = nn.CrossEntropyLoss()
    anchor = start_vector.to(device)
    steps = 0
    for _ in range(epochs):
        for batch_index, (inputs, targets) in enumerate(loader):
            if max_batches_per_epoch is not None and batch_index >= max_batches_per_epoch:
                break
            inputs = inputs.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(inputs), targets)
            if proximal_mu > 0.0:
                current = torch.nn.utils.parameters_to_vector(model.parameters())
                loss = loss + 0.5 * proximal_mu * torch.sum((current - anchor) ** 2)
            loss.backward()
            optimizer.step()
            steps += 1
    return flatten_parameters(model), steps


def apply_server_operator(
    received_mean: torch.Tensor,
    *,
    received_stack: torch.Tensor | None = None,
    operator: str,
    state: dict[str, Any],
    config: dict[str, Any],
    eps: float,
) -> torch.Tensor:
    """Map the common client aggregate to the actual uncorrected server step."""
    name = str(operator).lower()
    if name in {"fedavg", "fedprox"}:
        state["last_client_steps"] = received_stack
        return received_mean
    if name != "fedadam":
        raise ValueError(f"Unsupported federated operator: {operator}")

    beta1 = float(config.get("beta1", 0.9))
    beta2 = float(config.get("beta2", 0.99))
    server_lr = float(config.get("server_lr", 0.01))
    tau = float(config.get("tau", 1e-3))
    previous_m = state.get("m", torch.zeros_like(received_mean))
    previous_v = state.get("v", torch.zeros_like(received_mean))
    state["round"] = int(state.get("round", 0)) + 1
    if "m" not in state:
        state["m"] = torch.zeros_like(received_mean)
        state["v"] = torch.zeros_like(received_mean)
    state["m"] = beta1 * previous_m + (1.0 - beta1) * received_mean
    state["v"] = beta2 * previous_v + (1.0 - beta2) * received_mean.square()
    moment = state["m"] / (1.0 - beta1 ** state["round"])
    variance = state["v"] / (1.0 - beta2 ** state["round"])
    preconditioner = server_lr / (
        torch.sqrt(torch.clamp(variance, min=0.0)) + max(tau, eps)
    )
    if received_stack is not None:
        client_moments = (
            beta1 * previous_m.unsqueeze(0) + (1.0 - beta1) * received_stack
        ) / (1.0 - beta1 ** state["round"])
        state["last_client_steps"] = preconditioner.unsqueeze(0) * client_moments
    else:
        state["last_client_steps"] = None
    return preconditioner * moment


def evaluate(
    template: nn.Module,
    vector: torch.Tensor,
    dataset: torch.utils.data.Dataset[Any],
    *,
    batch_size: int,
    max_batches: int | None,
    device: torch.device,
) -> tuple[float, float]:
    model = copy.deepcopy(template).to(device)
    load_vector(model, vector)
    model.eval()
    criterion = nn.CrossEntropyLoss(reduction="sum")
    loss_sum = 0.0
    correct = 0
    examples = 0
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=0)
    with torch.no_grad():
        for batch_index, (inputs, targets) in enumerate(loader):
            if max_batches is not None and batch_index >= max_batches:
                break
            inputs = inputs.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)
            outputs = model(inputs)
            loss_sum += float(criterion(outputs, targets).item())
            correct += int((outputs.argmax(dim=1) == targets).sum().item())
            examples += int(targets.numel())
    return loss_sum / max(1, examples), correct / max(1, examples)


def probe_loss_and_gradient(
    template: nn.Module,
    vector: torch.Tensor,
    dataset: torch.utils.data.Dataset[Any],
    *,
    batch_size: int,
    max_batches: int,
    device: torch.device,
) -> tuple[float, torch.Tensor]:
    model = copy.deepcopy(template).to(device)
    load_vector(model, vector)
    model.eval()
    criterion = nn.CrossEntropyLoss(reduction="sum")
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=0)
    loss_sum = 0.0
    examples = 0
    model.zero_grad(set_to_none=True)
    for batch_index, (inputs, targets) in enumerate(loader):
        if batch_index >= max_batches:
            break
        inputs = inputs.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)
        loss = criterion(model(inputs), targets)
        loss.backward()
        loss_sum += float(loss.item())
        examples += int(targets.numel())
    gradient = torch.cat([
        parameter.grad.detach().reshape(-1).cpu()
        if parameter.grad is not None
        else torch.zeros_like(parameter.detach().reshape(-1).cpu())
        for parameter in model.parameters()
    ])
    gradient /= max(1, examples)
    return loss_sum / max(1, examples), gradient


def probe_loss_only(
    template: nn.Module,
    vector: torch.Tensor,
    dataset: torch.utils.data.Dataset[Any],
    *,
    batch_size: int,
    max_batches: int,
    device: torch.device,
) -> float:
    loss, _ = evaluate(
        template,
        vector,
        dataset,
        batch_size=batch_size,
        max_batches=max_batches,
        device=device,
    )
    return float(loss)


def armijo_safe_correction(
    template: nn.Module,
    base_vector: torch.Tensor,
    correction: torch.Tensor,
    dataset: torch.utils.data.Dataset[Any],
    *,
    batch_size: int,
    max_batches: int,
    contraction: float,
    sufficient_decrease: float,
    max_backtracks: int,
    minimum_scale: float,
    device: torch.device,
    eps: float,
) -> tuple[torch.Tensor, float, int, float, float, float, str]:
    """Backtrack a correction on a disjoint server calibration objective."""
    base_loss, gradient = probe_loss_and_gradient(
        template,
        base_vector,
        dataset,
        batch_size=batch_size,
        max_batches=max_batches,
        device=device,
    )
    directional_derivative = float(torch.dot(gradient, correction).item())
    if float(torch.linalg.norm(correction).item()) <= eps:
        return torch.zeros_like(correction), 0.0, 0, base_loss, base_loss, directional_derivative, "zero_correction"
    if directional_derivative >= 0.0:
        return torch.zeros_like(correction), 0.0, 0, base_loss, base_loss, directional_derivative, "non_descent_direction"

    scale = 1.0
    last_loss = base_loss
    for backtracks in range(max(0, max_backtracks) + 1):
        candidate = base_vector + scale * correction
        candidate_loss = probe_loss_only(
            template,
            candidate,
            dataset,
            batch_size=batch_size,
            max_batches=max_batches,
            device=device,
        )
        last_loss = candidate_loss
        bound = base_loss + sufficient_decrease * scale * directional_derivative
        if candidate_loss <= bound:
            return (
                scale * correction,
                scale,
                backtracks,
                base_loss,
                candidate_loss,
                directional_derivative,
                "accepted",
            )
        scale *= contraction
        if scale < minimum_scale:
            break
    return (
        torch.zeros_like(correction),
        0.0,
        max(0, max_backtracks) + 1,
        base_loss,
        last_loss,
        directional_derivative,
        "armijo_rejected",
    )


def cross_bootstrap_metrics(
    updates: torch.Tensor,
    *,
    replicates: int,
    panel_size: int,
    seed: int,
    eps: float,
) -> tuple[float, float, float, float]:
    rng = np.random.default_rng(seed)
    signals: list[float] = []
    noises: list[float] = []
    cosines: list[float] = []
    clients = updates.shape[0]
    for _ in range(max(1, replicates)):
        indices_a = rng.integers(0, clients, size=max(1, panel_size))
        indices_b = rng.integers(0, clients, size=max(1, panel_size))
        mean_a = updates[torch.as_tensor(indices_a, dtype=torch.long)].mean(dim=0)
        mean_b = updates[torch.as_tensor(indices_b, dtype=torch.long)].mean(dim=0)
        signal = float(torch.dot(mean_a, mean_b).item())
        noise = float(
            0.5 * (torch.dot(mean_a, mean_a) + torch.dot(mean_b, mean_b)).item()
            - signal
        )
        signals.append(signal)
        noises.append(max(0.0, noise))
        cosines.append(cosine(mean_a, mean_b, eps))
    signal_mean = float(np.mean(signals))
    noise_mean = float(np.mean(noises))
    snr = max(0.0, signal_mean) / (noise_mean + eps)
    return signal_mean, noise_mean, snr, float(np.mean(cosines))


def online_gate_decision(
    *,
    method: str,
    cross_signal: float,
    cross_snr: float,
    task_compatible: bool,
    cross_signal_min: float,
    cross_snr_min: float,
) -> tuple[bool, bool, bool, str]:
    cross_ok = bool(cross_signal > cross_signal_min and cross_snr >= cross_snr_min)
    task_ok = bool(task_compatible)
    if method == "pseudo_sham":
        return cross_ok, task_ok, False, "sham"
    if method == "current_cross_fixed":
        return (
            cross_ok,
            task_ok,
            cross_ok,
            "current_cross_fixed_accepted" if cross_ok else "cross_gate_rejected",
        )
    if method == "current_task_only_fixed":
        return (
            cross_ok,
            task_ok,
            task_ok,
            "current_task_only_fixed_accepted" if task_ok else "task_gate_rejected",
        )
    if method in {"current_task_fixed", "current_cross_task_fixed"}:
        if not cross_ok:
            return cross_ok, task_ok, False, "cross_gate_rejected"
        return (
            cross_ok,
            task_ok,
            task_ok,
            "current_cross_task_fixed_accepted" if task_ok else "task_gate_rejected",
        )
    if method in {"current_task_safe", "current_cross_task_safe"}:
        if not cross_ok:
            return cross_ok, task_ok, False, "cross_gate_rejected"
        return (
            cross_ok,
            task_ok,
            task_ok,
            "safe_step_pending" if task_ok else "task_gate_rejected",
        )
    if method == "current_safe_no_cross":
        return cross_ok, task_ok, True, "safe_no_cross_pending"
    if method == "current_cross_binary_safe":
        return (
            cross_ok,
            task_ok,
            cross_ok,
            "cross_binary_safe_pending" if cross_ok else "cross_gate_rejected",
        )
    if method == "current_cross_soft_safe":
        return cross_ok, task_ok, True, "cross_soft_safe_pending"
    if method == "current_cross_lagged_soft_safe":
        return cross_ok, task_ok, True, "cross_lagged_soft_safe_pending"
    raise ValueError(f"Unknown current-coordinate dual-probe method: {method}")


def select_task_gate_alignment(
    *,
    source: str,
    local_consensus_alignment: float,
    received_current_alignment: float,
    pre_action_received_alignment: float,
) -> float:
    """Select the preregistered task-compatibility signal without endpoint data."""
    values = {
        "post_raw_local": local_consensus_alignment,
        "post_raw_received": received_current_alignment,
        "pre_action_received": pre_action_received_alignment,
    }
    if source not in values:
        raise ValueError(f"Unknown task gate alignment source: {source}")
    return float(values[source])


def task_alignment_lcb(
    alignments: list[float] | np.ndarray,
    *,
    confidence_z: float,
) -> tuple[float, float, float, int]:
    """Return mean, sample standard deviation, and a one-sided lower bound."""
    values = np.asarray(alignments, dtype=float)
    values = values[np.isfinite(values)]
    count = int(values.size)
    if count == 0:
        return float("nan"), float("nan"), float("nan"), 0
    mean = float(values.mean())
    std = float(values.std(ddof=1)) if count > 1 else 0.0
    lower = mean - float(confidence_z) * std / math.sqrt(count)
    return mean, std, float(lower), count


def panel_task_alignment_statistics(
    template: nn.Module,
    vector: torch.Tensor,
    reference_direction: torch.Tensor,
    dataset: torch.utils.data.Dataset[Any],
    *,
    panels: int,
    batch_size: int,
    max_batches: int,
    panel_seed: int,
    confidence_z: float,
    device: torch.device,
    eps: float,
) -> tuple[float, float, float, int]:
    """Estimate task compatibility on disjoint control-probe panels."""
    if float(torch.linalg.norm(reference_direction).item()) <= eps or len(dataset) == 0:
        return float("nan"), float("nan"), float("nan"), 0
    panel_count = max(1, min(int(panels), len(dataset)))
    indices = np.random.default_rng(int(panel_seed)).permutation(len(dataset))
    alignments: list[float] = []
    for panel_indices in np.array_split(indices, panel_count):
        if len(panel_indices) == 0:
            continue
        panel_dataset = Subset(dataset, panel_indices.tolist())
        _, gradient = probe_loss_and_gradient(
            template,
            vector,
            panel_dataset,
            batch_size=batch_size,
            max_batches=max_batches,
            device=device,
        )
        alignments.append(cosine(reference_direction, -gradient, eps))
    return task_alignment_lcb(alignments, confidence_z=confidence_z)


def cross_soft_dose_factor(
    score: float,
    *,
    lower: float,
    upper: float,
    minimum_factor: float,
) -> float:
    """Map a causal Cross reliability score to a bounded correction-cap factor."""
    minimum = float(np.clip(minimum_factor, 0.0, 1.0))
    if not np.isfinite(score):
        return minimum
    if upper <= lower:
        raise ValueError("cross soft-dose upper bound must exceed lower bound")
    normalized = float(np.clip((float(score) - lower) / (upper - lower), 0.0, 1.0))
    return minimum + (1.0 - minimum) * normalized


def joint_transport_task_direction(
    transport_direction: torch.Tensor,
    task_descent: torch.Tensor,
    *,
    minimum_joint_alignment: float,
    eps: float,
) -> tuple[torch.Tensor | None, float, float, str]:
    transport_norm = float(torch.linalg.norm(transport_direction).item())
    task_norm = float(torch.linalg.norm(task_descent).item())
    if transport_norm <= eps:
        return None, float("nan"), float("nan"), "zero_transport_direction"
    if task_norm <= eps:
        return None, float("nan"), float("nan"), "zero_task_direction"
    transport_unit = transport_direction / (transport_norm + eps)
    task_unit = task_descent / (task_norm + eps)
    joint = transport_unit + task_unit
    joint_norm = float(torch.linalg.norm(joint).item())
    if joint_norm <= eps:
        return None, 0.0, 0.0, "opposed_directions"
    joint_unit = joint / (joint_norm + eps)
    transport_alignment = float(torch.dot(joint_unit, transport_unit).item())
    task_alignment = float(torch.dot(joint_unit, task_unit).item())
    if min(transport_alignment, task_alignment) < minimum_joint_alignment:
        return None, transport_alignment, task_alignment, "weak_joint_alignment"
    return joint_unit, transport_alignment, task_alignment, "compatible"


def transport_target_correction(
    raw_aggregate: torch.Tensor,
    transport_direction: torch.Tensor,
    action_direction: torch.Tensor,
    *,
    target_projection: float,
    maximum_correction_norm: float,
    eps: float,
) -> tuple[torch.Tensor, float, float, float, bool]:
    raw_projection = float(torch.dot(raw_aggregate, transport_direction).item())
    deficit = max(0.0, float(target_projection) - raw_projection)
    action_transport_alignment = float(torch.dot(action_direction, transport_direction).item())
    if deficit <= eps or action_transport_alignment <= eps or maximum_correction_norm <= eps:
        return torch.zeros_like(raw_aggregate), raw_projection, deficit, 0.0, False
    requested_norm = deficit / action_transport_alignment
    applied_norm = min(requested_norm, float(maximum_correction_norm))
    capped = bool(applied_norm + eps < requested_norm)
    return applied_norm * action_direction, raw_projection, deficit, requested_norm, capped


def build_observer(config: dict[str, Any]) -> SelfCalibratedObserver:
    return SelfCalibratedObserver(**{
        "monitoring_start_round": int(config["monitoring_start_round"]),
        "fast_window": int(config["fast_window"]),
        "packet_min_age": int(config["packet_min_age"]),
        "packet_cadence": int(config["packet_cadence"]),
        "packet_rank": float(config["packet_rank"]),
        "packet_component_floor": float(config["packet_component_floor"]),
        "packet_persistence": int(config["packet_persistence"]),
        "packet_hit_window": int(config.get("packet_hit_window", 3)),
    })


def run_federated_cifar(
    *,
    data: CifarData,
    partitions: list[np.ndarray],
    params: RunParams,
    config: dict[str, Any],
) -> tuple[dict[str, Any], list[dict[str, Any]], dict[str, torch.Tensor]]:
    seed_everything(params.seed)
    train_cfg = config["training"]
    eval_cfg = config["evaluation"]
    observer_cfg = config["observer"]
    probe_cfg = config["probe"]
    federated_cfg = config.get("federated", {})
    server_optimizer_cfg = config.get("server_optimizer", {})
    device = torch.device(str(train_cfg["device"]))
    configure_determinism(bool(train_cfg.get("deterministic", True)))
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(f"CUDA requested but unavailable: {device}")
    dataset_name = str(config["dataset"].get("name", "cifar10")).lower()
    operator = str(params.operator).lower()
    if operator not in {"fedavg", "fedprox", "fedadam"}:
        raise ValueError(f"Unsupported federated operator: {params.operator}")
    proximal_mu = float(federated_cfg.get("fedprox_mu", 0.01)) if operator == "fedprox" else 0.0
    num_classes = 10 if dataset_name == "cifar10" else 100
    template = CifarResNet20GN(
        num_classes=num_classes,
        width=int(train_cfg.get("width", 16)),
        norm_groups=int(train_cfg.get("norm_groups", 8)),
    )
    global_vector = flatten_parameters(template)
    initial_vector = global_vector.clone()
    history: list[torch.Tensor] = [global_vector.clone()]
    policy = EpochInterventionPolicy(
        method=params.method,
        seed=params.seed,
        scenario=params.scenario,
        base_epochs=params.local_epochs,
        reduced_epochs=int(observer_cfg["reduced_local_epochs"]),
        intervention_rounds=int(observer_cfg["intervention_rounds"]),
        random_age_choices=[int(value) for value in observer_cfg["random_age_choices"]],
        observer=build_observer(observer_cfg),
        latest_trigger_round=int(observer_cfg["latest_trigger_round"]),
        forced_trigger_round=(
            None
            if observer_cfg.get("forced_trigger_round") is None
            else int(observer_cfg["forced_trigger_round"])
        ),
    )
    eps = float(config.get("eps", 1e-12))
    transport_direction: torch.Tensor | None = None
    aggregate_history: list[torch.Tensor] = []
    previous_cross_direction: torch.Tensor | None = None
    signed_transport_history: list[float] = []
    aggregate_norm_history: list[float] = []
    local_transverse_history: list[float] = []
    cross_snr_history: list[float] = []
    cross_gate_score_history: list[float] = []
    frozen_restore_direction: torch.Tensor | None = None
    frozen_correction_magnitude: float | None = None
    frozen_correction_cap: float | None = None
    cumulative_path = 0.0
    previous_transverse_rms: float | None = None
    best_val_acc = -1.0
    best_val_round = -1
    best_vector = global_vector.clone()
    last_val_loss = float("nan")
    last_val_acc = float("nan")
    trace: list[dict[str, Any]] = []
    total_local_epochs = 0
    total_local_steps = 0
    total_action_magnitude = 0.0
    server_operator_state: dict[str, Any] = {}
    partition_digest = hashlib.sha256()
    for client_id, indices in enumerate(partitions):
        partition_digest.update(f"{client_id}:".encode("ascii"))
        partition_digest.update(np.asarray(indices, dtype=np.int64).tobytes())
    partition_hash = partition_digest.hexdigest()

    for round_index in range(params.rounds):
        local_epochs, action_active = policy.epochs_for_round(round_index)
        round_lr = params.learning_rate
        if str(train_cfg.get("lr_schedule", "constant")) == "cosine":
            minimum = float(train_cfg.get("lr_min_factor", 0.05))
            phase = round_index / max(1, params.rounds - 1)
            round_lr *= minimum + (1.0 - minimum) * 0.5 * (1.0 + math.cos(math.pi * phase))
        clients_per_round = max(1, int(math.ceil(len(partitions) * params.client_fraction)))
        selection_rng = np.random.default_rng(params.seed * 1000003 + round_index * 9176 + 11)
        selected = np.sort(selection_rng.choice(len(partitions), size=clients_per_round, replace=False))
        local_innovations: list[torch.Tensor] = []
        received_updates: list[torch.Tensor] = []
        stale_offsets: list[torch.Tensor] = []
        sizes: list[int] = []
        delays: list[int] = []
        round_steps = 0
        for client_id in selected:
            delay_rng = np.random.default_rng(params.seed * 2000003 + round_index * 7919 + int(client_id) * 101)
            delay = int(delay_rng.integers(0, params.delay + 1)) if params.delay > 0 else 0
            start_index = max(0, len(history) - 1 - delay)
            start_vector = history[start_index]
            local_seed = params.seed * 10000019 + round_index * 1009 + int(client_id) * 37
            local_vector, steps = train_local(
                template,
                start_vector,
                data.train,
                partitions[int(client_id)],
                epochs=local_epochs,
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
            local_innovations.append(local_vector - start_vector)
            received_updates.append(local_vector - global_vector)
            stale_offsets.append(start_vector - global_vector)
            sizes.append(len(partitions[int(client_id)]))
            delays.append(delay)
            round_steps += steps

        weights = np.asarray(sizes, dtype=float)
        weights /= weights.sum()
        schedule_payload = ";".join(
            f"{int(client_id)}:{int(delay)}"
            for client_id, delay in zip(selected.tolist(), delays, strict=True)
        )
        selection_payload = ";".join(str(int(client_id)) for client_id in selected)
        selection_hash = hashlib.sha256(selection_payload.encode("ascii")).hexdigest()
        schedule_hash = hashlib.sha256(schedule_payload.encode("ascii")).hexdigest()
        local_stack = torch.stack(local_innovations)
        received_stack = torch.stack(received_updates)
        stale_stack = torch.stack(stale_offsets)
        weight_tensor = torch.as_tensor(weights, dtype=local_stack.dtype).view(-1, 1)

        local_equal_mean = local_stack.mean(dim=0)
        configured_panel = probe_cfg.get("cross_panel_size")
        panel_size = (
            max(1, len(selected) // 2)
            if configured_panel is None
            else max(1, int(configured_panel))
        )
        cross_signal, cross_noise, cross_snr, cross_cosine = cross_bootstrap_metrics(
            local_stack,
            replicates=int(probe_cfg.get("cross_bootstrap_replicates", 32)),
            panel_size=panel_size,
            seed=params.seed * 7000003 + round_index * 104729 + 17,
            eps=eps,
        )
        cross_gate_mode = str(config["gate"].get("cross_gate_mode", "absolute"))
        rank_window = (
            int(config["gate"].get("cross_rank_window", 20))
            if cross_gate_mode == "rolling_causal_rank"
            else max(1, len(cross_snr_history))
        )
        cross_snr_rank = rolling_causal_midrank(
            cross_snr_history,
            cross_snr,
            rank_window,
        )
        cross_gate_score = (
            cross_snr_rank
            if cross_gate_mode in {"causal_rank", "rolling_causal_rank"}
            else cross_snr
        )
        cross_gate_threshold = (
            float(config["gate"].get("cross_rank_min", 0.60))
            if cross_gate_mode in {"causal_rank", "rolling_causal_rank"}
            else float(config["gate"].get("cross_snr_min", 1.0))
        )
        lagged_local_projection = (
            float(torch.dot(local_equal_mean, previous_cross_direction).item())
            if previous_cross_direction is not None
            else float("nan")
        )

        local_mean = torch.sum(weight_tensor * local_stack, dim=0)
        local_centered = local_stack - local_mean
        local_energy = float(torch.sum(weight_tensor * (local_stack * local_stack)).item())
        local_transverse = float(torch.sum(weight_tensor * (local_centered * local_centered)).item())
        drift_ratio = float(np.clip(local_transverse / (local_energy + eps), 0.0, 1.0))
        local_transverse_history.append(local_transverse)

        received_mean = torch.sum(weight_tensor * received_stack, dim=0)
        received_centered = received_stack - received_mean
        received_energy = float(torch.sum(weight_tensor * (received_stack * received_stack)).item())
        received_transverse = float(torch.sum(weight_tensor * (received_centered * received_centered)).item())
        received_drift_ratio = float(np.clip(received_transverse / (received_energy + eps), 0.0, 1.0))
        staleness_energy = float(torch.sum(weight_tensor * (stale_stack * stale_stack)).item())
        raw_aggregate = apply_server_operator(
            received_mean,
            received_stack=received_stack,
            operator=operator,
            state=server_operator_state,
            config=server_optimizer_cfg,
            eps=eps,
        )
        operator_received_stack = server_operator_state.get("last_client_steps")
        if operator_received_stack is None:
            operator_received_stack = received_stack
        operator_received_centered = operator_received_stack - raw_aggregate
        operator_received_energy = float(
            torch.sum(weight_tensor * operator_received_stack.square()).item()
        )
        operator_received_transverse = float(
            torch.sum(weight_tensor * operator_received_centered.square()).item()
        )
        operator_received_drift_ratio = float(
            np.clip(
                operator_received_transverse / (operator_received_energy + eps),
                0.0,
                1.0,
            )
        )

        lagged_received_projection = (
            float(torch.dot(raw_aggregate, previous_cross_direction).item())
            if previous_cross_direction is not None
            else float("nan")
        )
        temporal_reliability = float("nan")
        temporal_instant_cosine = float("nan")
        if transport_direction is not None and float(torch.linalg.norm(transport_direction).item()) > eps:
            temporal_instant_cosine = abs(cosine(raw_aggregate, transport_direction, eps))
            reliability_window = int(probe_cfg.get("temporal_window", 10))
            recent_aggregates = (aggregate_history + [raw_aggregate])[-max(1, reliability_window) :]
            temporal_reliability = float(np.mean([
                abs(cosine(vector, transport_direction, eps))
                for vector in recent_aggregates
            ]))

        probe_loss = float("nan")
        probe_gradient_norm = float("nan")
        probe_local_alignment = float("nan")
        probe_weighted_local_alignment = float("nan")
        probe_message_alignment = float("nan")
        probe_received_alignment = float("nan")
        probe_ema_alignment = float("nan")
        probe_interval = max(1, int(probe_cfg.get("interval", 1)))
        if round_index % probe_interval == 0:
            probe_loss, probe_gradient = probe_loss_and_gradient(
                template,
                global_vector,
                data.control_probe,
                batch_size=int(probe_cfg.get("batch_size", 256)),
                max_batches=int(probe_cfg.get("max_batches", 1)),
                device=device,
            )
            probe_descent = -probe_gradient
            probe_gradient_norm = float(torch.linalg.norm(probe_gradient).item())
            probe_local_alignment = cosine(local_equal_mean, probe_descent, eps)
            probe_weighted_local_alignment = cosine(local_mean, probe_descent, eps)
            probe_message_alignment = cosine(received_mean, probe_descent, eps)
            probe_received_alignment = cosine(raw_aggregate, probe_descent, eps)
            probe_ema_alignment = (
                cosine(transport_direction, probe_descent, eps)
                if transport_direction is not None
                else float("nan")
            )

        raw_parallel = 0.0
        transport_gain = 1.0
        aggregate = raw_aggregate
        direction_unit: torch.Tensor | None = None
        if transport_direction is not None and float(torch.linalg.norm(transport_direction).item()) > eps:
            direction_unit = transport_direction / (torch.linalg.norm(transport_direction) + eps)
            raw_parallel = float(torch.dot(raw_aggregate, direction_unit).item())
        raw_restore_projection = 0.0
        applied_restore_projection = 0.0
        restoration_applied = False
        online_cross_condition = False
        online_task_condition = False
        online_gate_accepted = False
        logical_gate_accepted = False
        online_gate_reason = "not_active"
        joint_transport_alignment = float("nan")
        joint_task_alignment = float("nan")
        task_alignment_mean = float("nan")
        task_alignment_std = float("nan")
        task_alignment_lcb_value = float("nan")
        task_alignment_panel_count = 0
        task_gate_score = float("nan")
        cross_dose_score = cross_gate_score
        cross_dose_factor = 1.0
        cross_dose_source = "fixed_full"
        transport_deficit = 0.0
        requested_correction_norm = 0.0
        correction_capped = False
        attempted_correction_norm = 0.0
        accepted_correction_norm = 0.0
        safe_step_scale = 0.0
        safe_backtracks = 0
        safe_probe_loss_before = float("nan")
        safe_probe_loss_after = float("nan")
        safe_directional_derivative = float("nan")
        safe_step_reason = "not_active"
        if (
            action_active
            and frozen_correction_magnitude is not None
            and frozen_correction_cap is not None
        ):
            audit_base_vector = global_vector + raw_aggregate
            safe_probe_loss_before, action_gradient = probe_loss_and_gradient(
                template,
                audit_base_vector,
                data.control_probe,
                batch_size=int(probe_cfg.get("batch_size", 256)),
                max_batches=int(probe_cfg.get("max_batches", 1)),
                device=device,
            )
            task_descent = -action_gradient
            task_norm = float(torch.linalg.norm(task_descent).item())
            current_task_direction = (
                task_descent / (task_norm + eps) if task_norm > eps else None
            )
            if current_task_direction is not None:
                raw_restore_projection = float(
                    torch.dot(raw_aggregate, current_task_direction).item()
                )
            action_norm = float(torch.linalg.norm(local_equal_mean).item())
            local_consensus_direction = (
                local_equal_mean / (action_norm + eps) if action_norm > eps else None
            )
            local_consensus_alignment = (
                float(torch.dot(local_consensus_direction, current_task_direction).item())
                if local_consensus_direction is not None and current_task_direction is not None
                else float("nan")
            )
            received_current_alignment = (
                float(torch.dot(raw_aggregate, current_task_direction).item())
                if current_task_direction is not None
                else float("nan")
            )
            task_gate_source = str(
                config["gate"].get("task_alignment_source", "post_raw_local")
            )
            joint_task_alignment = select_task_gate_alignment(
                source=task_gate_source,
                local_consensus_alignment=local_consensus_alignment,
                received_current_alignment=received_current_alignment,
                pre_action_received_alignment=probe_received_alignment,
            )
            task_gate_mode = str(config["gate"].get("task_gate_mode", "point_alignment"))
            if task_gate_mode == "panel_lcb":
                task_reference_direction = (
                    local_equal_mean if task_gate_source == "post_raw_local" else raw_aggregate
                )
                task_reference_vector = (
                    global_vector
                    if task_gate_source == "pre_action_received"
                    else audit_base_vector
                )
                (
                    task_alignment_mean,
                    task_alignment_std,
                    task_alignment_lcb_value,
                    task_alignment_panel_count,
                ) = panel_task_alignment_statistics(
                    template,
                    task_reference_vector,
                    task_reference_direction,
                    data.control_probe,
                    panels=int(config["gate"].get("task_panel_count", 4)),
                    batch_size=int(config["gate"].get("task_panel_batch_size", 256)),
                    max_batches=int(config["gate"].get("task_panel_max_batches", 1)),
                    panel_seed=int(config["gate"].get("task_panel_seed", 20260720)),
                    confidence_z=float(config["gate"].get("task_confidence_z", 1.645)),
                    device=device,
                    eps=eps,
                )
                task_gate_score = task_alignment_lcb_value
            elif task_gate_mode == "point_alignment":
                task_alignment_mean = joint_task_alignment
                task_alignment_std = 0.0 if np.isfinite(joint_task_alignment) else float("nan")
                task_alignment_lcb_value = joint_task_alignment
                task_alignment_panel_count = int(np.isfinite(joint_task_alignment))
                task_gate_score = joint_task_alignment
            else:
                raise ValueError(f"Unknown task gate mode: {task_gate_mode}")
            online_task_condition = bool(
                np.isfinite(task_gate_score)
                and task_gate_score >= float(config["gate"].get("task_alignment_min", 0.10))
            )
            if params.method == "pseudo_sham":
                cross_dose_score = cross_gate_score
                cross_dose_factor = 0.0
                cross_dose_source = "sham"
            elif params.method == "current_cross_soft_safe":
                cross_dose_score = cross_gate_score
                cross_dose_factor = cross_soft_dose_factor(
                    cross_dose_score,
                    lower=float(config["gate"].get("cross_soft_lower", 0.40)),
                    upper=float(config["gate"].get("cross_soft_upper", 0.80)),
                    minimum_factor=float(config["gate"].get("cross_soft_minimum_factor", 0.25)),
                )
                cross_dose_source = "current_cross"
            elif params.method == "current_cross_lagged_soft_safe":
                lag = max(1, int(config["gate"].get("cross_soft_lag", 5)))
                cross_dose_score = (
                    float(cross_gate_score_history[-lag])
                    if len(cross_gate_score_history) >= lag
                    else float("nan")
                )
                cross_dose_factor = cross_soft_dose_factor(
                    cross_dose_score,
                    lower=float(config["gate"].get("cross_soft_lower", 0.40)),
                    upper=float(config["gate"].get("cross_soft_upper", 0.80)),
                    minimum_factor=float(config["gate"].get("cross_soft_minimum_factor", 0.25)),
                )
                cross_dose_source = f"lagged_cross_{lag}"
            elif params.method == "current_cross_binary_safe":
                cross_dose_source = "binary_cross"
            elif params.method == "current_safe_no_cross":
                cross_dose_source = "no_cross"
            online_cross_condition, _, online_gate_accepted, online_gate_reason = online_gate_decision(
                method=params.method,
                cross_signal=cross_signal,
                cross_snr=cross_gate_score,
                task_compatible=online_task_condition,
                cross_signal_min=float(config["gate"].get("cross_signal_min", 0.0)),
                cross_snr_min=cross_gate_threshold,
            )
            action_direction = current_task_direction
            if current_task_direction is None or local_consensus_direction is None:
                online_gate_accepted = False
                online_gate_reason = "zero_current_direction"
            if params.method == "pseudo_sham":
                online_gate_accepted = False
                online_gate_reason = "sham"
            logical_gate_accepted = online_gate_accepted

            candidate_correction = torch.zeros_like(raw_aggregate)
            if online_gate_accepted and action_direction is not None and current_task_direction is not None:
                (
                    candidate_correction,
                    raw_restore_projection,
                    transport_deficit,
                    requested_correction_norm,
                    correction_capped,
                ) = transport_target_correction(
                    raw_aggregate,
                    current_task_direction,
                    action_direction,
                    target_projection=frozen_correction_magnitude,
                    maximum_correction_norm=frozen_correction_cap * cross_dose_factor,
                    eps=eps,
                )
                if float(torch.linalg.norm(candidate_correction).item()) <= eps:
                    online_gate_accepted = False
                    online_gate_reason = "transport_target_already_met"
            attempted_correction_norm = float(torch.linalg.norm(candidate_correction).item())
            accepted_correction = candidate_correction
            safe_directional_derivative = float(
                torch.dot(action_gradient, candidate_correction).item()
            )
            safe_step_scale = 1.0 if online_gate_accepted else 0.0
            safe_step_reason = "fixed_transport_step" if online_gate_accepted else online_gate_reason
            if params.method in SAFE_STEP_METHODS and online_gate_accepted:
                safe_cfg = config["safe_step"]
                (
                    accepted_correction,
                    safe_step_scale,
                    safe_backtracks,
                    safe_probe_loss_before,
                    safe_probe_loss_after,
                    safe_directional_derivative,
                    safe_step_reason,
                ) = armijo_safe_correction(
                    template,
                    audit_base_vector,
                    candidate_correction,
                    data.control_probe,
                    batch_size=int(probe_cfg.get("batch_size", 256)),
                    max_batches=int(probe_cfg.get("max_batches", 1)),
                    contraction=float(safe_cfg.get("contraction", 0.5)),
                    sufficient_decrease=float(safe_cfg.get("sufficient_decrease", 1e-4)),
                    max_backtracks=int(safe_cfg.get("max_backtracks", 6)),
                    minimum_scale=float(safe_cfg.get("minimum_scale", 1.0 / 64.0)),
                    device=device,
                    eps=eps,
                )
                policy.record_safe_acceptance(safe_step_scale > 0.0)
                if safe_step_scale <= 0.0:
                    online_gate_reason = safe_step_reason
            accepted_correction_norm = float(torch.linalg.norm(accepted_correction).item())
            aggregate = raw_aggregate + accepted_correction
            applied_restore_projection = (
                float(torch.dot(aggregate, current_task_direction).item())
                if current_task_direction is not None
                else 0.0
            )
            restoration_applied = accepted_correction_norm > eps
            total_action_magnitude += accepted_correction_norm
        elif action_active:
            online_gate_reason = "missing_current_target"
            safe_step_reason = online_gate_reason
        if action_active and not np.isfinite(safe_probe_loss_before):
            audit_base_vector = global_vector + raw_aggregate
            safe_probe_loss_before, audit_gradient = probe_loss_and_gradient(
                template,
                audit_base_vector,
                data.control_probe,
                batch_size=int(probe_cfg.get("batch_size", 256)),
                max_batches=int(probe_cfg.get("max_batches", 1)),
                device=device,
            )
            safe_probe_loss_after = probe_loss_only(
                template,
                global_vector + aggregate,
                data.control_probe,
                batch_size=int(probe_cfg.get("batch_size", 256)),
                max_batches=int(probe_cfg.get("max_batches", 1)),
                device=device,
            )
        elif action_active and not np.isfinite(safe_probe_loss_after):
            safe_probe_loss_after = probe_loss_only(
                template,
                global_vector + aggregate,
                data.control_probe,
                batch_size=int(probe_cfg.get("batch_size", 256)),
                max_batches=int(probe_cfg.get("max_batches", 1)),
                device=device,
            )
        audit_probe_loss_before = float("nan")
        audit_probe_loss_after = float("nan")
        if action_active:
            audit_probe_loss_before = probe_loss_only(
                template,
                global_vector + raw_aggregate,
                data.audit_probe,
                batch_size=int(probe_cfg.get("audit_batch_size", probe_cfg.get("batch_size", 256))),
                max_batches=int(probe_cfg.get("audit_max_batches", probe_cfg.get("max_batches", 1))),
                device=device,
            )
            audit_probe_loss_after = probe_loss_only(
                template,
                global_vector + aggregate,
                data.audit_probe,
                batch_size=int(probe_cfg.get("audit_batch_size", probe_cfg.get("batch_size", 256))),
                max_batches=int(probe_cfg.get("audit_max_batches", probe_cfg.get("max_batches", 1))),
                device=device,
            )

        trajectory_control_loss_before = float("nan")
        trajectory_control_loss_after = float("nan")
        trajectory_audit_loss_before = float("nan")
        trajectory_audit_loss_after = float("nan")
        response_interval = max(1, int(probe_cfg.get("step_response_interval", 1)))
        if bool(probe_cfg.get("track_step_response", False)) and round_index % response_interval == 0:
            response_batch_size = int(probe_cfg.get("step_response_batch_size", probe_cfg.get("batch_size", 256)))
            response_max_batches = int(probe_cfg.get("step_response_max_batches", probe_cfg.get("max_batches", 1)))
            audit_response_batch_size = int(
                probe_cfg.get("audit_step_response_batch_size", probe_cfg.get("audit_batch_size", response_batch_size))
            )
            audit_response_max_batches = int(
                probe_cfg.get("audit_step_response_max_batches", probe_cfg.get("audit_max_batches", response_max_batches))
            )
            trajectory_control_loss_before = (
                probe_loss
                if np.isfinite(probe_loss)
                else probe_loss_only(
                    template,
                    global_vector,
                    data.control_probe,
                    batch_size=response_batch_size,
                    max_batches=response_max_batches,
                    device=device,
                )
            )
            trajectory_control_loss_after = probe_loss_only(
                template,
                global_vector + raw_aggregate,
                data.control_probe,
                batch_size=response_batch_size,
                max_batches=response_max_batches,
                device=device,
            )
            trajectory_audit_loss_before = probe_loss_only(
                template,
                global_vector,
                data.audit_probe,
                batch_size=audit_response_batch_size,
                max_batches=audit_response_max_batches,
                device=device,
            )
            trajectory_audit_loss_after = probe_loss_only(
                template,
                global_vector + raw_aggregate,
                data.audit_probe,
                batch_size=audit_response_batch_size,
                max_batches=audit_response_max_batches,
                device=device,
            )

        si = 1.0 - drift_ratio
        alignment = cosine(aggregate, transport_direction, eps) if transport_direction is not None else 0.0
        alignment01 = 0.5 * (alignment + 1.0)
        aligned_sync = si * alignment01
        pseudo_sync = si * (1.0 - alignment01)
        transverse_rms = math.sqrt(max(0.0, local_transverse))
        tfle_proxy = (
            float(np.clip(math.log((transverse_rms + eps) / (previous_transverse_rms + eps)), -8.0, 8.0))
            if previous_transverse_rms is not None
            else 0.0
        )
        raw_step_norm = float(torch.linalg.norm(raw_aggregate).item())
        step_norm = float(torch.linalg.norm(aggregate).item())
        directed_step = (
            max(0.0, float(torch.dot(aggregate, direction_unit).item()))
            if direction_unit is not None
            else step_norm
        )
        cumulative_path += step_norm
        next_vector = global_vector + aggregate
        displacement = float(torch.linalg.norm(next_vector - initial_vector).item())
        path_efficiency = displacement / (cumulative_path + eps)

        if transport_direction is None:
            transport_direction = aggregate.clone()
        else:
            direction_alpha = float(observer_cfg.get("direction_ema_alpha", 0.25))
            transport_direction = (1.0 - direction_alpha) * transport_direction + direction_alpha * aggregate
        aggregate_history.append(aggregate.detach().clone())
        local_equal_norm = float(torch.linalg.norm(local_equal_mean).item())
        if local_equal_norm > eps:
            previous_cross_direction = local_equal_mean / (local_equal_norm + eps)
        signed_transport_history.append(raw_parallel)
        aggregate_norm_history.append(raw_step_norm)
        cross_snr_history.append(cross_snr)
        cross_gate_score_history.append(cross_gate_score)
        previous_transverse_rms = transverse_rms
        global_vector = next_vector
        history.append(global_vector.clone())
        total_local_epochs += local_epochs * len(selected)
        total_local_steps += round_steps

        order = RoundOrderParameters(
            round=round_index,
            transverse_rms=transverse_rms,
            drift_ratio=drift_ratio,
            si=si,
            alignment=alignment,
            aligned_sync=aligned_sync,
            pseudo_sync=pseudo_sync,
            tfle_proxy=tfle_proxy,
            directed_step=directed_step,
            signed_directed_step=(
                float(torch.dot(aggregate, direction_unit).item())
                if direction_unit is not None
                else step_norm
            ),
            path_efficiency=path_efficiency,
        )
        observer_output = policy.observe(order)
        if (
            observer_output.pseudo_trigger
            and policy.action_start_round is not None
            and frozen_correction_magnitude is None
        ):
            if transport_direction is not None and float(torch.linalg.norm(transport_direction).item()) > eps:
                window = int(observer_cfg.get("restoration_history_window", 20))
                recent_norms = np.asarray(
                    aggregate_norm_history[-max(1, window) :], dtype=float
                )
                reference_norm = float(np.median(recent_norms)) if len(recent_norms) else raw_step_norm
                frozen_correction_magnitude = float(params.target_transport_fraction) * reference_norm
                frozen_correction_cap = float(
                    config["gate"].get("maximum_correction_scale", 1.0)
                ) * reference_norm
                trigger_cross_ok = bool(
                    cross_signal > float(config["gate"].get("cross_signal_min", 0.0))
                    and np.isfinite(cross_gate_score)
                    and cross_gate_score >= cross_gate_threshold
                )
                task_gate_source = str(
                    config["gate"].get("task_alignment_source", "post_raw_local")
                )
                trigger_task_alignment = select_task_gate_alignment(
                    source=task_gate_source,
                    local_consensus_alignment=probe_local_alignment,
                    received_current_alignment=probe_received_alignment,
                    pre_action_received_alignment=probe_received_alignment,
                )
                trigger_task_ok = bool(
                    np.isfinite(trigger_task_alignment)
                    and trigger_task_alignment
                    >= float(config["gate"].get("task_alignment_min", 0.10))
                )
                policy.set_gate(
                    accepted=params.method != "pseudo_sham",
                    reason=("online_gate_scheduled" if params.method != "pseudo_sham" else "sham"),
                    cross_accepted=trigger_cross_ok,
                    task_accepted=trigger_task_ok,
                    cross_signal=cross_signal,
                    cross_snr=cross_snr,
                    task_alignment=trigger_task_alignment,
                )
            else:
                policy.set_gate(
                    accepted=False,
                    reason="zero_candidate_direction",
                    cross_accepted=False,
                    task_accepted=False,
                    cross_signal=cross_signal,
                    cross_snr=cross_snr,
                    task_alignment=probe_local_alignment,
                )

        eval_interval = max(1, int(eval_cfg["interval"]))
        if round_index % eval_interval == 0 or round_index == params.rounds - 1:
            last_val_loss, last_val_acc = evaluate(
                template,
                global_vector,
                data.validation,
                batch_size=int(eval_cfg["batch_size"]),
                max_batches=(None if eval_cfg.get("max_validation_batches") is None else int(eval_cfg["max_validation_batches"])),
                device=device,
            )
            if last_val_acc > best_val_acc:
                best_val_acc = last_val_acc
                best_val_round = round_index
                best_vector = global_vector.clone()

        trace.append({
            "round": round_index,
            "method": params.method,
            "operator": operator,
            "scenario": params.scenario,
            "seed": params.seed,
            "target_transport_fraction": params.target_transport_fraction,
            "dirichlet_alpha": params.dirichlet_alpha,
            "client_fraction": params.client_fraction,
            "max_delay": params.delay,
            "mean_delay": float(np.mean(delays)),
            "selected_clients": len(selected),
            "selected_client_ids": ";".join(str(int(value)) for value in selected),
            "selected_client_delays": ";".join(str(int(value)) for value in delays),
            "partition_hash": partition_hash,
            "selection_hash": selection_hash,
            "schedule_hash": schedule_hash,
            "learning_rate": round_lr,
            "local_epochs": local_epochs,
            "action_active": int(action_active),
            "action_reason": policy.action_reason,
            "action_start_round": policy.action_start_round if policy.action_start_round is not None else -1,
            "random_readiness_age": policy.random_age,
            "local_steps": round_steps,
            "update_energy": received_energy,
            "transverse_energy": received_transverse,
            "received_update_energy": received_energy,
            "received_transverse_energy": received_transverse,
            "received_drift_ratio": received_drift_ratio,
            "operator_received_update_energy": operator_received_energy,
            "operator_received_transverse_energy": operator_received_transverse,
            "operator_received_drift_ratio": operator_received_drift_ratio,
            "local_update_energy": local_energy,
            "local_transverse_energy": local_transverse,
            "local_transverse_rms": transverse_rms,
            "local_drift_ratio": drift_ratio,
            "staleness_energy": staleness_energy,
            "drift_ratio": drift_ratio,
            "si": si,
            "direction_alignment": alignment,
            "aligned_sync": aligned_sync,
            "pseudo_sync": pseudo_sync,
            "tfle_proxy": tfle_proxy,
            "innovation_mean_norm": float(torch.linalg.norm(local_mean).item()),
            "message_mean_norm": float(torch.linalg.norm(received_mean).item()),
            "stale_mean_norm": float(torch.linalg.norm(received_mean - local_mean).item()),
            "operator_step_norm": raw_step_norm,
            "received_mean_norm": float(torch.linalg.norm(received_mean).item()),
            "raw_step_norm": raw_step_norm,
            "step_norm": step_norm,
            "raw_parallel_transport": raw_parallel,
            "signed_directed_step": raw_parallel,
            "applied_signed_directed_step": order.signed_directed_step,
            "transport_compensation_gain": transport_gain,
            "transport_compensation_target": 0.0,
            "restoration_dose": policy.restoration_dose,
            "restoration_applied": int(restoration_applied),
            "restoration_target_full": frozen_correction_magnitude if frozen_correction_magnitude is not None else 0.0,
            "restoration_correction_cap": frozen_correction_cap if frozen_correction_cap is not None else 0.0,
            "raw_restore_projection": raw_restore_projection,
            "applied_restore_projection": applied_restore_projection,
            "transport_deficit": transport_deficit,
            "requested_correction_norm": requested_correction_norm,
            "correction_capped": int(correction_capped),
            "transport_target_met": int(
                frozen_correction_magnitude is not None
                and applied_restore_projection + eps >= frozen_correction_magnitude
            ),
            "joint_transport_alignment": joint_transport_alignment,
            "joint_task_alignment": joint_task_alignment,
            "task_gate_mode": str(config["gate"].get("task_gate_mode", "point_alignment")),
            "task_alignment_mean": task_alignment_mean,
            "task_alignment_std": task_alignment_std,
            "task_alignment_lcb": task_alignment_lcb_value,
            "task_alignment_panel_count": task_alignment_panel_count,
            "task_gate_score": task_gate_score,
            "cross_dose_score": cross_dose_score,
            "cross_dose_factor": cross_dose_factor,
            "cross_dose_source": cross_dose_source,
            "task_gate_alignment_source": str(
                config["gate"].get("task_alignment_source", "post_raw_local")
            ),
            "restoration_enabled": int(action_active and online_gate_accepted),
            "gate_accepted": int(online_gate_accepted),
            "logical_gate_accepted": int(logical_gate_accepted),
            "gate_reason": online_gate_reason,
            "cross_gate_accepted": int(online_cross_condition),
            "task_gate_accepted": int(online_task_condition),
            "safe_gate_accepted": int(
                params.method in SAFE_STEP_METHODS
                and safe_step_scale > 0.0
            ),
            "trigger_cross_signal": policy.trigger_cross_signal,
            "trigger_cross_snr": policy.trigger_cross_snr,
            "trigger_task_alignment": policy.trigger_task_alignment,
            "attempted_correction_norm": attempted_correction_norm,
            "accepted_correction_norm": accepted_correction_norm,
            "safe_step_scale": safe_step_scale,
            "safe_backtracks": safe_backtracks,
            "safe_probe_loss_before": safe_probe_loss_before,
            "safe_probe_loss_after": safe_probe_loss_after,
            "safe_directional_derivative": safe_directional_derivative,
            "safe_step_reason": safe_step_reason,
            "control_probe_loss_before": safe_probe_loss_before,
            "control_probe_loss_after": safe_probe_loss_after,
            "control_probe_loss_delta": (
                safe_probe_loss_after - safe_probe_loss_before
                if np.isfinite(safe_probe_loss_before) and np.isfinite(safe_probe_loss_after)
                else float("nan")
            ),
            "audit_probe_loss_before": audit_probe_loss_before,
            "audit_probe_loss_after": audit_probe_loss_after,
            "audit_probe_loss_delta": (
                audit_probe_loss_after - audit_probe_loss_before
                if np.isfinite(audit_probe_loss_before) and np.isfinite(audit_probe_loss_after)
                else float("nan")
            ),
            "trajectory_control_probe_loss_before": trajectory_control_loss_before,
            "trajectory_control_probe_loss_after": trajectory_control_loss_after,
            "trajectory_control_probe_loss_delta": (
                trajectory_control_loss_after - trajectory_control_loss_before
                if np.isfinite(trajectory_control_loss_before) and np.isfinite(trajectory_control_loss_after)
                else float("nan")
            ),
            "trajectory_audit_probe_loss_before": trajectory_audit_loss_before,
            "trajectory_audit_probe_loss_after": trajectory_audit_loss_after,
            "trajectory_audit_probe_loss_delta": (
                trajectory_audit_loss_after - trajectory_audit_loss_before
                if np.isfinite(trajectory_audit_loss_before) and np.isfinite(trajectory_audit_loss_after)
                else float("nan")
            ),
            "cross_panel_size": panel_size,
            "cross_signal": cross_signal,
            "cross_noise": cross_noise,
            "cross_snr": cross_snr,
            "cross_snr_rank": cross_snr_rank,
            "cross_gate_mode": cross_gate_mode,
            "cross_rank_window": rank_window,
            "cross_gate_score": cross_gate_score,
            "cross_gate_threshold": cross_gate_threshold,
            "cross_cosine": cross_cosine,
            "temporal_reliability": temporal_reliability,
            "temporal_instant_cosine": temporal_instant_cosine,
            "lagged_local_projection": lagged_local_projection,
            "lagged_received_projection": lagged_received_projection,
            "probe_loss": probe_loss,
            "probe_gradient_norm": probe_gradient_norm,
            "probe_local_alignment": probe_local_alignment,
            "probe_innovation_alignment": probe_weighted_local_alignment,
            "probe_weighted_local_alignment": probe_weighted_local_alignment,
            "probe_message_alignment": probe_message_alignment,
            "probe_operator_alignment": probe_received_alignment,
            "probe_received_alignment": probe_received_alignment,
            "probe_ema_alignment": probe_ema_alignment,
            "directed_step": directed_step,
            "path_efficiency": path_efficiency,
            "readiness_score": observer_output.readiness_score,
            "readiness_transverse_rank": observer_output.readiness_transverse_rank,
            "readiness_pseudo_rank": observer_output.readiness_pseudo_rank,
            "readiness_transport_deficit_rank": observer_output.readiness_transport_deficit_rank,
            "readiness_trigger": int(observer_output.readiness_trigger),
            "readiness_age": observer_output.readiness_age,
            "packet_score": observer_output.packet_score,
            "packet_rank": observer_output.packet_rank,
            "packet_partial_recoherence": observer_output.partial_recoherence,
            "packet_drift_collapse": observer_output.drift_collapse,
            "packet_critical_stability": observer_output.critical_stability,
            "packet_directed_transport": observer_output.directed_transport,
            "packet_trigger": int(observer_output.packet_trigger),
            "packet_candidate": int(observer_output.packet_candidate),
            "packet_hits_in_window": observer_output.packet_hits_in_window,
            "structural_packet_score": observer_output.structural_score,
            "structural_packet_rank": observer_output.structural_rank,
            "signed_transport_mean": observer_output.signed_transport_mean,
            "signed_transport_balance": observer_output.signed_transport_balance,
            "productive_candidate": int(observer_output.productive_candidate),
            "pseudo_candidate": int(observer_output.pseudo_candidate),
            "productive_trigger": int(observer_output.productive_trigger),
            "pseudo_trigger": int(observer_output.pseudo_trigger),
            "packet_event_type": observer_output.event_type,
            "validation_loss": last_val_loss,
            "validation_accuracy": last_val_acc,
        })

    test_loss_final, test_acc_final = evaluate(
        template,
        global_vector,
        data.test,
        batch_size=int(eval_cfg["batch_size"]),
        max_batches=(None if eval_cfg.get("max_test_batches") is None else int(eval_cfg["max_test_batches"])),
        device=device,
    )
    test_loss_valbest, test_acc_valbest = evaluate(
        template,
        best_vector,
        data.test,
        batch_size=int(eval_cfg["batch_size"]),
        max_batches=(None if eval_cfg.get("max_test_batches") is None else int(eval_cfg["max_test_batches"])),
        device=device,
    )

    def mean_field(name: str) -> float:
        values = np.asarray([row[name] for row in trace], dtype=float)
        finite = values[np.isfinite(values)]
        return float(finite.mean()) if finite.size else float("nan")

    def action_mean_field(name: str) -> float:
        values = np.asarray(
            [row[name] for row in trace if row["action_active"]],
            dtype=float,
        )
        finite = values[np.isfinite(values)]
        return float(finite.mean()) if finite.size else float("nan")

    summary = {
        "dataset": dataset_name,
        "model": "resnet20_gn",
        "resnet_size": 20,
        "model_width": int(train_cfg.get("width", 16)),
        "method": params.method,
        "operator": operator,
        "operator_explicit": int(params.operator_explicit),
        "fedprox_mu": proximal_mu,
        "server_learning_rate": (
            float(server_optimizer_cfg.get("server_lr", 0.01)) if operator == "fedadam" else 1.0
        ),
        "server_beta1": (
            float(server_optimizer_cfg.get("beta1", 0.9)) if operator == "fedadam" else 0.0
        ),
        "server_beta2": (
            float(server_optimizer_cfg.get("beta2", 0.99)) if operator == "fedadam" else 0.0
        ),
        "server_tau": (
            float(server_optimizer_cfg.get("tau", 1e-3)) if operator == "fedadam" else 0.0
        ),
        "scenario": params.scenario,
        "seed": params.seed,
        "target_transport_fraction": params.target_transport_fraction,
        "dirichlet_alpha": params.dirichlet_alpha,
        "client_fraction": params.client_fraction,
        "max_delay": params.delay,
        "rounds": params.rounds,
        "base_local_epochs": params.local_epochs,
        "reduced_local_epochs": int(observer_cfg["reduced_local_epochs"]),
        "mean_local_epochs": mean_field("local_epochs"),
        "total_local_epochs": total_local_epochs,
        "total_local_steps": total_local_steps,
        "action_triggered": int(policy.action_start_round is not None),
        "action_reason": policy.action_reason,
        "action_start_round": policy.action_start_round if policy.action_start_round is not None else -1,
        "action_rounds": int(sum(row["action_active"] for row in trace)),
        "readiness_round": policy.observer.readiness_round if policy.observer.readiness_round is not None else -1,
        "monitoring_start_round": policy.observer.monitoring_start_round,
        "packet_triggered": int(policy.observer.packet_triggered),
        "productive_triggered": int(policy.observer.productive_triggered),
        "productive_trigger_round": int(policy.observer.productive_trigger_round),
        "pseudo_triggered": int(policy.observer.pseudo_triggered),
        "pseudo_trigger_round": int(policy.observer.pseudo_trigger_round),
        "late_pseudo_trigger_round": int(policy.late_pseudo_trigger_round),
        "restoration_dose": policy.restoration_dose,
        "restoration_target_full": frozen_correction_magnitude if frozen_correction_magnitude is not None else 0.0,
        "restoration_correction_cap": frozen_correction_cap if frozen_correction_cap is not None else 0.0,
        "restoration_applied_rounds": int(sum(row["restoration_applied"] for row in trace)),
        "restoration_enabled_rounds": int(sum(row["restoration_enabled"] for row in trace)),
        "gate_accepted": int(any(row["gate_accepted"] for row in trace)),
        "gate_reason": "online_per_round",
        "logical_gate_accepted_rounds": int(sum(
            row["logical_gate_accepted"] for row in trace if row["action_active"]
        )),
        "cross_gate_accepted": int(any(row["cross_gate_accepted"] for row in trace if row["action_active"])),
        "task_gate_accepted": int(any(row["task_gate_accepted"] for row in trace if row["action_active"])),
        "safe_gate_accepted": int(any(row["safe_gate_accepted"] for row in trace if row["action_active"])),
        "cross_gate_accepted_rounds": int(sum(row["cross_gate_accepted"] for row in trace if row["action_active"])),
        "task_gate_accepted_rounds": int(sum(row["task_gate_accepted"] for row in trace if row["action_active"])),
        "transport_target_met_rounds": int(sum(row["transport_target_met"] for row in trace if row["action_active"])),
        "correction_capped_rounds": int(sum(row["correction_capped"] for row in trace if row["action_active"])),
        "trigger_cross_signal": policy.trigger_cross_signal,
        "trigger_cross_snr": policy.trigger_cross_snr,
        "trigger_task_alignment": policy.trigger_task_alignment,
        "total_action_magnitude": total_action_magnitude,
        "safe_step_accepted_rounds": int(sum(
            params.method in SAFE_STEP_METHODS
            and row["action_active"]
            and row["safe_step_scale"] > 0.0
            for row in trace
        )),
        "safe_step_rejected_rounds": int(sum(
            params.method in SAFE_STEP_METHODS
            and row["safe_step_reason"] in {"non_descent_direction", "armijo_rejected"}
            for row in trace
        )),
        "control_probe_examples": len(data.control_probe),
        "audit_probe_examples": len(data.audit_probe),
        "client_train_examples": int(sum(len(indices) for indices in partitions)),
        "validation_examples": len(data.validation),
        "cross_signal_mean": mean_field("cross_signal"),
        "cross_noise_mean": mean_field("cross_noise"),
        "cross_snr_mean": mean_field("cross_snr"),
        "cross_snr_rank_mean": mean_field("cross_snr_rank"),
        "cross_gate_mode": str(config["gate"].get("cross_gate_mode", "absolute")),
        "cross_rank_window": int(config["gate"].get("cross_rank_window", 0)),
        "cross_gate_score_mean": mean_field("cross_gate_score"),
        "task_gate_mode": str(config["gate"].get("task_gate_mode", "point_alignment")),
        "task_alignment_source": str(config["gate"].get("task_alignment_source", "post_raw_local")),
        "task_alignment_threshold": float(config["gate"].get("task_alignment_min", 0.10)),
        "task_panel_count": int(config["gate"].get("task_panel_count", 1)),
        "task_confidence_z": float(config["gate"].get("task_confidence_z", 0.0)),
        "task_alignment_mean_action": action_mean_field("task_alignment_mean"),
        "task_alignment_std_action": action_mean_field("task_alignment_std"),
        "task_alignment_lcb_action": action_mean_field("task_alignment_lcb"),
        "task_gate_score_action": action_mean_field("task_gate_score"),
        "cross_dose_score_action": action_mean_field("cross_dose_score"),
        "cross_dose_factor_action": action_mean_field("cross_dose_factor"),
        "safe_step_backtracked_rounds": int(sum(
            params.method in SAFE_STEP_METHODS
            and row["action_active"]
            and row["safe_backtracks"] > 0
            for row in trace
        )),
        "cross_cosine_mean": mean_field("cross_cosine"),
        "temporal_reliability_mean": mean_field("temporal_reliability"),
        "probe_local_alignment_mean": mean_field("probe_local_alignment"),
        "probe_received_alignment_mean": mean_field("probe_received_alignment"),
        "probe_ema_alignment_mean": mean_field("probe_ema_alignment"),
        "trajectory_control_probe_loss_delta_mean": mean_field("trajectory_control_probe_loss_delta"),
        "trajectory_audit_probe_loss_delta_mean": mean_field("trajectory_audit_probe_loss_delta"),
        "validation_accuracy_final": last_val_acc,
        "validation_accuracy_best": best_val_acc,
        "validation_best_round": best_val_round,
        "test_loss_final": test_loss_final,
        "test_accuracy_final": test_acc_final,
        "test_loss_valbest": test_loss_valbest,
        "test_accuracy_valbest": test_acc_valbest,
        "drift_ratio_mean": mean_field("drift_ratio"),
        "local_transverse_energy_mean": mean_field("local_transverse_energy"),
        "received_drift_ratio_mean": mean_field("received_drift_ratio"),
        "received_transverse_energy_mean": mean_field("received_transverse_energy"),
        "operator_received_drift_ratio_mean": mean_field("operator_received_drift_ratio"),
        "operator_received_transverse_energy_mean": mean_field("operator_received_transverse_energy"),
        "staleness_energy_mean": mean_field("staleness_energy"),
        "si_mean": mean_field("si"),
        "aligned_sync_mean": mean_field("aligned_sync"),
        "pseudo_sync_mean": mean_field("pseudo_sync"),
        "tfle_proxy_mean": mean_field("tfle_proxy"),
        "path_efficiency_final": float(trace[-1]["path_efficiency"]),
        "transport_compensation_gain_mean": mean_field("transport_compensation_gain"),
    }
    checkpoints = {"final": global_vector, "validation_best": best_vector}
    return summary, trace, checkpoints
