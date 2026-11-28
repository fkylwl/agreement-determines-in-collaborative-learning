from __future__ import annotations

import copy
import random
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset


class RegionalGRU(nn.Module):
    def __init__(
        self,
        *,
        input_dim: int,
        output_dim: int,
        hidden_dim: int,
        num_layers: int,
        dropout: float,
    ) -> None:
        super().__init__()
        self.gru = nn.GRU(
            input_size=input_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.head = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, output_dim),
        )

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        outputs, _ = self.gru(inputs)
        return self.head(outputs[:, -1])


def seed_everything(seed: int) -> None:
    bounded = int(seed) % (2**32 - 1)
    random.seed(bounded)
    np.random.seed(bounded)
    torch.manual_seed(bounded)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(bounded)


def configure_determinism(enabled: bool) -> None:
    if torch.backends.cudnn.is_available():
        torch.backends.cudnn.deterministic = enabled
        torch.backends.cudnn.benchmark = not enabled


def make_model(
    *, input_dim: int, output_dim: int, config: dict[str, Any], seed: int, device: torch.device
) -> RegionalGRU:
    seed_everything(seed)
    model = RegionalGRU(
        input_dim=input_dim,
        output_dim=output_dim,
        hidden_dim=int(config["hidden_dim"]),
        num_layers=int(config["num_layers"]),
        dropout=float(config["dropout"]),
    )
    return model.to(device)


def flatten_parameters(model: nn.Module) -> torch.Tensor:
    return torch.nn.utils.parameters_to_vector(model.parameters()).detach().cpu()


def load_vector(model: nn.Module, vector: torch.Tensor) -> None:
    # vector_to_parameters rebinds parameter storage to slices of its input.
    # Clone explicitly so local optimization cannot mutate a saved checkpoint.
    independent = vector.detach().to(next(model.parameters()).device).clone()
    torch.nn.utils.vector_to_parameters(independent, model.parameters())


def _compact_recurrent_weights(model: nn.Module) -> None:
    for module in model.modules():
        if isinstance(module, nn.RNNBase):
            module.flatten_parameters()


def train_local(
    template: nn.Module,
    start_vector: torch.Tensor,
    dataset: Dataset[Any],
    *,
    epochs: int,
    learning_rate: float,
    batch_size: int,
    max_batches_per_epoch: int,
    momentum: float,
    weight_decay: float,
    device: torch.device,
    seed: int,
) -> tuple[torch.Tensor, int, int]:
    seed_everything(seed)
    if hasattr(dataset, "set_sampling_seed"):
        dataset.set_sampling_seed(seed)
    model = copy.deepcopy(template).to(device)
    load_vector(model, start_vector)
    _compact_recurrent_weights(model)
    model.train()
    optimizer = torch.optim.SGD(
        model.parameters(),
        lr=learning_rate,
        momentum=momentum,
        weight_decay=weight_decay,
    )
    generator = torch.Generator().manual_seed(int(seed) % (2**63 - 1))
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=0,
        generator=generator,
        pin_memory=device.type == "cuda",
    )
    criterion = nn.MSELoss()
    steps = 0
    examples = 0
    for _ in range(epochs):
        for batch_index, (inputs, targets, _raw_targets) in enumerate(loader):
            if batch_index >= max_batches_per_epoch:
                break
            inputs = inputs.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(inputs), targets)
            loss.backward()
            optimizer.step()
            steps += 1
            examples += int(inputs.shape[0])
    return flatten_parameters(model), steps, examples


def _fixed_loaders(
    datasets: list[Dataset[Any]],
    batch_size: int,
    device: torch.device,
    sampling_seed: int | None = None,
) -> list[DataLoader[Any]]:
    loaders: list[DataLoader[Any]] = []
    for index, dataset in enumerate(datasets):
        generator = None
        if sampling_seed is not None:
            generator = torch.Generator()
            generator.manual_seed(int(sampling_seed) + index * 104729)
        loaders.append(
            DataLoader(
                dataset,
                batch_size=batch_size,
                shuffle=sampling_seed is not None,
                generator=generator,
                num_workers=0,
                pin_memory=device.type == "cuda",
            )
        )
    return loaders


def probe_loss_and_gradient(
    template: nn.Module,
    vector: torch.Tensor,
    datasets: list[Dataset[Any]],
    *,
    batch_size: int,
    max_batches_per_client: int,
    device: torch.device,
    sampling_seed: int | None = None,
) -> tuple[float, torch.Tensor]:
    model = copy.deepcopy(template).to(device)
    load_vector(model, vector)
    # cuDNN requires training mode for RNN backward. Disabling the copied
    # GRU's internal dropout preserves a deterministic probe gradient.
    for module in model.modules():
        if isinstance(module, nn.RNNBase):
            module.dropout = 0.0
    _compact_recurrent_weights(model)
    model.train()
    criterion = nn.MSELoss(reduction="sum")
    model.zero_grad(set_to_none=True)
    loss_sum = 0.0
    elements = 0
    for loader in _fixed_loaders(
        datasets, batch_size, device, sampling_seed=sampling_seed
    ):
        for batch_index, (inputs, targets, _raw_targets) in enumerate(loader):
            if batch_index >= max_batches_per_client:
                break
            inputs = inputs.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)
            loss = criterion(model(inputs), targets)
            loss.backward()
            loss_sum += float(loss.item())
            elements += int(targets.numel())
    gradient = torch.cat(
        [
            parameter.grad.detach().reshape(-1).cpu()
            if parameter.grad is not None
            else torch.zeros_like(parameter.detach().reshape(-1).cpu())
            for parameter in model.parameters()
        ]
    )
    gradient /= max(1, elements)
    return loss_sum / max(1, elements), gradient


@torch.no_grad()
def normalized_mse(
    template: nn.Module,
    vector: torch.Tensor,
    datasets: list[Dataset[Any]],
    *,
    batch_size: int,
    max_batches_per_client: int,
    device: torch.device,
) -> float:
    model = copy.deepcopy(template).to(device)
    load_vector(model, vector)
    _compact_recurrent_weights(model)
    model.eval()
    criterion = nn.MSELoss(reduction="sum")
    loss_sum = 0.0
    elements = 0
    for loader in _fixed_loaders(datasets, batch_size, device):
        for batch_index, (inputs, targets, _raw_targets) in enumerate(loader):
            if batch_index >= max_batches_per_client:
                break
            inputs = inputs.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)
            loss_sum += float(criterion(model(inputs), targets).item())
            elements += int(targets.numel())
    return loss_sum / max(1, elements)


@torch.no_grad()
def raw_metrics(
    template: nn.Module,
    vector: torch.Tensor,
    datasets: list[Dataset[Any]],
    *,
    target_mean: np.ndarray,
    target_std: np.ndarray,
    batch_size: int,
    max_batches_per_client: int,
    device: torch.device,
) -> dict[str, float]:
    model = copy.deepcopy(template).to(device)
    load_vector(model, vector)
    _compact_recurrent_weights(model)
    model.eval()
    mean = torch.as_tensor(target_mean, dtype=torch.float32, device=device)
    std = torch.as_tensor(target_std, dtype=torch.float32, device=device)
    squared = 0.0
    absolute = 0.0
    normalized_squared = 0.0
    elements = 0
    for loader in _fixed_loaders(datasets, batch_size, device):
        for batch_index, (inputs, targets, raw_targets) in enumerate(loader):
            if batch_index >= max_batches_per_client:
                break
            inputs = inputs.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)
            raw_targets = raw_targets.to(device, non_blocking=True)
            predictions = model(inputs)
            raw_predictions = predictions * std + mean
            difference = raw_predictions - raw_targets
            squared += float(torch.sum(difference * difference).item())
            absolute += float(torch.sum(torch.abs(difference)).item())
            normalized_squared += float(torch.sum((predictions - targets) ** 2).item())
            elements += int(targets.numel())
    return {
        "mse": normalized_squared / max(1, elements),
        "rmse": float(np.sqrt(squared / max(1, elements))),
        "mae": absolute / max(1, elements),
        "elements": float(elements),
    }
