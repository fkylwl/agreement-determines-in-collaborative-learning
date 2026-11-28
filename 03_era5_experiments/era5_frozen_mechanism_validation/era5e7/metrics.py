from __future__ import annotations

import numpy as np
import torch


def cosine(left: torch.Tensor, right: torch.Tensor, eps: float) -> float:
    denominator = float(torch.linalg.norm(left) * torch.linalg.norm(right))
    if denominator <= eps:
        return 0.0
    return float(torch.dot(left, right) / (denominator + eps))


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
    clients = int(updates.shape[0])
    for _ in range(max(1, replicates)):
        index_a = rng.integers(0, clients, size=max(1, panel_size))
        index_b = rng.integers(0, clients, size=max(1, panel_size))
        mean_a = updates[torch.as_tensor(index_a, dtype=torch.long)].mean(dim=0)
        mean_b = updates[torch.as_tensor(index_b, dtype=torch.long)].mean(dim=0)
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
    return (
        signal_mean,
        noise_mean,
        max(0.0, signal_mean) / (noise_mean + eps),
        float(np.mean(cosines)),
    )


def weighted_mean(vectors: torch.Tensor, weights: np.ndarray) -> torch.Tensor:
    tensor = torch.as_tensor(weights, dtype=vectors.dtype).view(-1, 1)
    return torch.sum(tensor * vectors, dim=0)
