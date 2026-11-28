from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
import math
import random
from typing import Any, Iterator

import numpy as np
import torch


FEATURE_VERSION = 1
INFORMATION_SETS = ("g", "gm", "gmr")


def rng_state() -> dict[str, Any]:
    return {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
    }


def restore_rng(state: dict[str, Any]) -> None:
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"])
    if state["cuda"] is not None:
        torch.cuda.set_rng_state_all(state["cuda"])


@contextmanager
def isolated_rng() -> Iterator[None]:
    state = rng_state()
    try:
        yield
    finally:
        restore_rng(state)


def weighted_geometry(stack: torch.Tensor, weights: torch.Tensor) -> tuple[np.ndarray, torch.Tensor]:
    x = stack.detach().cpu().double()
    a = weights.detach().cpu().double().reshape(-1)
    if x.ndim != 2 or len(a) != len(x) or len(a) < 2:
        raise ValueError("Expected a message matrix and at least two client weights")
    if not torch.isfinite(x).all() or not torch.isfinite(a).all() or torch.any(a <= 0):
        raise ValueError("Messages and positive weights must be finite")
    if not math.isclose(float(a.sum()), 1.0, abs_tol=2e-6):
        raise ValueError("Client weights must sum to one")
    a = a / a.sum()
    mean = torch.sum(a[:, None] * x, dim=0)
    y = x - mean
    z = a.sqrt()[:, None] * y
    singular = np.linalg.svd(z.numpy(), compute_uv=False)
    singular = np.pad(singular, (0, len(a) - len(singular)))
    distances = [
        math.sqrt(float(a[i] * a[j])) * float(torch.linalg.vector_norm(y[i] - y[j]))
        for i in range(len(a)) for j in range(i + 1, len(a))
    ]
    # Each block is 1-Lipschitz; concatenation divided by sqrt(3) is too.
    features = np.r_[float(torch.linalg.vector_norm(z)), singular, distances] / math.sqrt(3)
    return features, mean


def weighted_norm(matrix: torch.Tensor, weights: torch.Tensor) -> float:
    a = weights.detach().cpu().double().reshape(-1)
    a = a / a.sum()
    return float(torch.sqrt(torch.sum(a[:, None] * matrix.detach().cpu().double().square())))


def history_context(
    history: list[list[float]], current: np.ndarray, weights: torch.Tensor,
    delays: list[int], *, window: int, round_index: int, rounds: int,
) -> np.ndarray:
    if window < 1:
        raise ValueError("History window must be positive")
    previous = history[-window:]
    padding = window - len(previous)
    blocks = [[0.0] * len(current)] * padding + previous
    if any(len(block) != len(current) for block in blocks):
        raise ValueError("Geometry dimension changed within a trajectory")
    return np.r_[
        np.asarray(blocks).reshape(-1), [0.0] * padding + [1.0] * len(previous),
        round_index / max(1, rounds - 1), weights.detach().cpu().numpy().reshape(-1), delays,
    ].astype(float)


def mean_features(mean: torch.Tensor, steps: list[torch.Tensor], previous: torch.Tensor | None) -> np.ndarray:
    values = [float(torch.linalg.vector_norm(mean.double()))]
    for step in steps:
        q = step.detach().cpu().double()
        norm = float(torch.linalg.vector_norm(q))
        valid = previous is not None and norm > 1e-12
        p = None if previous is None else previous.detach().cpu().double()
        pn = 0.0 if p is None else float(torch.linalg.vector_norm(p))
        valid = bool(valid and pn > 1e-12)
        cosine = float(torch.dot(q, p) / (norm * pn)) if valid else 0.0
        values.extend([norm, float(np.clip(cosine, -1, 1)), float(valid)])
    return np.asarray(values)


def response_summary(losses_zero: np.ndarray, losses_static: np.ndarray, population: np.ndarray) -> np.ndarray:
    gains = np.asarray(losses_zero) - np.asarray(losses_static)
    if gains.ndim != 2 or gains.shape[1] < 2 or len(gains) != len(population):
        raise ValueError("Response requires two or more paired examples per client")
    p = np.asarray(population, dtype=float).copy()
    if np.any(p <= 0) or not np.isfinite(gains).all():
        raise ValueError("Invalid response losses or population sizes")
    p /= p.sum()
    mean = float(p @ gains.mean(axis=1))
    se = float(np.sqrt(np.sum(p**2 * gains.var(axis=1, ddof=1) / gains.shape[1])))
    return np.asarray([mean, se])


@dataclass(frozen=True)
class InformationObservation:
    geometry: np.ndarray
    context: np.ndarray
    mean: np.ndarray
    response: np.ndarray

    def vector(self, information: str) -> np.ndarray:
        if information not in INFORMATION_SETS:
            raise ValueError(f"Unknown information set: {information}")
        blocks = [self.geometry, self.context]
        if information in {"gm", "gmr"}:
            blocks.append(self.mean)
        if information == "gmr":
            blocks.append(self.response)
        vector = np.concatenate(blocks).astype(float)
        if not np.isfinite(vector).all():
            raise ValueError("Nonfinite online input")
        return vector

    def record(self) -> dict[str, list[float]]:
        return {name: getattr(self, name).tolist() for name in ("geometry", "context", "mean", "response")}

    @classmethod
    def from_record(cls, row: dict[str, Any]) -> InformationObservation:
        # Deliberately ignore every field outside the four online blocks.
        return cls(**{name: np.asarray(row[name], dtype=float) for name in ("geometry", "context", "mean", "response")})


def choose_theta(predicted_gain: float, previous: float, penalty: float) -> float:
    if previous not in {0.0, 0.5} or penalty < 0 or not math.isfinite(predicted_gain):
        raise ValueError("Invalid gain, previous action, or switching penalty")
    scores = {theta: (predicted_gain if theta else 0.0) - penalty * (theta - previous)**2 for theta in (0.0, 0.5)}
    return min(scores, key=lambda theta: (-scores[theta], abs(theta - previous), theta))


def instantaneous_regret(loss_zero: float, loss_static: float, theta: float) -> float:
    if theta not in {0.0, 0.5} or not np.isfinite([loss_zero, loss_static]).all():
        raise ValueError("Invalid candidate loss or action")
    return float((loss_static if theta else loss_zero) - min(loss_zero, loss_static))


def assert_disjoint_partitions(data: Any, train: list[np.ndarray], response: list[np.ndarray]) -> None:
    groups = [np.asarray(v, dtype=int) for pair in zip(train, response, strict=True) for v in pair]
    groups += [np.asarray(getattr(data, name), dtype=int) for name in ("probe_indices", "audit_indices", "validation_indices")]
    flattened = np.concatenate(groups)
    if len(np.unique(flattened)) != len(flattened):
        raise ValueError("Training, response, calibration, audit, or validation indices overlap")
    local = np.concatenate([*train, *response])
    if set(local.tolist()) != set(np.asarray(data.train_indices).tolist()):
        raise ValueError("Client partitions do not cover exactly the allowed training pool")


def decoder_prediction(model: dict[str, Any], geometry: np.ndarray, context: np.ndarray) -> float:
    z = (np.asarray(context) - model["context_mean"]) / np.asarray(model["context_scale"])
    return float(model["target_scale"] * (
        np.dot(model["b"], np.asarray(geometry) / model["geometry_scale"])
        + np.dot(model["c"], z) + model["intercept"]
    ))


def decoder_measurement(model: dict[str, Any], row: dict[str, Any]) -> dict[str, float]:
    m_u, m_r = float(row["audit_m_u"]), float(row["audit_m_r"])
    u = decoder_prediction(model, np.asarray(row["geometry_u"]), np.asarray(row["context"]))
    r = decoder_prediction(model, np.asarray(row["geometry_r"]), np.asarray(row["context"]))
    slope = float(model["target_scale"] * np.linalg.norm(model["b"]) / model["geometry_scale"])
    bound = max(0.0, abs(m_r - m_u) - slope * float(row["transverse_norm"])) / 2
    error = max(abs(u - m_u), abs(r - m_r))
    return {"bound": bound, "error": error, "slope": slope, "prediction_u": u, "prediction_r": r}
