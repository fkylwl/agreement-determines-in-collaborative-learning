from __future__ import annotations

import numpy as np


def lorenz96_rhs(state: np.ndarray, forcing: float) -> np.ndarray:
    """Lorenz-96 tendency for one state or a batch of row-stacked states."""
    state = np.asarray(state, dtype=np.float64)
    return (
        (np.roll(state, -1, axis=-1) - np.roll(state, 2, axis=-1))
        * np.roll(state, 1, axis=-1)
        - state
        + float(forcing)
    )


def rk4_step(state: np.ndarray, *, dt: float, forcing: float) -> np.ndarray:
    state = np.asarray(state, dtype=np.float64)
    k1 = lorenz96_rhs(state, forcing)
    k2 = lorenz96_rhs(state + 0.5 * dt * k1, forcing)
    k3 = lorenz96_rhs(state + 0.5 * dt * k2, forcing)
    k4 = lorenz96_rhs(state + dt * k3, forcing)
    return state + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)


def integrate_steps(
    state: np.ndarray,
    *,
    steps: int,
    dt: float,
    forcing: float,
) -> np.ndarray:
    result = np.asarray(state, dtype=np.float64).copy()
    for _ in range(int(steps)):
        result = rk4_step(result, dt=float(dt), forcing=float(forcing))
    return result


def observation_indices(dimension: int, kind: str) -> np.ndarray:
    if kind == "dense_obs":
        return np.arange(int(dimension), dtype=np.int64)
    if kind == "sparse_obs":
        return np.arange(0, int(dimension), 2, dtype=np.int64)
    raise ValueError(f"Unknown observation scenario: {kind}")


def observation_matrix(dimension: int, kind: str) -> tuple[np.ndarray, np.ndarray]:
    indices = observation_indices(dimension, kind)
    matrix = np.zeros((len(indices), int(dimension)), dtype=np.float64)
    matrix[np.arange(len(indices)), indices] = 1.0
    return matrix, indices


def normalized_rmse(mean_state: np.ndarray, truth: np.ndarray, scale: float) -> float:
    error = np.asarray(mean_state, dtype=np.float64) - np.asarray(truth, dtype=np.float64)
    return float(np.sqrt(np.mean(error * error)) / max(float(scale), 1.0e-12))
