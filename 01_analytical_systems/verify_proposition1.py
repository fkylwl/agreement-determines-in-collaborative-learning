#!/usr/bin/env python3
from __future__ import annotations

import json

import numpy as np


def characteristic_roots(*, gamma: float, local_multiplier: float, delay: int) -> np.ndarray:
    if delay == 0:
        return np.asarray([1.0 - gamma + gamma * local_multiplier], dtype=float)
    coefficients = np.zeros(delay + 2, dtype=float)
    coefficients[0] = 1.0
    coefficients[1] = -(1.0 - gamma)
    coefficients[-1] = -gamma * local_multiplier
    return np.roots(coefficients)


def direct_client_round(
    *,
    delayed_model: np.ndarray,
    current_model: np.ndarray,
    centers: np.ndarray,
    weights: np.ndarray,
    hessian: np.ndarray,
    learning_rate: float,
    local_steps: int,
    server_mixing: float,
) -> tuple[np.ndarray, float]:
    local_map = np.linalg.matrix_power(
        np.eye(hessian.shape[0]) - learning_rate * hessian,
        local_steps,
    )
    endpoints = centers + (delayed_model - centers) @ local_map.T
    innovations = endpoints - delayed_model
    mean_innovation = np.sum(weights[:, None] * innovations, axis=0)
    centered = innovations - mean_innovation
    transverse = float(np.sum(weights[:, None] * centered * centered))
    mean_endpoint = np.sum(weights[:, None] * endpoints, axis=0)
    next_model = (1.0 - server_mixing) * current_model + server_mixing * mean_endpoint
    return next_model, transverse


def main() -> None:
    rng = np.random.default_rng(20260716)
    eigenvalues = np.asarray([0.4, 0.9, 1.6])
    hessian = np.diag(eigenvalues)
    learning_rate = 0.5
    local_steps = 3
    server_mixing = 0.8
    centers = rng.normal(size=(5, len(eigenvalues)))
    weights = rng.uniform(size=len(centers))
    weights /= weights.sum()
    optimum = np.sum(weights[:, None] * centers, axis=0)
    local_map = np.linalg.matrix_power(
        np.eye(len(eigenvalues)) - learning_rate * hessian,
        local_steps,
    )

    root_checks: dict[str, object] = {}
    for delay in [0, 1, 3, 6]:
        radii = []
        for eigenvalue in eigenvalues:
            multiplier = float((1.0 - learning_rate * eigenvalue) ** local_steps)
            roots = characteristic_roots(
                gamma=server_mixing,
                local_multiplier=multiplier,
                delay=delay,
            )
            radii.append(float(np.max(np.abs(roots))))
        root_checks[str(delay)] = {
            "spectral_radii": radii,
            "stable": bool(max(radii) < 1.0),
        }

    delay = 3
    initial = rng.normal(size=len(eigenvalues))
    history = [initial.copy() for _ in range(delay + 1)]
    transverse_values = []
    recurrence_errors = []
    for _ in range(40):
        current = history[-1]
        delayed = history[-1 - delay]
        direct_next, transverse = direct_client_round(
            delayed_model=delayed,
            current_model=current,
            centers=centers,
            weights=weights,
            hessian=hessian,
            learning_rate=learning_rate,
            local_steps=local_steps,
            server_mixing=server_mixing,
        )
        current_error = current - optimum
        delayed_error = delayed - optimum
        recurrence_error = (
            (1.0 - server_mixing) * current_error
            + server_mixing * local_map @ delayed_error
        )
        recurrence_next = optimum + recurrence_error
        recurrence_errors.append(float(np.max(np.abs(direct_next - recurrence_next))))
        transverse_values.append(transverse)
        history.append(direct_next)

    expected_centered = (centers - optimum) @ (np.eye(len(eigenvalues)) - local_map).T
    expected_transverse = float(
        np.sum(weights[:, None] * expected_centered * expected_centered)
    )
    result = {
        "parameters": {
            "eigenvalues": eigenvalues.tolist(),
            "learning_rate": learning_rate,
            "local_steps": local_steps,
            "server_mixing": server_mixing,
        },
        "root_checks": root_checks,
        "max_direct_vs_recurrence_error": max(recurrence_errors),
        "expected_transverse_energy": expected_transverse,
        "transverse_energy_min": min(transverse_values),
        "transverse_energy_max": max(transverse_values),
        "max_transverse_invariance_error": max(
            abs(value - expected_transverse) for value in transverse_values
        ),
        "final_error_norm": float(np.linalg.norm(history[-1] - optimum)),
    }
    print(json.dumps(result, indent=2))
    assert all(item["stable"] for item in root_checks.values())
    assert result["max_direct_vs_recurrence_error"] < 1e-12
    assert result["max_transverse_invariance_error"] < 1e-12
    assert result["final_error_norm"] < np.linalg.norm(initial - optimum)


if __name__ == "__main__":
    main()
