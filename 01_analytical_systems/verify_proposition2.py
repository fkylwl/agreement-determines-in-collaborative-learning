#!/usr/bin/env python3
from __future__ import annotations

import json

import numpy as np


def main() -> None:
    weights = np.asarray([0.5, 0.5])
    hessians = np.asarray([0.8, 1.2])
    centers = np.asarray([0.0, 0.0])
    learning_rate = 1.4
    server_mixing = 0.5
    delay = 1
    error_minus_1 = -5.0
    error_0 = -5.0

    mean_hessian = float(np.sum(weights * hessians))
    optimum = float(np.sum(weights * hessians * centers) / mean_hessian)
    curvature_variance = float(np.sum(weights * (hessians - mean_hessian) ** 2))
    multiplier = 1.0 - learning_rate * mean_hessian

    error_1 = (1.0 - server_mixing) * error_0 + server_mixing * multiplier * error_minus_1
    error_2 = (1.0 - server_mixing) * error_1 + server_mixing * multiplier * error_0

    local_innovations_round_1 = -learning_rate * hessians * (
        error_0 + optimum - centers
    )
    local_innovations_round_2 = -learning_rate * hessians * (
        error_1 + optimum - centers
    )
    mean_round_1 = float(np.sum(weights * local_innovations_round_1))
    mean_round_2 = float(np.sum(weights * local_innovations_round_2))
    transverse_round_1 = float(
        np.sum(weights * (local_innovations_round_1 - mean_round_1) ** 2)
    )
    transverse_round_2 = float(
        np.sum(weights * (local_innovations_round_2 - mean_round_2) ** 2)
    )
    formula_round_1 = learning_rate**2 * curvature_variance * error_0**2
    formula_round_2 = learning_rate**2 * curvature_variance * error_1**2

    received_average = multiplier * error_1 - error_2
    descent_direction = -np.sign(mean_hessian * error_2)
    signed_transport = float(received_average * descent_direction)
    roots = np.roots([1.0, -(1.0 - server_mixing), -server_mixing * multiplier])
    spectral_radius = float(np.max(np.abs(roots)))

    result = {
        "parameters": {
            "weights": weights.tolist(),
            "hessians": hessians.tolist(),
            "centers": centers.tolist(),
            "learning_rate": learning_rate,
            "server_mixing": server_mixing,
            "delay": delay,
            "initial_history": {
                "e_minus_1": error_minus_1,
                "e_0": error_0,
            },
            "derived_states": {"e_1": error_1, "e_2": error_2},
        },
        "mean_hessian": mean_hessian,
        "curvature_variance_A": curvature_variance,
        "mean_multiplier": multiplier,
        "characteristic_roots": [
            {"real": float(root.real), "imag": float(root.imag)} for root in roots
        ],
        "spectral_radius": spectral_radius,
        "mean_system_stable": spectral_radius < 1.0,
        "transverse_round_1_direct": transverse_round_1,
        "transverse_round_1_formula": formula_round_1,
        "transverse_round_2_direct": transverse_round_2,
        "transverse_round_2_formula": formula_round_2,
        "drift_collapse": transverse_round_2 < transverse_round_1,
        "received_average": received_average,
        "descent_direction": float(descent_direction),
        "signed_transport": signed_transport,
        "pseudo_transition": bool(
            transverse_round_2 < transverse_round_1 and signed_transport < 0.0
        ),
    }
    print(json.dumps(result, indent=2))
    assert spectral_radius < 1.0
    assert abs(transverse_round_1 - formula_round_1) < 1e-12
    assert abs(transverse_round_2 - formula_round_2) < 1e-12
    assert transverse_round_2 < transverse_round_1
    assert signed_transport < 0.0


if __name__ == "__main__":
    main()
