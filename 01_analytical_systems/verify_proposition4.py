#!/usr/bin/env python3
from __future__ import annotations

import itertools
import json

import numpy as np


def ratio_estimate(values: np.ndarray, sizes: np.ndarray, indices: tuple[int, ...]) -> np.ndarray:
    selected = np.asarray(indices)
    selected_sizes = sizes[selected]
    return np.sum(selected_sizes[:, None] * values[selected], axis=0) / selected_sizes.sum()


def enumerate_ratio(values: np.ndarray, sizes: np.ndarray, sample_size: int) -> np.ndarray:
    return np.asarray([
        ratio_estimate(values, sizes, indices)
        for indices in itertools.combinations(range(len(values)), sample_size)
    ])


def weighted_target(values: np.ndarray, sizes: np.ndarray) -> np.ndarray:
    return np.sum(sizes[:, None] * values, axis=0) / sizes.sum()


def exact_bias_expansion(
    values: np.ndarray,
    sizes: np.ndarray,
    sample_size: int,
) -> dict[str, np.ndarray]:
    client_count = len(values)
    target = weighted_target(values, sizes)
    mean_size = float(sizes.mean())
    subsets = list(itertools.combinations(range(client_count), sample_size))
    a_values = sizes[:, None] * (values - target)
    b_values = sizes - mean_size
    a_samples = np.asarray([a_values[np.asarray(indices)].mean(axis=0) for indices in subsets])
    b_samples = np.asarray([b_values[np.asarray(indices)].mean() for indices in subsets])
    estimates = enumerate_ratio(values, sizes, sample_size)
    exact_bias = estimates.mean(axis=0) - target
    leading = -np.mean(a_samples * b_samples[:, None], axis=0) / mean_size**2
    remainder = np.mean(
        a_samples
        * (b_samples**2 / (mean_size**2 * (mean_size + b_samples)))[:, None],
        axis=0,
    )
    kappa = (client_count - sample_size) / (sample_size * (client_count - 1))
    omega = np.mean(
        sizes[:, None] * (sizes - mean_size)[:, None] * (values - target),
        axis=0,
    )
    theoretical_leading = -kappa * omega / mean_size**2
    return {
        "target": target,
        "estimate_mean": estimates.mean(axis=0),
        "exact_bias": exact_bias,
        "leading": leading,
        "theoretical_leading": theoretical_leading,
        "remainder": remainder,
    }


def weighted_transverse(values: np.ndarray, weights: np.ndarray) -> tuple[float, float]:
    normalized = weights / weights.sum()
    mean = np.sum(normalized[:, None] * values, axis=0)
    transverse = float(np.sum(normalized[:, None] * (values - mean) ** 2))
    total = float(np.sum(normalized[:, None] * values**2))
    return transverse, total


def main() -> None:
    rng = np.random.default_rng(20260716)
    client_count = 6
    sample_size = 3
    sizes = np.asarray([2.0, 3.0, 5.0, 8.0, 13.0, 21.0])
    local = rng.normal(size=(client_count, 3))
    stale = rng.normal(scale=0.4, size=(client_count, 3))
    received = local + stale

    local_expansion = exact_bias_expansion(local, sizes, sample_size)
    stale_expansion = exact_bias_expansion(stale, sizes, sample_size)
    received_expansion = exact_bias_expansion(received, sizes, sample_size)
    local_target = weighted_target(local, sizes)
    stale_target = weighted_target(stale, sizes)
    received_estimates = enumerate_ratio(received, sizes, sample_size)
    exact_received_minus_local = received_estimates.mean(axis=0) - local_target
    decomposed = (
        stale_target
        + local_expansion["exact_bias"]
        + stale_expansion["exact_bias"]
    )

    ratio_example_sizes = np.asarray([1.0, 1.0, 10.0])
    ratio_example_values = np.asarray([[1.0], [1.0], [-1.0]])
    ratio_example_estimates = enumerate_ratio(ratio_example_values, ratio_example_sizes, 2)
    ratio_example_target = weighted_target(ratio_example_values, ratio_example_sizes)

    masking_local = np.asarray([
        [-1.0, 0.2],
        [0.0, -0.2],
        [1.0, 0.2],
        [2.0, -0.2],
    ])
    masking_weights = np.ones(4)
    common_stale = np.asarray([3.0, 0.0])
    masking_received = masking_local + common_stale
    local_transverse, local_total = weighted_transverse(masking_local, masking_weights)
    received_transverse, received_total = weighted_transverse(masking_received, masking_weights)

    result = {
        "ratio_expansion": {
            "exact_bias": received_expansion["exact_bias"].tolist(),
            "leading_plus_remainder": (
                received_expansion["leading"] + received_expansion["remainder"]
            ).tolist(),
            "max_exact_expansion_error": float(np.max(np.abs(
                received_expansion["exact_bias"]
                - received_expansion["leading"]
                - received_expansion["remainder"]
            ))),
            "max_leading_formula_error": float(np.max(np.abs(
                received_expansion["leading"]
                - received_expansion["theoretical_leading"]
            ))),
        },
        "staleness_decomposition": {
            "direct_received_minus_local": exact_received_minus_local.tolist(),
            "stale_target_plus_two_biases": decomposed.tolist(),
            "max_decomposition_error": float(np.max(np.abs(
                exact_received_minus_local - decomposed
            ))),
        },
        "ratio_bias_example": {
            "sizes": ratio_example_sizes.tolist(),
            "values": ratio_example_values[:, 0].tolist(),
            "target": float(ratio_example_target[0]),
            "subset_estimates": ratio_example_estimates[:, 0].tolist(),
            "expected_estimate": float(ratio_example_estimates.mean()),
            "bias": float(ratio_example_estimates.mean() - ratio_example_target[0]),
        },
        "common_stale_masking": {
            "local_transverse": local_transverse,
            "received_transverse": received_transverse,
            "local_total_energy": local_total,
            "received_total_energy": received_total,
            "local_drift_ratio": local_transverse / local_total,
            "received_drift_ratio": received_transverse / received_total,
        },
    }
    print(json.dumps(result, indent=2))
    assert result["ratio_expansion"]["max_exact_expansion_error"] < 1e-12
    assert result["ratio_expansion"]["max_leading_formula_error"] < 1e-12
    assert result["staleness_decomposition"]["max_decomposition_error"] < 1e-12
    assert abs(result["ratio_bias_example"]["target"] + 2.0 / 3.0) < 1e-12
    assert abs(result["ratio_bias_example"]["bias"] - 5.0 / 11.0) < 1e-12
    assert abs(local_transverse - received_transverse) < 1e-12
    assert result["common_stale_masking"]["received_drift_ratio"] < result["common_stale_masking"]["local_drift_ratio"]


if __name__ == "__main__":
    main()
