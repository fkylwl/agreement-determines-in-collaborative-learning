#!/usr/bin/env python3
from __future__ import annotations

import itertools
import json

import numpy as np


def enumerate_subsets(updates: np.ndarray, sample_size: int) -> tuple[np.ndarray, np.ndarray]:
    means = []
    transverse = []
    for indices in itertools.combinations(range(len(updates)), sample_size):
        sample = updates[np.asarray(indices)]
        mean = sample.mean(axis=0)
        means.append(mean)
        transverse.append(float(np.mean(np.sum((sample - mean) ** 2, axis=1))))
    return np.asarray(means), np.asarray(transverse)


def main() -> None:
    rng = np.random.default_rng(20260716)
    updates = rng.normal(size=(6, 3))
    sample_size = 3
    client_count = len(updates)
    population_mean = updates.mean(axis=0)
    centered = updates - population_mean
    population_covariance = centered.T @ centered / client_count
    population_transverse = float(np.trace(population_covariance))
    kappa = (client_count - sample_size) / (sample_size * (client_count - 1))
    beta = client_count * (sample_size - 1) / (sample_size * (client_count - 1))

    sample_means, sample_transverse = enumerate_subsets(updates, sample_size)
    enumerated_mean = sample_means.mean(axis=0)
    enumerated_covariance = np.cov(sample_means, rowvar=False, bias=True)
    expected_covariance = kappa * population_covariance
    expected_transverse = beta * population_transverse

    example = np.asarray([[-2.0], [-2.0], [3.0], [3.0]])
    example_means, example_transverse = enumerate_subsets(example, 2)
    pseudo_mask = (example_means[:, 0] < 0.0) & (example_transverse == 0.0)
    pseudo_probability = float(pseudo_mask.mean())

    direction = np.asarray([1.0, -0.4, 0.2])
    direction /= np.linalg.norm(direction)
    population_transport = float(population_mean @ direction)
    sampled_transport = sample_means @ direction
    enumerated_transport_variance = float(np.var(sampled_transport))
    expected_transport_variance = float(kappa * direction @ population_covariance @ direction)

    result = {
        "general_enumeration": {
            "client_count": client_count,
            "sample_size": sample_size,
            "subsets": int(len(sample_means)),
            "kappa_C": kappa,
            "beta_C": beta,
            "population_mean": population_mean.tolist(),
            "enumerated_mean": enumerated_mean.tolist(),
            "max_mean_error": float(np.max(np.abs(enumerated_mean - population_mean))),
            "max_covariance_error": float(
                np.max(np.abs(enumerated_covariance - expected_covariance))
            ),
            "population_transverse": population_transverse,
            "enumerated_mean_sample_transverse": float(sample_transverse.mean()),
            "expected_mean_sample_transverse": expected_transverse,
            "transverse_expectation_error": float(
                abs(sample_transverse.mean() - expected_transverse)
            ),
            "population_transport": population_transport,
            "enumerated_transport_variance": enumerated_transport_variance,
            "expected_transport_variance": expected_transport_variance,
            "transport_variance_error": float(
                abs(enumerated_transport_variance - expected_transport_variance)
            ),
        },
        "pseudo_sync_example": {
            "updates": example[:, 0].tolist(),
            "population_mean": float(example.mean()),
            "population_transverse": float(np.mean((example[:, 0] - example.mean()) ** 2)),
            "sample_size": 2,
            "subsets": int(len(example_means)),
            "pseudo_sync_subsets": int(pseudo_mask.sum()),
            "pseudo_sync_probability": pseudo_probability,
        },
    }
    print(json.dumps(result, indent=2))
    assert result["general_enumeration"]["max_mean_error"] < 1e-12
    assert result["general_enumeration"]["max_covariance_error"] < 1e-12
    assert result["general_enumeration"]["transverse_expectation_error"] < 1e-12
    assert result["general_enumeration"]["transport_variance_error"] < 1e-12
    assert abs(pseudo_probability - 1.0 / 6.0) < 1e-12


if __name__ == "__main__":
    main()
