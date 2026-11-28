from __future__ import annotations

import numpy as np


def mean_and_anomalies(ensemble: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    ensemble = np.asarray(ensemble, dtype=np.float64)
    mean = ensemble.mean(axis=0)
    return mean, ensemble - mean


def inflate_anomalies(ensemble: np.ndarray, factor: float) -> np.ndarray:
    mean, anomalies = mean_and_anomalies(ensemble)
    return mean + float(factor) * anomalies


def gaspari_cohn_taper(dimension: int, radius: float | None) -> np.ndarray:
    """Cyclic Gaspari-Cohn state-space taper for Lorenz-96 coordinates."""
    if radius is None or float(radius) <= 0.0:
        return np.ones((int(dimension), int(dimension)), dtype=np.float64)
    indices = np.arange(int(dimension))
    distance = np.abs(indices[:, None] - indices[None, :])
    distance = np.minimum(distance, int(dimension) - distance)
    scaled = distance / float(radius)
    taper = np.zeros_like(scaled, dtype=np.float64)
    inner = scaled <= 1.0
    r = scaled[inner]
    taper[inner] = (
        1.0
        - (5.0 / 3.0) * r**2
        + (5.0 / 8.0) * r**3
        + 0.5 * r**4
        - 0.25 * r**5
    )
    outer = (scaled > 1.0) & (scaled <= 2.0)
    r = scaled[outer]
    taper[outer] = (
        4.0
        - 5.0 * r
        + (5.0 / 3.0) * r**2
        + (5.0 / 8.0) * r**3
        - 0.5 * r**4
        + (1.0 / 12.0) * r**5
        - 2.0 / (3.0 * r)
    )
    return taper


def kalman_gain(
    forecast_ensemble: np.ndarray,
    observation_matrix: np.ndarray,
    observation_sigma: float,
    localization_radius: float | None = None,
) -> np.ndarray:
    _, anomalies = mean_and_anomalies(forecast_ensemble)
    members = anomalies.shape[0]
    if members < 2:
        raise ValueError("At least two ensemble members are required")
    covariance = anomalies.T @ anomalies / float(members - 1)
    covariance *= gaspari_cohn_taper(covariance.shape[0], localization_radius)
    h = np.asarray(observation_matrix, dtype=np.float64)
    innovation_covariance = h @ covariance @ h.T
    innovation_covariance += float(observation_sigma) ** 2 * np.eye(h.shape[0])
    return np.linalg.solve(innovation_covariance, h @ covariance).T


def analyze(
    forecast_ensemble: np.ndarray,
    *,
    observation_matrix: np.ndarray,
    observation: np.ndarray,
    member_observation_noise: np.ndarray,
    observation_sigma: float,
    localization_radius: float | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    forecast_ensemble = np.asarray(forecast_ensemble, dtype=np.float64)
    h = np.asarray(observation_matrix, dtype=np.float64)
    observation = np.asarray(observation, dtype=np.float64)
    perturbations = np.asarray(member_observation_noise, dtype=np.float64)
    gain = kalman_gain(
        forecast_ensemble,
        h,
        observation_sigma,
        localization_radius=localization_radius,
    )
    innovations = observation[None, :] + perturbations - forecast_ensemble @ h.T
    analysis = forecast_ensemble + innovations @ gain.T
    return analysis, gain


def common_mode_map(gain: np.ndarray, observation_matrix: np.ndarray) -> np.ndarray:
    dimension = gain.shape[0]
    return np.eye(dimension, dtype=np.float64) - gain @ observation_matrix
