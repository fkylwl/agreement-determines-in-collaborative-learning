from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from .dynamics import integrate_steps, normalized_rmse, observation_matrix
from .enkf import analyze, common_mode_map, inflate_anomalies, mean_and_anomalies


@dataclass(frozen=True)
class JobSpec:
    seed: int
    scenario: str


@dataclass(frozen=True)
class HealthJobSpec:
    seed: int
    scenario: str
    inflation: float
    localization_radius: float


def evaluate_health_summary(
    summary: dict[str, Any],
    criteria: dict[str, Any],
) -> dict[str, bool]:
    """Evaluate the frozen EnKF health gate for one independent job."""

    analysis_nrmse = float(
        summary.get("mean_analysis_nrmse", summary.get("mean_baseline_analysis_nrmse"))
    )
    finite_value = summary.get("health_all_finite", summary.get("all_finite", 0))
    finite = bool(int(finite_value) == 1)
    checks = {
        "all_finite_pass": finite,
        "mean_analysis_nrmse_pass": bool(
            analysis_nrmse <= float(criteria["mean_analysis_nrmse_max"])
        ),
        "analysis_improvement_fraction_pass": bool(
            float(summary["analysis_improvement_fraction"])
            >= float(criteria["analysis_improvement_fraction_min"])
        ),
        "analysis_vs_forecast_pass": bool(
            float(summary["analysis_vs_forecast_delta"])
            <= float(criteria["analysis_vs_forecast_delta_max"])
        ),
        "analysis_vs_climatology_pass": bool(
            float(summary["analysis_vs_climatology_delta"])
            <= float(criteria["analysis_vs_climatology_delta_max"])
        ),
        "stability_pass": bool(
            float(summary["last_minus_first_analysis_nrmse"])
            <= float(criteria["last_minus_first_nrmse_max"])
        ),
        "spread_skill_lower_pass": bool(
            float(summary["mean_spread_skill_ratio"])
            >= float(criteria["spread_skill_ratio_min"])
        ),
        "spread_skill_upper_pass": bool(
            float(summary["mean_spread_skill_ratio"])
            <= float(criteria["spread_skill_ratio_max"])
        ),
    }
    checks["health_pass"] = bool(all(checks.values()))
    return checks


def _rng(seed: int, stream: int) -> np.random.Generator:
    return np.random.default_rng(np.random.SeedSequence([int(seed), int(stream)]))


def _initial_truth(config: dict[str, Any], seed: int) -> np.ndarray:
    system = config["system"]
    dimension = int(system["dimension"])
    forcing = float(system["forcing"])
    rng = _rng(seed, 101)
    state = forcing + rng.normal(0.0, 1.0, size=dimension)
    return integrate_steps(
        state,
        steps=int(system["spinup_steps"]),
        dt=float(system["dt"]),
        forcing=forcing,
    )


def _climatology_stats(config: dict[str, Any], seed: int) -> tuple[np.ndarray, float]:
    system = config["system"]
    dimension = int(system["dimension"])
    forcing = float(system["forcing"])
    dt = float(system["dt"])
    rng = _rng(seed, 103)
    state = forcing + rng.normal(0.0, 1.0, size=dimension)
    state = integrate_steps(
        state,
        steps=int(system["spinup_steps"]),
        dt=dt,
        forcing=forcing,
    )
    samples: list[np.ndarray] = []
    stride = max(1, int(system.get("climatology_stride", 2)))
    for step in range(int(system["climatology_steps"])):
        state = integrate_steps(state, steps=1, dt=dt, forcing=forcing)
        if step % stride == 0:
            samples.append(state.copy())
    stacked = np.stack(samples, axis=0)
    climatology_mean = stacked.mean(axis=0)
    scale = float(np.std(stacked))
    if not np.isfinite(scale) or scale <= 0.0:
        raise RuntimeError("Invalid climatological normalization scale")
    return climatology_mean, scale


def _initial_ensemble(config: dict[str, Any], truth: np.ndarray, seed: int) -> np.ndarray:
    enkf = config["enkf"]
    members = int(enkf["members"])
    spread = float(enkf["initial_spread"])
    rng = _rng(seed, 107)
    perturbations = rng.normal(0.0, spread, size=(members, truth.size))
    return truth[None, :] + perturbations


def _max_relative_error(actual: np.ndarray, expected: np.ndarray, eps: float) -> float:
    numerator = float(np.max(np.abs(np.asarray(actual) - np.asarray(expected))))
    denominator = max(float(np.max(np.abs(np.asarray(expected)))), float(eps))
    return numerator / denominator


def _norm_relative_error(actual: np.ndarray, expected: np.ndarray, eps: float) -> float:
    numerator = float(np.linalg.norm(np.asarray(actual) - np.asarray(expected)))
    denominator = max(float(np.linalg.norm(np.asarray(expected))), float(eps))
    return numerator / denominator


def _conditional_regret(loss_plus: float, loss_zero: float, loss_minus: float) -> float:
    benefit = float(loss_zero - loss_plus)
    harm = float(loss_minus - loss_zero)
    denominator = benefit + harm
    if benefit <= 0.0 or harm <= 0.0 or denominator <= 0.0:
        return float("nan")
    return benefit * harm / denominator


def _construct_pair(
    *,
    forecast: np.ndarray,
    baseline_analysis: np.ndarray,
    baseline_gain: np.ndarray,
    truth: np.ndarray,
    observation_matrix_value: np.ndarray,
    observed_indices: np.ndarray,
    observation: np.ndarray,
    member_observation_noise: np.ndarray,
    observation_sigma: float,
    localization_radius: float | None,
    dose: float,
    climatology_scale: float,
    eps: float,
) -> tuple[dict[str, float | int], np.ndarray, np.ndarray, np.ndarray]:
    h = observation_matrix_value
    baseline_mean, baseline_anomalies = mean_and_anomalies(baseline_analysis)
    _, forecast_anomalies = mean_and_anomalies(forecast)
    spread_norm = float(np.sqrt(np.mean(np.sum(forecast_anomalies**2, axis=1))))
    task_direction = truth - baseline_mean
    b_map = common_mode_map(baseline_gain, h)
    pullback = b_map.T @ task_direction
    pullback_norm = float(np.linalg.norm(pullback))
    if pullback_norm <= eps:
        raise RuntimeError("Operator-pulled task direction is numerically zero")
    shift = float(dose) * spread_norm * pullback / pullback_norm

    plus_forecast = forecast + shift[None, :]
    minus_forecast = forecast - shift[None, :]
    plus_analysis, plus_gain = analyze(
        plus_forecast,
        observation_matrix=h,
        observation=observation,
        member_observation_noise=member_observation_noise,
        observation_sigma=observation_sigma,
        localization_radius=localization_radius,
    )
    minus_analysis, minus_gain = analyze(
        minus_forecast,
        observation_matrix=h,
        observation=observation,
        member_observation_noise=member_observation_noise,
        observation_sigma=observation_sigma,
        localization_radius=localization_radius,
    )

    plus_forecast_mean, plus_forecast_anomalies = mean_and_anomalies(plus_forecast)
    minus_forecast_mean, minus_forecast_anomalies = mean_and_anomalies(minus_forecast)
    plus_analysis_mean, plus_analysis_anomalies = mean_and_anomalies(plus_analysis)
    minus_analysis_mean, minus_analysis_anomalies = mean_and_anomalies(minus_analysis)
    transmitted = b_map @ shift

    control_plus = normalized_rmse(plus_analysis_mean, truth, climatology_scale)
    control_zero = normalized_rmse(baseline_mean, truth, climatology_scale)
    control_minus = normalized_rmse(minus_analysis_mean, truth, climatology_scale)

    shift_norm = float(np.linalg.norm(shift))
    transmitted_norm = float(np.linalg.norm(transmitted))
    task_norm = float(np.linalg.norm(task_direction))
    transmission = transmitted_norm / max(shift_norm, eps)
    alignment = float(
        np.dot(task_direction, transmitted)
        / max(task_norm * transmitted_norm, eps)
    )

    null_direction = task_direction.copy()
    null_direction[np.asarray(observed_indices, dtype=np.int64)] = 0.0
    null_norm = float(np.linalg.norm(null_direction))
    nullspace_survival_error = (
        float(np.linalg.norm(b_map @ null_direction - null_direction) / null_norm)
        if null_norm > eps
        else float("nan")
    )

    control_ordered = int(control_plus < control_zero < control_minus)
    finite_values = [
        plus_forecast,
        minus_forecast,
        plus_analysis,
        minus_analysis,
        plus_gain,
        minus_gain,
    ]

    record: dict[str, float | int] = {
        "dose": float(dose),
        "spread_norm": spread_norm,
        "shift_norm": shift_norm,
        "transmitted_norm": transmitted_norm,
        "transmission_eta": transmission,
        "pullback_norm": pullback_norm,
        "task_transmission_alignment": alignment,
        "forecast_centered_pair_error": _max_relative_error(
            plus_forecast_anomalies, minus_forecast_anomalies, eps
        ),
        "forecast_mean_separation_error": _norm_relative_error(
            plus_forecast_mean - minus_forecast_mean, 2.0 * shift, eps
        ),
        "gain_plus_error": _max_relative_error(plus_gain, baseline_gain, eps),
        "gain_minus_error": _max_relative_error(minus_gain, baseline_gain, eps),
        "analysis_centered_pair_error": _max_relative_error(
            plus_analysis_anomalies, minus_analysis_anomalies, eps
        ),
        "analysis_mean_separation_error": _norm_relative_error(
            plus_analysis_mean - minus_analysis_mean, 2.0 * transmitted, eps
        ),
        "perturbation_norm_balance_error": abs(
            float(np.linalg.norm(plus_forecast - forecast))
            - float(np.linalg.norm(minus_forecast - forecast))
        )
        / max(float(np.linalg.norm(plus_forecast - forecast)), eps),
        "nullspace_survival_error": nullspace_survival_error,
        "control_plus": control_plus,
        "control_zero": control_zero,
        "control_minus": control_minus,
        "control_contrast": control_plus - control_minus,
        "control_ordered": control_ordered,
        "all_finite": int(
            all(np.isfinite(value).all() for value in finite_values)
            and all(np.isfinite(value) for value in (control_plus, control_zero, control_minus))
        ),
    }
    return record, plus_analysis, baseline_analysis, minus_analysis


def _evaluate_future_audit(
    *,
    plus_analysis: np.ndarray,
    baseline_analysis: np.ndarray,
    minus_analysis: np.ndarray,
    future_truth: np.ndarray,
    climatology_scale: float,
    audit_steps: int,
    dt: float,
    forcing: float,
) -> dict[str, float | int]:
    plus_future = integrate_steps(
        plus_analysis, steps=audit_steps, dt=dt, forcing=forcing
    )
    zero_future = integrate_steps(
        baseline_analysis, steps=audit_steps, dt=dt, forcing=forcing
    )
    minus_future = integrate_steps(
        minus_analysis, steps=audit_steps, dt=dt, forcing=forcing
    )
    audit_plus = normalized_rmse(plus_future.mean(axis=0), future_truth, climatology_scale)
    audit_zero = normalized_rmse(zero_future.mean(axis=0), future_truth, climatology_scale)
    audit_minus = normalized_rmse(minus_future.mean(axis=0), future_truth, climatology_scale)
    audit_ordered = int(audit_plus < audit_zero < audit_minus)
    audit_regret = _conditional_regret(audit_plus, audit_zero, audit_minus)
    return {
        "audit_plus": audit_plus,
        "audit_zero": audit_zero,
        "audit_minus": audit_minus,
        "audit_contrast": audit_plus - audit_minus,
        "audit_ordered": audit_ordered,
        "audit_plus_better": int(audit_plus < audit_minus),
        "audit_conditional_regret": audit_regret,
        "audit_unconditional_burden": 0.0 if not np.isfinite(audit_regret) else audit_regret,
        "audit_all_finite": int(
            all(np.isfinite(value).all() for value in (plus_future, zero_future, minus_future))
            and all(np.isfinite(value) for value in (audit_plus, audit_zero, audit_minus))
        ),
    }


def run_filter_health_job(
    config: dict[str, Any],
    spec: HealthJobSpec,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    system = config["system"]
    enkf = config["enkf"]
    dimension = int(system["dimension"])
    forcing = float(system["forcing"])
    dt = float(system["dt"])
    assimilation_steps = int(system["assimilation_steps"])
    observation_sigma = float(enkf["observation_sigma"])
    inflation = float(spec.inflation)
    localization_radius = (
        None if float(spec.localization_radius) <= 0.0 else float(spec.localization_radius)
    )
    eps = float(config.get("eps", 1.0e-12))
    h, observed_indices = observation_matrix(dimension, spec.scenario)
    truth = _initial_truth(config, spec.seed)
    ensemble = _initial_ensemble(config, truth, spec.seed)
    climatology_mean, climatology_scale = _climatology_stats(config, spec.seed)
    observation_rng = _rng(spec.seed, 109)
    perturbation_rng = _rng(spec.seed, 113)
    warmup_cycles = int(system["warmup_cycles"])
    measured_cycles = int(system["measured_cycles"])
    health_rows: list[dict[str, Any]] = []

    for cycle in range(warmup_cycles + measured_cycles):
        truth = integrate_steps(
            truth, steps=assimilation_steps, dt=dt, forcing=forcing
        )
        forecast = integrate_steps(
            ensemble, steps=assimilation_steps, dt=dt, forcing=forcing
        )
        forecast = inflate_anomalies(forecast, inflation)
        forecast_mean, forecast_anomalies = mean_and_anomalies(forecast)
        forecast_nrmse = normalized_rmse(forecast_mean, truth, climatology_scale)
        spread_nrmse = float(
            np.sqrt(np.mean(forecast_anomalies**2)) / max(climatology_scale, eps)
        )
        full_observation_noise = observation_rng.normal(
            0.0, observation_sigma, size=dimension
        )
        full_member_noise = perturbation_rng.normal(
            0.0,
            observation_sigma,
            size=(int(enkf["members"]), dimension),
        )
        observation = truth[observed_indices] + full_observation_noise[observed_indices]
        member_noise = full_member_noise[:, observed_indices]
        analysis, _ = analyze(
            forecast,
            observation_matrix=h,
            observation=observation,
            member_observation_noise=member_noise,
            observation_sigma=observation_sigma,
            localization_radius=localization_radius,
        )
        analysis_mean = analysis.mean(axis=0)
        analysis_nrmse = normalized_rmse(analysis_mean, truth, climatology_scale)
        climatology_nrmse = normalized_rmse(climatology_mean, truth, climatology_scale)
        measured_cycle = cycle - warmup_cycles
        if measured_cycle >= 0:
            health_rows.append(
                {
                    "seed": int(spec.seed),
                    "scenario": spec.scenario,
                    "inflation": inflation,
                    "localization_radius": (
                        0.0 if localization_radius is None else localization_radius
                    ),
                    "cycle": int(measured_cycle),
                    "forecast_nrmse": forecast_nrmse,
                    "analysis_nrmse": analysis_nrmse,
                    "climatology_nrmse": climatology_nrmse,
                    "spread_nrmse": spread_nrmse,
                    "spread_skill_ratio": spread_nrmse / max(analysis_nrmse, eps),
                    "analysis_improved": int(analysis_nrmse < forecast_nrmse),
                    "all_finite": int(
                        np.isfinite(forecast).all()
                        and np.isfinite(analysis).all()
                        and all(
                            np.isfinite(value)
                            for value in (
                                forecast_nrmse,
                                analysis_nrmse,
                                climatology_nrmse,
                                spread_nrmse,
                            )
                        )
                    ),
                }
            )
        ensemble = analysis

    analysis_values = np.asarray([row["analysis_nrmse"] for row in health_rows])
    forecast_values = np.asarray([row["forecast_nrmse"] for row in health_rows])
    climate_values = np.asarray([row["climatology_nrmse"] for row in health_rows])
    quarter = max(1, len(analysis_values) // 4)
    summary = {
        "seed": int(spec.seed),
        "scenario": spec.scenario,
        "inflation": inflation,
        "localization_radius": 0.0 if localization_radius is None else localization_radius,
        "cycles": int(len(health_rows)),
        "mean_analysis_nrmse": float(analysis_values.mean()),
        "mean_forecast_nrmse": float(forecast_values.mean()),
        "mean_climatology_nrmse": float(climate_values.mean()),
        "analysis_improvement_fraction": float(
            np.mean([row["analysis_improved"] for row in health_rows])
        ),
        "analysis_vs_forecast_delta": float((analysis_values - forecast_values).mean()),
        "analysis_vs_climatology_delta": float((analysis_values - climate_values).mean()),
        "first_quarter_analysis_nrmse": float(analysis_values[:quarter].mean()),
        "last_quarter_analysis_nrmse": float(analysis_values[-quarter:].mean()),
        "last_minus_first_analysis_nrmse": float(
            analysis_values[-quarter:].mean() - analysis_values[:quarter].mean()
        ),
        "mean_spread_skill_ratio": float(
            np.mean([row["spread_skill_ratio"] for row in health_rows])
        ),
        "all_finite": int(all(int(row["all_finite"]) == 1 for row in health_rows)),
    }
    return summary, health_rows


def run_job(
    config: dict[str, Any],
    spec: JobSpec,
) -> tuple[dict[str, Any], list[dict[str, Any]], list[dict[str, Any]]]:
    system = config["system"]
    enkf = config["enkf"]
    pair = config["pair"]
    dimension = int(system["dimension"])
    forcing = float(system["forcing"])
    dt = float(system["dt"])
    assimilation_steps = int(system["assimilation_steps"])
    audit_steps = int(pair["audit_lead_steps"])
    observation_sigma = float(enkf["observation_sigma"])
    inflation = float(enkf["inflation"])
    localization_radius_raw = enkf.get("localization_radius", 0.0)
    localization_radius = (
        None
        if localization_radius_raw is None or float(localization_radius_raw) <= 0.0
        else float(localization_radius_raw)
    )
    eps = float(config.get("eps", 1.0e-12))
    event_cycles = {int(value) for value in pair["event_cycles"]}
    doses = [float(value) for value in pair["doses"]]
    if not doses:
        raise ValueError("No pair doses are configured")

    h, observed_indices = observation_matrix(dimension, spec.scenario)
    truth = _initial_truth(config, spec.seed)
    ensemble = _initial_ensemble(config, truth, spec.seed)
    climatology_mean, climatology_scale = _climatology_stats(config, spec.seed)
    observation_rng = _rng(spec.seed, 109)
    perturbation_rng = _rng(spec.seed, 113)

    warmup_cycles = int(system["warmup_cycles"])
    measured_cycles = int(system["measured_cycles"])
    total_cycles = warmup_cycles + measured_cycles
    events: list[dict[str, Any]] = []
    health_rows: list[dict[str, Any]] = []
    baseline_analysis_losses: list[float] = []
    replay_error = 0.0
    replay_done = False

    for cycle in range(total_cycles):
        truth = integrate_steps(
            truth, steps=assimilation_steps, dt=dt, forcing=forcing
        )
        forecast = integrate_steps(
            ensemble, steps=assimilation_steps, dt=dt, forcing=forcing
        )
        forecast = inflate_anomalies(forecast, inflation)
        forecast_mean, forecast_anomalies = mean_and_anomalies(forecast)
        forecast_nrmse = normalized_rmse(forecast_mean, truth, climatology_scale)
        spread_nrmse = float(
            np.sqrt(np.mean(forecast_anomalies**2)) / max(climatology_scale, eps)
        )

        full_observation_noise = observation_rng.normal(0.0, observation_sigma, size=dimension)
        full_member_noise = perturbation_rng.normal(
            0.0,
            observation_sigma,
            size=(int(enkf["members"]), dimension),
        )
        observation = truth[observed_indices] + full_observation_noise[observed_indices]
        member_noise = full_member_noise[:, observed_indices]
        baseline_analysis, baseline_gain = analyze(
            forecast,
            observation_matrix=h,
            observation=observation,
            member_observation_noise=member_noise,
            observation_sigma=observation_sigma,
            localization_radius=localization_radius,
        )
        baseline_mean = baseline_analysis.mean(axis=0)
        analysis_nrmse = normalized_rmse(baseline_mean, truth, climatology_scale)
        climatology_nrmse = normalized_rmse(climatology_mean, truth, climatology_scale)
        baseline_analysis_losses.append(analysis_nrmse)

        measured_cycle = cycle - warmup_cycles
        if measured_cycle >= 0:
            health_rows.append(
                {
                    "seed": int(spec.seed),
                    "scenario": spec.scenario,
                    "cycle": int(measured_cycle),
                    "inflation": inflation,
                    "localization_radius": 0.0 if localization_radius is None else localization_radius,
                    "forecast_nrmse": forecast_nrmse,
                    "analysis_nrmse": analysis_nrmse,
                    "climatology_nrmse": climatology_nrmse,
                    "spread_nrmse": spread_nrmse,
                    "spread_skill_ratio": spread_nrmse / max(analysis_nrmse, eps),
                    "analysis_improved": int(analysis_nrmse < forecast_nrmse),
                    "all_finite": int(
                        np.isfinite(forecast).all()
                        and np.isfinite(baseline_analysis).all()
                        and all(
                            np.isfinite(value)
                            for value in (
                                forecast_nrmse,
                                analysis_nrmse,
                                climatology_nrmse,
                                spread_nrmse,
                            )
                        )
                    ),
                }
            )
        if measured_cycle in event_cycles:
            constructed: list[
                tuple[float, dict[str, float | int], np.ndarray, np.ndarray, np.ndarray]
            ] = []
            for dose in doses:
                record, plus_analysis, zero_analysis, minus_analysis = _construct_pair(
                    forecast=forecast,
                    baseline_analysis=baseline_analysis,
                    baseline_gain=baseline_gain,
                    truth=truth,
                    observation_matrix_value=h,
                    observed_indices=observed_indices,
                    observation=observation,
                    member_observation_noise=member_noise,
                    observation_sigma=observation_sigma,
                    localization_radius=localization_radius,
                    dose=dose,
                    climatology_scale=climatology_scale,
                    eps=eps,
                )
                constructed.append(
                    (dose, record, plus_analysis, zero_analysis, minus_analysis)
                )

            # Every dose-specific direction and branch state is fixed before
            # future truth enters the audit evaluator.
            future_truth = integrate_steps(
                truth, steps=audit_steps, dt=dt, forcing=forcing
            )
            for dose, record, plus_analysis, zero_analysis, minus_analysis in constructed:
                audit = _evaluate_future_audit(
                    plus_analysis=plus_analysis,
                    baseline_analysis=zero_analysis,
                    minus_analysis=minus_analysis,
                    future_truth=future_truth,
                    climatology_scale=climatology_scale,
                    audit_steps=audit_steps,
                    dt=dt,
                    forcing=forcing,
                )
                record.update(audit)
                record["all_finite"] = int(
                    int(record["all_finite"]) == 1 and int(audit["audit_all_finite"]) == 1
                )
                record.pop("audit_all_finite")
                record.update(
                    {
                        "seed": int(spec.seed),
                        "scenario": spec.scenario,
                        "cycle": int(measured_cycle),
                        "climatology_scale": climatology_scale,
                        "inflation": inflation,
                        "localization_radius": (
                            0.0 if localization_radius is None else localization_radius
                        ),
                        "replay_checked": 0,
                        "replay_max_abs_error": 0.0,
                    }
                )
                if not replay_done:
                    replay, replay_plus, replay_zero, replay_minus = _construct_pair(
                        forecast=forecast,
                        baseline_analysis=baseline_analysis,
                        baseline_gain=baseline_gain,
                        truth=truth,
                        observation_matrix_value=h,
                        observed_indices=observed_indices,
                        observation=observation,
                        member_observation_noise=member_noise,
                        observation_sigma=observation_sigma,
                        localization_radius=localization_radius,
                        dose=dose,
                        climatology_scale=climatology_scale,
                        eps=eps,
                    )
                    replay_audit = _evaluate_future_audit(
                        plus_analysis=replay_plus,
                        baseline_analysis=replay_zero,
                        minus_analysis=replay_minus,
                        future_truth=future_truth,
                        climatology_scale=climatology_scale,
                        audit_steps=audit_steps,
                        dt=dt,
                        forcing=forcing,
                    )
                    replay.update(replay_audit)
                    replay["all_finite"] = int(
                        int(replay["all_finite"]) == 1
                        and int(replay_audit["audit_all_finite"]) == 1
                    )
                    replay.pop("audit_all_finite")
                    numeric_keys = [
                        key
                        for key, value in record.items()
                        if key in replay and isinstance(value, (int, float))
                    ]
                    replay_error = max(
                        abs(float(record[key]) - float(replay[key]))
                        for key in numeric_keys
                        if np.isfinite(float(record[key])) and np.isfinite(float(replay[key]))
                    )
                    record["replay_checked"] = 1
                    record["replay_max_abs_error"] = replay_error
                    replay_done = True
                events.append(record)

        ensemble = baseline_analysis

    integrity_columns = [
        "forecast_centered_pair_error",
        "forecast_mean_separation_error",
        "gain_plus_error",
        "gain_minus_error",
        "analysis_centered_pair_error",
        "analysis_mean_separation_error",
        "perturbation_norm_balance_error",
    ]
    analysis_values = np.asarray([row["analysis_nrmse"] for row in health_rows], dtype=float)
    forecast_values = np.asarray([row["forecast_nrmse"] for row in health_rows], dtype=float)
    climate_values = np.asarray([row["climatology_nrmse"] for row in health_rows], dtype=float)
    quarter = max(1, len(analysis_values) // 4)
    summary: dict[str, Any] = {
        "seed": int(spec.seed),
        "scenario": spec.scenario,
        "events": len(events),
        "doses": len(doses),
        "climatology_scale": climatology_scale,
        "inflation": inflation,
        "localization_radius": 0.0 if localization_radius is None else localization_radius,
        "mean_baseline_analysis_nrmse": float(analysis_values.mean()),
        "mean_baseline_forecast_nrmse": float(forecast_values.mean()),
        "mean_analysis_nrmse": float(analysis_values.mean()),
        "mean_forecast_nrmse": float(forecast_values.mean()),
        "mean_climatology_nrmse": float(climate_values.mean()),
        "analysis_improvement_fraction": float(
            np.mean([row["analysis_improved"] for row in health_rows])
        ),
        "analysis_vs_forecast_delta": float((analysis_values - forecast_values).mean()),
        "analysis_vs_climatology_delta": float((analysis_values - climate_values).mean()),
        "first_quarter_analysis_nrmse": float(analysis_values[:quarter].mean()),
        "last_quarter_analysis_nrmse": float(analysis_values[-quarter:].mean()),
        "last_minus_first_analysis_nrmse": float(
            analysis_values[-quarter:].mean() - analysis_values[:quarter].mean()
        ),
        "mean_spread_skill_ratio": float(
            np.mean([row["spread_skill_ratio"] for row in health_rows])
        ),
        "health_all_finite": int(all(int(row["all_finite"]) == 1 for row in health_rows)),
        "max_replay_error": replay_error,
        "all_finite": int(all(int(row["all_finite"]) == 1 for row in events)),
    }
    for column in integrity_columns:
        summary[f"max_{column}"] = float(max(float(row[column]) for row in events))
    sparse_null = [
        float(row["nullspace_survival_error"])
        for row in events
        if np.isfinite(float(row["nullspace_survival_error"]))
    ]
    summary["max_nullspace_survival_error"] = (
        float(max(sparse_null)) if sparse_null else float("nan")
    )
    summary["mean_control_contrast"] = float(np.mean([row["control_contrast"] for row in events]))
    summary["mean_audit_contrast"] = float(np.mean([row["audit_contrast"] for row in events]))
    summary["control_ordered_fraction"] = float(np.mean([row["control_ordered"] for row in events]))
    summary["audit_ordered_fraction"] = float(np.mean([row["audit_ordered"] for row in events]))
    return summary, events, health_rows
