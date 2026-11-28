from __future__ import annotations

from collections import Counter, defaultdict
import warnings
from typing import Any

import numpy as np
from sklearn.linear_model import Ridge
from sklearn.neural_network import MLPRegressor
from threadpoolctl import threadpool_limits

from .natural_information import (
    INFORMATION_SETS, InformationObservation, choose_theta, decoder_prediction,
)


def seed_weights(rows: list[dict[str, Any]]) -> np.ndarray:
    counts = Counter(int(row["seed"]) for row in rows)
    weights = np.asarray([1.0 / counts[int(row["seed"])] for row in rows])
    return weights / weights.mean()


def feature_matrix(rows: list[dict[str, Any]], information: str) -> np.ndarray:
    return np.stack([InformationObservation.from_record(row).vector(information) for row in rows])


def predict_regressor(model: dict[str, Any], x: np.ndarray) -> np.ndarray:
    z = (np.asarray(x) - model["input_mean"]) / np.asarray(model["input_scale"])
    if z.shape[-1] != len(model["input_mean"]):
        raise ValueError("Online feature dimension does not match the frozen model")
    if model["kind"] == "ridge":
        prediction = z @ np.asarray(model["weights"]) + model["intercept"]
    elif model["kind"] == "tanh":
        h = np.tanh(z @ np.asarray(model["weights"][0]) + np.asarray(model["biases"][0]))
        prediction = (h @ np.asarray(model["weights"][1]) + np.asarray(model["biases"][1])).reshape(z.shape[:-1])
    else:
        raise ValueError("Unsupported serialized regressor")
    out = prediction * model["target_scale"] + model["target_mean"]
    if not np.isfinite(out).all():
        raise ValueError("Nonfinite model prediction")
    return out


def fit_regressor(x: np.ndarray, y: np.ndarray, weights: np.ndarray, spec: dict[str, Any], *, max_iter: int) -> dict[str, Any]:
    if not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError("Development features and calibration labels must be finite")
    center = np.average(x, axis=0, weights=weights)
    scale = np.sqrt(np.average((x - center)**2, axis=0, weights=weights))
    scale = np.where(scale > 1e-8, scale, 1.0)
    ym = float(np.average(y, weights=weights))
    ys = max(float(np.sqrt(np.average((y - ym)**2, weights=weights))), 1e-8)
    z, target = (x - center) / scale, (y - ym) / ys
    model: dict[str, Any] = {
        "kind": spec["kind"], "alpha": float(spec["alpha"]),
        "input_mean": center.tolist(), "input_scale": scale.tolist(),
        "target_mean": ym, "target_scale": ys,
    }
    with threadpool_limits(limits=1), warnings.catch_warnings(record=True) as recorded:
        warnings.simplefilter("always")
        if spec["kind"] == "ridge":
            fitted = Ridge(alpha=float(spec["alpha"]), solver="svd").fit(z, target, sample_weight=weights)
            model.update(weights=fitted.coef_.tolist(), intercept=float(fitted.intercept_))
        elif spec["kind"] == "tanh":
            fitted = MLPRegressor(
                hidden_layer_sizes=(16,), activation="tanh", solver="lbfgs",
                alpha=float(spec["alpha"]), max_iter=max_iter, max_fun=max(15000, max_iter * 20),
                random_state=20260912, tol=1e-6,
            ).fit(z, target, sample_weight=weights)
            model.update(weights=[v.tolist() for v in fitted.coefs_], biases=[v.tolist() for v in fitted.intercepts_], iterations=int(fitted.n_iter_))
        else:
            raise ValueError("Unknown regressor specification")
        model["fit_warnings"] = [str(w.message) for w in recorded]
    if not np.allclose(predict_regressor(model, x), fitted.predict(z) * ys + ym, atol=1e-10, rtol=1e-10):
        raise ValueError("Serialized model failed prediction replay")
    return model


def cv_regret(rows: list[dict[str, Any]], predictions: np.ndarray, penalty: float) -> float:
    groups: dict[tuple[Any, ...], list[int]] = defaultdict(list)
    for index, row in enumerate(rows):
        groups[(row["seed"], row["operator"], row["scenario"], row["arm"])].append(index)
    by_seed: dict[int, list[float]] = defaultdict(list)
    for key, indices in groups.items():
        previous = 0.0
        for i in sorted(indices, key=lambda j: rows[j]["round"]):
            theta = choose_theta(float(predictions[i]), previous, penalty)
            gain = float(rows[i]["calibration_gain"])
            by_seed[int(key[0])].append(max(0.0, gain) - (gain if theta else 0.0))
            previous = theta
    return float(np.mean([np.mean(values) for values in by_seed.values()]))


def fit_selectors(rows: list[dict[str, Any]], cfg: dict[str, Any]) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    seeds = sorted({int(row["seed"]) for row in rows})
    if len(seeds) < 3:
        raise ValueError("At least three development seeds are required for seed-grouped CV")
    specs = [{"kind": "ridge", "alpha": float(a)} for a in cfg["ridge_alphas"]]
    specs += [{"kind": "tanh", "alpha": float(a)} for a in cfg["tanh_alphas"]]
    if not specs:
        raise ValueError("Empty selector model grid")
    y = np.asarray([float(row["calibration_gain"]) for row in rows])
    if not np.isfinite(y).all():
        raise ValueError("Missing calibration labels; formal/audit records cannot train a selector")
    cv: list[dict[str, Any]] = []
    matrices = {name: feature_matrix(rows, name) for name in INFORMATION_SETS}
    for information in INFORMATION_SETS:
        for spec_index, spec in enumerate(specs):
            predictions = np.full(len(rows), np.nan)
            notes = []
            for seed in seeds:
                train = [i for i, row in enumerate(rows) if int(row["seed"]) != seed]
                valid = [i for i, row in enumerate(rows) if int(row["seed"]) == seed]
                model = fit_regressor(matrices[information][train], y[train], seed_weights([rows[i] for i in train]), spec, max_iter=int(cfg["mlp_max_iter"]))
                predictions[valid] = predict_regressor(model, matrices[information][valid])
                notes.extend(model["fit_warnings"])
            for penalty in cfg["switch_penalties"]:
                cv.append({"information": information, "spec_index": spec_index, "spec": spec, "penalty": float(penalty), "cv_regret": cv_regret(rows, predictions, float(penalty)), "fit_warnings": notes})
    best: dict[float, dict[str, Any]] = {}
    for penalty in cfg["switch_penalties"]:
        chosen = {name: min((r for r in cv if r["information"] == name and r["penalty"] == penalty), key=lambda r: (r["cv_regret"], r["spec_index"])) for name in INFORMATION_SETS}
        best[float(penalty)] = chosen
    penalty = min(best, key=lambda p: (np.mean([r["cv_regret"] for r in best[p].values()]), p))
    models = {}
    for name in INFORMATION_SETS:
        chosen = best[penalty][name]
        models[name] = fit_regressor(matrices[name], y, seed_weights(rows), chosen["spec"], max_iter=int(cfg["mlp_max_iter"]))
        models[name]["cv_regret"] = chosen["cv_regret"]
    return {"penalty": penalty, "models": models}, cv


def fit_decoder(rows: list[dict[str, Any]], cap: float) -> dict[str, Any]:
    if cap <= 0 or not rows:
        raise ValueError("Positive coefficient cap and natural pairs required")
    geometry = np.asarray([row[key] for row in rows for key in ("geometry_u", "geometry_r")], dtype=float)
    context = np.asarray([row["context"] for row in rows for _ in range(2)], dtype=float)
    target = np.asarray([row[key] for row in rows for key in ("calibration_m_u", "calibration_m_r")], dtype=float)
    if not np.isfinite(target).all():
        raise ValueError("Decoder requires development calibration margins, never audit labels")
    sx = float(np.median(geometry[:, 0]) * np.sqrt(3))
    sm = float(np.median(np.abs(target)))
    sx, sm = (sx if sx > 1e-12 else 1.0), (sm if sm > 1e-12 else 1.0)
    weights = np.repeat(seed_weights(rows), 2)
    cm = np.average(context, axis=0, weights=weights)
    cs = np.sqrt(np.average((context - cm)**2, axis=0, weights=weights))
    cs = np.where(cs > 1e-8, cs, 1.0)
    design = np.column_stack([geometry / sx, (context - cm) / cs, np.ones(len(context))])
    w = weights / weights.sum()
    gram = design.T @ (design * w[:, None])
    rhs = design.T @ (target / sm * w)
    p = geometry.shape[1]
    diagonal = np.r_[np.full(design.shape[1] - 1, 1e-6), 0.0]

    def solve(multiplier: float) -> np.ndarray:
        diag = diagonal.copy()
        diag[:p] += multiplier
        return np.linalg.solve(gram + np.diag(diag), rhs)

    with threadpool_limits(limits=1):
        coef = solve(0.0)
        if np.linalg.norm(coef[:p]) > cap:
            lo, hi = 0.0, 1.0
            while np.linalg.norm(solve(hi)[:p]) > cap:
                hi *= 10
                if hi > 1e16:
                    raise ValueError("Could not satisfy decoder norm constraint")
            for _ in range(65):
                mid = (lo + hi) / 2
                if np.linalg.norm(solve(mid)[:p]) > cap:
                    lo = mid
                else:
                    hi = mid
            coef = solve(hi)
    if not np.isfinite(coef).all() or np.linalg.norm(coef[:p]) > cap * (1 + 1e-9):
        raise ValueError("Invalid constrained decoder fit")
    return {"cap": float(cap), "geometry_scale": sx, "target_scale": sm, "context_mean": cm.tolist(), "context_scale": cs.tolist(), "b": coef[:p].tolist(), "c": coef[p:-1].tolist(), "intercept": float(coef[-1])}


def fit_decoders(rows: list[dict[str, Any]], caps: list[float]) -> dict[str, Any]:
    seeds = sorted({int(row["seed"]) for row in rows})
    if len(seeds) < 3:
        raise ValueError("Decoder CV requires at least three independent seed groups")
    models, cv = {}, []
    for cap in caps:
        errors = []
        for seed in seeds:
            model = fit_decoder([r for r in rows if int(r["seed"]) != seed], float(cap))
            error = []
            for row in rows:
                if int(row["seed"]) == seed:
                    error.append(max(abs(decoder_prediction(model, np.asarray(row[f"geometry_{part}"]), np.asarray(row["context"])) - row[f"calibration_m_{part}"]) for part in ("u", "r")))
            errors.append(float(np.mean(error)))
        model = fit_decoder(rows, float(cap))
        model["cv_error"] = float(np.mean(errors))
        models[str(float(cap))] = model
        cv.append({"cap": float(cap), "seed_errors": errors, "cv_error": model["cv_error"]})
    selected = min(models, key=lambda k: (models[k]["cv_error"], float(k)))
    return {"selected": selected, "models": models, "cv": cv}


def select_with_bundle(bundle: dict[str, Any], information: str, observation: InformationObservation, previous: float) -> tuple[float, float]:
    gain = float(predict_regressor(bundle["models"][information], observation.vector(information)))
    return choose_theta(gain, previous, float(bundle["penalty"])), gain
