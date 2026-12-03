#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd


KEY = ["seed", "operator", "scenario"]
OPERATORS = ["fedavg", "fedprox", "fedadam"]


def bootstrap(values: np.ndarray, seed: int) -> tuple[float, float, float]:
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    if len(values) == 0:
        return float("nan"), float("nan"), float("nan")
    rng = np.random.default_rng(int(seed))
    draws = values[rng.integers(0, len(values), size=(20_000, len(values)))].mean(axis=1)
    low, high = np.quantile(draws, [0.025, 0.975])
    return float(values.mean()), float(low), float(high)


def exact_sign(values: np.ndarray) -> tuple[int, int, float]:
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values) & (values != 0.0)]
    n = len(values)
    positive = int((values > 0.0).sum())
    if n == 0:
        return positive, n, float("nan")
    extreme = max(positive, n - positive)
    tail = sum(math.comb(n, k) for k in range(extreme, n + 1))
    return positive, n, min(1.0, 2.0 * tail / 2**n)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--result", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    metadata = json.loads((args.result / "metadata.json").read_text(encoding="utf-8"))
    config = metadata["config"]
    if not bool(config["protocol"].get("prospective_natural_crossing", False)):
        raise ValueError("Result is not a prospective natural-crossing study")
    if bool(config["protocol"].get("requires_frozen_manifest", False)) and not bool(
        config["protocol"].get("portable", False)
    ):
        manifest_name = metadata.get("frozen_manifest_path")
        manifest_hash = metadata.get("frozen_manifest_sha256")
        if manifest_name is None or manifest_hash is None:
            raise ValueError("Formal result is not linked to a frozen manifest")
        manifest_path = Path(manifest_name)
        if not manifest_path.exists():
            raise ValueError("Frozen manifest is missing")
        digest = __import__("hashlib").sha256(manifest_path.read_bytes()).hexdigest()
        if digest != manifest_hash:
            raise ValueError("Frozen manifest hash changed")
        payload = json.loads(manifest_path.read_text(encoding="utf-8"))
        current = Path(__file__).resolve()
        expected_digest = next((value for name, value in payload.get("files", {}).items() if Path(name).resolve() == current), None)
        current_digest = __import__("hashlib").sha256(current.read_bytes()).hexdigest()
        if expected_digest != current_digest:
            raise ValueError("Analysis code is not authenticated by the frozen manifest")
    summary = pd.read_csv(args.result / "summary.csv")
    paths = sorted((args.result / "traces").glob("*.csv"))
    traces = pd.concat([pd.read_csv(path) for path in paths], ignore_index=True)
    expected = {
        (int(seed), str(operator), str(scenario["name"]))
        for seed in config["experiment"]["seeds"]
        for operator in config["experiment"]["operators"]
        for scenario in config["experiment"]["scenarios"]
    }
    actual = set(summary[KEY].itertuples(index=False, name=None))
    trace_actual = set(traces[KEY].drop_duplicates().itertuples(index=False, name=None))
    rounds = int(config["experiment"]["rounds"])
    integrity = {
        "summary_jobs": len(summary), "expected_jobs": len(expected),
        "trace_files": len(paths), "duplicate_jobs": int(summary.duplicated(KEY).sum()),
        "summary_matrix_exact": actual == expected,
        "trace_matrix_exact": trace_actual == expected,
        "trace_complete": bool(all(
            frame.sort_values("round")["round"].astype(int).tolist() == list(range(rounds))
            for _, frame in traces.groupby(KEY)
        )),
        "response_overlap_zero": bool(summary["response_overlap"].astype(int).eq(0).all()),
        "natural_decomposition_finite": bool(np.isfinite(summary[[
            "max_decomposition_error", "final_validation_loss",
            "final_validation_accuracy", "validation_loss_auc",
            "validation_accuracy_auc",
        ]].to_numpy(float)).all()),
    }
    integrity["passed"] = bool(
        integrity["summary_jobs"] == integrity["expected_jobs"]
        and integrity["trace_files"] == integrity["expected_jobs"]
        and integrity["duplicate_jobs"] == 0
        and all(value for key, value in integrity.items() if isinstance(value, bool) and key != "passed")
    )
    (args.out / "integrity.json").write_text(json.dumps(integrity, indent=2), encoding="utf-8")
    if not integrity["passed"]:
        raise ValueError("Natural-crossing integrity checks failed")

    threshold = float(config["protocol"]["near_fiber_ratio_threshold"])
    floor = float(config["protocol"]["response_gain_floor"])
    rows: list[dict[str, object]] = []
    for key, frame in traces.groupby(KEY):
        delayed = frame[frame["delayed_clients"].astype(int) > 0].copy()
        delayed["near_fiber_event"] = (
            (delayed["near_fiber"].astype(int) == 1)
        )
        resolved = (
            delayed["natural_task_gain"].abs() >= floor
        ) & (
            delayed["static_task_gain"].abs() >= floor
        )
        crossing = resolved & (delayed["natural_task_gain"] * delayed["static_task_gain"] < 0.0)
        rows.append({
            "seed": int(key[0]), "operator": str(key[1]), "scenario": str(key[2]),
            "delayed_rounds": int(len(delayed)),
            "near_fiber_rounds": int(delayed["near_fiber_event"].sum()),
            "near_fiber_rate": float(delayed["near_fiber_event"].mean()) if len(delayed) else float("nan"),
            "crossing_rounds": int(crossing.sum()),
            "crossing_rate_all_delayed": float(crossing.mean()) if len(delayed) else float("nan"),
            "crossing_rate_near_fiber": float(crossing[delayed["near_fiber_event"]].mean()) if delayed["near_fiber_event"].any() else float("nan"),
            "natural_beneficial_rounds": int((delayed["natural_task_gain"] >= floor).sum()),
            "natural_harmful_rounds": int((delayed["natural_task_gain"] <= -floor).sum()),
            "static_beneficial_rounds": int((delayed["static_task_gain"] >= floor).sum()),
            "static_harmful_rounds": int((delayed["static_task_gain"] <= -floor).sum()),
            "mean_natural_task_gain": float(delayed["natural_task_gain"].mean()),
            "mean_static_task_gain": float(delayed["static_task_gain"].mean()),
            "mean_response_example_ratio": float(summary.loc[
                (summary["seed"].astype(int) == int(key[0]))
                & (summary["operator"].astype(str) == str(key[1]))
                & (summary["scenario"].astype(str) == str(key[2])),
                "response_example_ratio",
            ].iloc[0]),
        })
    units = pd.DataFrame(rows)
    units.to_csv(args.out / "seed_operator_natural_crossing.csv", index=False)
    summary_by_operator = units.groupby("operator").agg({
        "delayed_rounds": "mean", "near_fiber_rate": "mean",
        "crossing_rate_all_delayed": "mean", "crossing_rate_near_fiber": "mean",
        "mean_natural_task_gain": "mean", "mean_static_task_gain": "mean",
        "mean_response_example_ratio": "mean",
    }).reset_index()
    summary_by_operator.to_csv(args.out / "operator_natural_crossing_summary.csv", index=False)

    inference: list[dict[str, object]] = []
    for operator, group in units.groupby("operator"):
        for metric in ["near_fiber_rate", "crossing_rate_all_delayed", "crossing_rate_near_fiber"]:
            values = group[metric].to_numpy(float)
            mean, low, high = bootstrap(values, 2026090101 + len(inference))
            positive, n, p_value = exact_sign(values - 0.0)
            inference.append({
                "operator": operator, "metric": metric, "seeds": int(n),
                "mean": mean, "ci_low": low, "ci_high": high,
                "positive_seeds": positive, "exact_sign_p_vs_zero": p_value,
            })
    inference_frame = pd.DataFrame(inference)
    inference_frame.to_csv(args.out / "operator_inference.csv", index=False)
    report = "# Prospective natural-crossing report\n\n"
    report += f"- Integrity: **{'PASS' if integrity['passed'] else 'FAIL'}**\n"
    report += f"- Near-fiber threshold: rho <= {threshold:.3f}\n"
    report += f"- Response-gain floor: {floor:.6f}\n\n"
    report += "| operator | delayed rounds/seed | near-fiber rate | crossing rate among near-fiber | response ratio |\n| --- | ---: | ---: | ---: | ---: |\n"
    for row in summary_by_operator.itertuples(index=False):
        report += f"| {row.operator} | {row.delayed_rounds:.1f} | {row.near_fiber_rate:.3f} | {row.crossing_rate_near_fiber:.3f} | {row.mean_response_example_ratio:.3%} |\n"
    report += "\nThe main trajectory always committed the natural theta=0 action. Candidate task responses were measured after task-blind candidate construction and did not alter training. Rates use the seed as the independent unit; rounds are within-seed observations.\n"
    (args.out / "NATURAL_CROSSING_PROSPECTIVE_REPORT.md").write_text(report, encoding="utf-8")
    print(report)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
