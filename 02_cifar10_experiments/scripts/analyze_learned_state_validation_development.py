#!/usr/bin/env python3
"""Validate development coverage and freeze finite-step scales for learned-state validation."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import yaml


BOOTSTRAP_SEED = 2026092201


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--result", required=True, type=Path)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    expected_jobs = int(config["protocol"]["expected_jobs"])
    summary = pd.read_csv(args.result / "summary.csv")
    trace_paths = sorted((args.result / "traces").glob("*.csv"))
    if len(summary) != expected_jobs or len(trace_paths) != expected_jobs:
        raise ValueError(
            f"Development completeness failed: summaries={len(summary)}, "
            f"traces={len(trace_paths)}, expected={expected_jobs}"
        )

    late_window = [int(value) for value in config["state_definition"]["late_window"]]
    ce_threshold = float(config["state_definition"]["ce_threshold"])
    accuracy_thresholds = {
        "35": float(config["state_definition"]["primary_accuracy_threshold"]),
        "40": float(config["state_definition"]["sensitivity_accuracy_thresholds"][0]),
        "50": float(config["state_definition"]["sensitivity_accuracy_thresholds"][1]),
    }
    frames: list[pd.DataFrame] = []
    checks_by_job: list[dict[str, object]] = []
    for path in trace_paths:
        frame = pd.read_csv(path)
        required = {
            "seed", "operator", "scenario", "round", "audit_evaluated",
            "decomposition_error", "l0", "lu", "lr", "delta_m", "rho",
            "sx_raw", "control_mu", "validation_loss", "validation_accuracy",
            "validation_examples", "state_qualified_35", "state_qualified_40",
            "state_qualified_50",
        }
        missing = required.difference(frame.columns)
        if missing:
            raise ValueError(f"{path} missing columns: {sorted(missing)}")
        audit = frame[frame["audit_evaluated"].astype(int) == 1].copy()
        late = audit[audit["round"].astype(int).isin(late_window)].copy()
        checkpoint_rows = frame[frame["checkpoint"].astype(int) == 1].copy()
        checks = {
            "round_count": len(frame) == int(config["experiment"]["rounds"]),
            "audit_count": len(audit) == int(config["experiment"]["rounds"]) // int(config["finite_step"]["audit_interval"]),
            "late_window_complete": late["round"].astype(int).tolist() == late_window,
            "finite_audit_values": bool(np.isfinite(audit[["l0", "lu", "lr", "delta_m", "rho", "sx_raw", "control_mu"]].to_numpy(float)).all()),
            "finite_validation_values": bool(np.isfinite(checkpoint_rows[["validation_loss", "validation_accuracy"]].to_numpy(float)).all()),
            "validation_examples_exact": bool((checkpoint_rows["validation_examples"].astype(int) == 5000).all()),
            "decomposition_error": bool((frame["decomposition_error"].abs() <= 1e-5).all()),
            "sync_zero_delta": bool((audit.loc[audit["scenario"] == "sync", "delta_m"].abs() <= 1e-6).all()),
        }
        if not all(checks.values()):
            raise ValueError(f"Development integrity failed for {path.name}: {checks}")
        audit["seed"] = int(frame["seed"].iloc[0])
        audit["operator"] = str(frame["operator"].iloc[0])
        audit["scenario"] = str(frame["scenario"].iloc[0])
        audit["state_qualified_35"] = audit["state_qualified_35"].astype(int)
        audit["state_qualified_40"] = audit["state_qualified_40"].astype(int)
        audit["state_qualified_50"] = audit["state_qualified_50"].astype(int)
        frames.append(audit)
        checks_by_job.append({
            "file": path.name,
            "seed": int(frame["seed"].iloc[0]),
            "operator": str(frame["operator"].iloc[0]),
            "scenario": str(frame["scenario"].iloc[0]),
            **checks,
            "late_35_points": int(late["state_qualified_35"].sum()),
            "late_40_points": int(late["state_qualified_40"].sum()),
            "late_50_points": int(late["state_qualified_50"].sum()),
        })

    all_audit = pd.concat(frames, ignore_index=True)
    delayed_late = all_audit[
        (all_audit["scenario"] == "delayed")
        & all_audit["round"].astype(int).isin(late_window)
    ]
    scales: dict[str, dict[str, float]] = {}
    for operator, group in delayed_late.groupby("operator", sort=True):
        sx = float(np.sqrt(np.mean(np.square(group["sx_raw"].to_numpy(float)))))
        sm = float(np.sqrt(np.mean(np.square(group["control_mu"].to_numpy(float)))))
        if not np.isfinite(sx) or not np.isfinite(sm) or sx <= 1e-12 or sm <= 1e-12:
            raise ValueError(f"Degenerate delayed late scale for {operator}: s_x={sx}, s_M={sm}")
        scales[str(operator)] = {
            "s_x": sx,
            "s_M": sm,
            "n_scale_rows": int(len(group)),
            "scale_source": "development delayed late window; all scheduled rows",
        }

    max_decomposition = float(all_audit["decomposition_error"].abs().max())
    sync_delta = all_audit.loc[all_audit["scenario"] == "sync", "delta_m"].abs()
    max_sync_loss_error = float(sync_delta.max()) if len(sync_delta) else 0.0
    tau_num = float(max(1e-6, 10.0 * max(max_decomposition, max_sync_loss_error)))

    seed_rows: list[dict[str, object]] = []
    for (operator, scenario, seed), group in all_audit.groupby(["operator", "scenario", "seed"], sort=True):
        late = group[group["round"].astype(int).isin(late_window)]
        seed_rows.append({
            "operator": operator,
            "scenario": scenario,
            "seed": int(seed),
            "late_points": int(len(late)),
            "late_qualified_35": int(late["state_qualified_35"].sum()),
            "late_qualified_40": int(late["state_qualified_40"].sum()),
            "late_qualified_50": int(late["state_qualified_50"].sum()),
            "late_35_covered": int((late["state_qualified_35"].sum() >= 4)),
            "mean_validation_accuracy_late": float(late["validation_accuracy"].mean()),
            "mean_validation_loss_late": float(late["validation_loss"].mean()),
        })
    seed_frame = pd.DataFrame(seed_rows)
    paired = seed_frame.pivot_table(index="seed", columns=["operator", "scenario"], values="late_qualified_35")
    if paired.empty:
        paired = pd.DataFrame()

    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "finite_step_scales.json").write_text(json.dumps({
        "protocol": config["protocol"],
        "development_result": str(args.result.resolve()),
        "development_config": str(args.config.resolve()),
        "state_definition": config["state_definition"],
        "late_window": late_window,
        "scales": scales,
        "max_decomposition_error": max_decomposition,
        "max_sync_loss_error": max_sync_loss_error,
        "tau_num": tau_num,
        "ell_values": config["finite_step"]["ell_values"],
        "scale_rows": int(len(delayed_late)),
    }, indent=2) + "\n", encoding="utf-8")
    pd.DataFrame(checks_by_job).to_csv(args.out / "development_checks_by_job.csv", index=False)
    seed_frame.to_csv(args.out / "development_state_seed_summary.csv", index=False)
    (args.out / "FREEZE_DECISION.md").write_text(
        "# Development freeze decision\n\n"
        f"- Development jobs: {expected_jobs}\n"
        f"- Late window: {late_window}\n"
        f"- Primary state rule: accuracy >= {accuracy_thresholds['35']:.2f} and CE < {ce_threshold:.12g} at three consecutive 5-round evaluations\n"
        f"- Delayed late scale rows: {len(delayed_late)}\n"
        f"- Frozen tau_num: {tau_num:.12g}\n"
        "- Scales were computed before formal holdout results and without selecting on B.\n"
        "- Formal execution is permitted only after this file and finite_step_scales.json are preserved.\n",
        encoding="utf-8",
    )
    print(json.dumps({
        "checks_passed": True,
        "scales": scales,
        "tau_num": tau_num,
        "seed_summary": seed_rows,
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
