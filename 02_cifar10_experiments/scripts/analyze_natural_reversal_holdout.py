#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = ROOT / "configs/cifar10_natural_reversal_prospective_holdout.yaml"
TRACE_RE = re.compile(
    r"cifar10_(?P<operator>fedavg|fedprox|fedadam)_pseudo_sham_"
    r"(?P<scenario>.+?)_dose1\.00_seed(?P<seed>\d+)\.csv"
)
CHANNELS = ("stale", "operator", "total")
REQUIRED_COLUMNS = {
    "round",
    "method",
    "operator",
    "scenario",
    "seed",
    "local_epochs",
    "accepted_correction_norm",
    "restoration_applied",
    "partition_hash",
    "selection_hash",
    "schedule_hash",
    "probe_innovation_alignment",
    "probe_message_alignment",
    "probe_operator_alignment",
    "innovation_mean_norm",
    "message_mean_norm",
    "operator_step_norm",
    "local_transverse_energy",
    "received_transverse_energy",
    "staleness_energy",
    "stale_mean_norm",
    "trajectory_control_probe_loss_delta",
    "trajectory_audit_probe_loss_delta",
}


def load_yaml(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def jsonable(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [jsonable(item) for item in value]
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        value = float(value)
    if isinstance(value, float):
        return value if np.isfinite(value) else None
    if isinstance(value, (np.bool_,)):
        return bool(value)
    return value


def bootstrap_mean(values: np.ndarray, *, replicates: int, rng: np.random.Generator) -> tuple[float, float, float]:
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    if not len(values):
        return float("nan"), float("nan"), float("nan")
    indices = rng.integers(0, len(values), size=(replicates, len(values)))
    draws = values[indices].mean(axis=1)
    low, high = np.percentile(draws, [2.5, 97.5])
    return float(values.mean()), float(low), float(high)


def expected_keys(config: dict[str, Any]) -> set[tuple[int, str, str]]:
    experiment = config["experiment"]
    return {
        (int(seed), str(scenario["name"]), str(operator))
        for seed in experiment["seeds"]
        for scenario in experiment["scenarios"]
        for operator in experiment["operators"]
    }


def discover_traces(result_dirs: list[Path]) -> dict[tuple[int, str, str], Path]:
    found: dict[tuple[int, str, str], Path] = {}
    for result_dir in result_dirs:
        for path in sorted((result_dir / "traces").glob("*.csv")):
            match = TRACE_RE.fullmatch(path.name)
            if match is None:
                continue
            key = (int(match["seed"]), str(match["scenario"]), str(match["operator"]))
            if key in found:
                raise ValueError(f"Duplicate formal trajectory for {key}: {found[key]} and {path}")
            found[key] = path
    return found


def read_trace(
    path: Path,
    *,
    key: tuple[int, str, str],
    rounds: int,
    local_epochs: int,
) -> tuple[pd.DataFrame, dict[str, bool]]:
    frame = pd.read_csv(path)
    missing = REQUIRED_COLUMNS.difference(frame.columns)
    if missing:
        raise ValueError(f"{path} is missing required columns: {sorted(missing)}")
    seed, scenario, operator = key
    checks = {
        "round_count": len(frame) == rounds,
        "round_sequence": frame["round"].astype(int).tolist() == list(range(rounds)),
        "identity": bool(
            (frame["seed"].astype(int) == seed).all()
            and (frame["scenario"].astype(str) == scenario).all()
            and (frame["operator"].astype(str) == operator).all()
            and (frame["method"].astype(str) == "pseudo_sham").all()
        ),
        "fixed_local_epochs": bool((frame["local_epochs"].astype(int) == local_epochs).all()),
        "zero_correction": bool(
            np.allclose(frame["accepted_correction_norm"].to_numpy(float), 0.0, atol=1e-12)
            and (frame["restoration_applied"].astype(int) == 0).all()
        ),
        "partition_hash_present": bool(frame["partition_hash"].astype(str).str.len().eq(64).all()),
        "selection_hash_present": bool(frame["selection_hash"].astype(str).str.len().eq(64).all()),
        "schedule_hash_present": bool(frame["schedule_hash"].astype(str).str.len().eq(64).all()),
    }
    numeric = [
        "probe_innovation_alignment",
        "probe_message_alignment",
        "probe_operator_alignment",
        "innovation_mean_norm",
        "message_mean_norm",
        "operator_step_norm",
        "trajectory_control_probe_loss_delta",
        "trajectory_audit_probe_loss_delta",
    ]
    checks["required_numeric_finite"] = bool(
        np.isfinite(frame[numeric].to_numpy(float)).all()
    )
    return frame, checks


def add_reversal_quantities(frame: pd.DataFrame, floor: float) -> pd.DataFrame:
    out = frame.copy()
    out["proj_innovation"] = (
        out["probe_innovation_alignment"].to_numpy(float)
        * out["innovation_mean_norm"].to_numpy(float)
    )
    out["proj_message"] = (
        out["probe_message_alignment"].to_numpy(float)
        * out["message_mean_norm"].to_numpy(float)
    )
    out["proj_operator"] = (
        out["probe_operator_alignment"].to_numpy(float)
        * out["operator_step_norm"].to_numpy(float)
    )
    alignments = {
        "innovation": out["probe_innovation_alignment"].abs() >= floor,
        "message": out["probe_message_alignment"].abs() >= floor,
        "operator": out["probe_operator_alignment"].abs() >= floor,
    }
    pairs = {
        "stale": ("innovation", "message"),
        "operator": ("message", "operator"),
        "total": ("innovation", "operator"),
    }
    for channel, (left, right) in pairs.items():
        resolved = alignments[left] & alignments[right]
        reversal = resolved & (
            np.sign(out[f"proj_{left}"].to_numpy(float))
            != np.sign(out[f"proj_{right}"].to_numpy(float))
        )
        out[f"resolved_{channel}"] = resolved.astype(int)
        out[f"reversal_{channel}"] = reversal.astype(int)
    out["anti_task"] = (
        (out["reversal_total"] == 1)
        & (out["proj_innovation"] > 0.0)
        & (out["proj_operator"] < 0.0)
    ).astype(int)
    out["rescue"] = (
        (out["reversal_total"] == 1)
        & (out["proj_innovation"] < 0.0)
        & (out["proj_operator"] > 0.0)
    ).astype(int)
    out["relative_centered_gap"] = (
        (out["received_transverse_energy"] - out["local_transverse_energy"]).abs()
        / out["local_transverse_energy"].clip(lower=1e-12)
    )
    out["stale_transverse_energy"] = (
        out["staleness_energy"] - out["stale_mean_norm"].pow(2)
    ).clip(lower=0.0)
    out["relative_fiber_residual"] = (
        np.sqrt(out["stale_transverse_energy"])
        / np.sqrt(out["local_transverse_energy"].clip(lower=0.0)).clip(lower=1e-12)
    )
    out["stale_common_energy_fraction"] = (
        out["stale_mean_norm"].pow(2)
        / out["staleness_energy"].replace(0.0, np.nan)
    )
    return out


def seed_rates(rounds: pd.DataFrame, floor: float) -> pd.DataFrame:
    frame = add_reversal_quantities(rounds, floor)
    rows: list[dict[str, Any]] = []
    for (seed, scenario, operator), group in frame.groupby(["seed", "scenario", "operator"]):
        for channel in CHANNELS:
            resolved = int(group[f"resolved_{channel}"].sum())
            events = int(group[f"reversal_{channel}"].sum())
            rows.append({
                "floor": floor,
                "seed": int(seed),
                "scenario": str(scenario),
                "operator": str(operator),
                "channel": channel,
                "resolved_rounds": resolved,
                "events": events,
                "rate": events / resolved if resolved else float("nan"),
            })
    return pd.DataFrame(rows)


def summarize_rates(rates: pd.DataFrame, *, replicates: int, rng: np.random.Generator) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for (floor, operator, scenario, channel), group in rates.groupby(
        ["floor", "operator", "scenario", "channel"]
    ):
        values = group["rate"].to_numpy(float)
        mean, low, high = bootstrap_mean(values, replicates=replicates, rng=rng)
        rows.append({
            "floor": float(floor),
            "operator": str(operator),
            "scenario": str(scenario),
            "channel": str(channel),
            "seeds": int(group["seed"].nunique()),
            "mean_rate": mean,
            "ci_low": low,
            "ci_high": high,
            "positive_seeds": int((values > 0.0).sum()),
            "resolved_rounds": int(group["resolved_rounds"].sum()),
            "events": int(group["events"].sum()),
        })
    return pd.DataFrame(rows)


def pooled_zero_delay_operator_rates(
    rates: pd.DataFrame, zero_delay_scenarios: tuple[str, ...]
) -> pd.DataFrame:
    sub = rates[
        (rates["channel"] == "operator")
        & rates["scenario"].isin(zero_delay_scenarios)
    ]
    pooled = (
        sub.groupby(["floor", "seed", "operator"], as_index=False)
        .agg(resolved_rounds=("resolved_rounds", "sum"), events=("events", "sum"))
    )
    pooled["rate"] = pooled["events"] / pooled["resolved_rounds"].replace(0, np.nan)
    return pooled


def directional_audit(rounds: pd.DataFrame, floor: float, *, replicates: int, rng: np.random.Generator) -> tuple[pd.DataFrame, dict[str, Any]]:
    frame = add_reversal_quantities(rounds, floor)
    cell_records: list[dict[str, Any]] = []
    for (seed, operator, scenario), group in frame.groupby(["seed", "operator", "scenario"]):
        for label in ("anti_task", "rescue"):
            events = group[group[label] == 1]
            if len(events):
                cell_records.append({
                    "seed": int(seed),
                    "operator": str(operator),
                    "scenario": str(scenario),
                    "direction": label,
                    "events": int(len(events)),
                    "audit_delta": float(events["trajectory_audit_probe_loss_delta"].mean()),
                })
    cells = pd.DataFrame(cell_records)
    if len(cells):
        aggregated = (
            cells.groupby(["seed", "operator", "direction"], as_index=False)
            .agg(audit_delta=("audit_delta", "mean"), events=("events", "sum"))
        )
        audit_wide = aggregated.pivot(
            index=["seed", "operator"], columns="direction", values="audit_delta"
        )
        event_wide = aggregated.pivot(
            index=["seed", "operator"], columns="direction", values="events"
        )
        per_seed = audit_wide.join(event_wide, lsuffix="_audit_delta", rsuffix="_events").reset_index()
        for label in ("anti_task", "rescue"):
            for suffix in ("audit_delta", "events"):
                column = f"{label}_{suffix}"
                if column not in per_seed:
                    per_seed[column] = float("nan")
    else:
        per_seed = pd.DataFrame(columns=[
            "seed",
            "operator",
            "anti_task_audit_delta",
            "rescue_audit_delta",
            "anti_task_events",
            "rescue_events",
        ])
    paired = per_seed[
        (per_seed["operator"] == "fedadam")
    ].dropna(subset=["anti_task_audit_delta", "rescue_audit_delta"]).copy()
    paired["anti_minus_rescue"] = (
        paired["anti_task_audit_delta"] - paired["rescue_audit_delta"]
    )
    summary: dict[str, Any] = {
        "anti_task_events": int(frame["anti_task"].sum()),
        "rescue_events": int(frame["rescue"].sum()),
        "paired_operator": "fedadam",
        "paired_seeds": int(len(paired)),
        "paired_anti_task_events": int(paired["anti_task_events"].sum()),
        "paired_rescue_events": int(paired["rescue_events"].sum()),
    }
    values = {
        column: paired[column].to_numpy(float)
        for column in (
            "anti_task_audit_delta",
            "rescue_audit_delta",
            "anti_minus_rescue",
        )
    }
    draws = rng.integers(0, len(paired), size=(replicates, len(paired)))
    for column, vector in values.items():
        bootstrap = vector[draws].mean(axis=1)
        low, high = np.percentile(bootstrap, [2.5, 97.5])
        summary[column] = {
            "mean": float(vector.mean()),
            "ci95": [float(low), float(high)],
            "positive_seeds": int((vector > 0.0).sum()),
            "negative_seeds": int((vector < 0.0).sum()),
        }
    positive = int((paired["anti_minus_rescue"] > 0.0).sum())
    if positive in (0, len(paired)):
        summary["anti_minus_rescue"]["two_sided_exact_sign_p"] = float(
            2.0 / (2 ** len(paired))
        )
    return per_seed, summary


def paired_delay_effects(
    rates: pd.DataFrame,
    pairs: list[tuple[str, str]],
    *,
    replicates: int,
    rng: np.random.Generator,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    seed_rows: list[pd.DataFrame] = []
    summary_rows: list[dict[str, Any]] = []
    for synchronized, delayed in pairs:
        for (floor, operator, channel), group in rates[
            rates["scenario"].isin([synchronized, delayed])
        ].groupby(["floor", "operator", "channel"]):
            pivot = group.pivot(index="seed", columns="scenario", values="rate")
            if synchronized not in pivot or delayed not in pivot:
                continue
            contrast = (pivot[delayed] - pivot[synchronized]).rename("delayed_minus_sync")
            table = contrast.reset_index()
            table["floor"] = float(floor)
            table["operator"] = str(operator)
            table["channel"] = str(channel)
            table["synchronized_scenario"] = synchronized
            table["delayed_scenario"] = delayed
            seed_rows.append(table)
            mean, low, high = bootstrap_mean(
                contrast.to_numpy(float), replicates=replicates, rng=rng
            )
            summary_rows.append({
                "floor": float(floor),
                "operator": str(operator),
                "channel": str(channel),
                "synchronized_scenario": synchronized,
                "delayed_scenario": delayed,
                "seeds": int(contrast.notna().sum()),
                "mean_difference": mean,
                "ci_low": low,
                "ci_high": high,
                "positive_seeds": int((contrast > 0.0).sum()),
            })
    seed_frame = pd.concat(seed_rows, ignore_index=True) if seed_rows else pd.DataFrame()
    return seed_frame, pd.DataFrame(summary_rows)


def make_figure(
    rates_summary: pd.DataFrame,
    directional: pd.DataFrame,
    *,
    floor: float,
    output: Path,
) -> None:
    colors = {"fedavg": "#277DA1", "fedprox": "#43AA8B", "fedadam": "#F3722C"}
    scenarios = ["moderate_sync", "moderate_delayed", "strong_sync", "strong_delayed"]
    labels = ["Moderate\n0 delay", "Moderate\ndelay <=2", "Strong\n0 delay", "Strong\ndelay <=2"]
    fig, axes = plt.subplots(1, 3, figsize=(10.2, 3.0))
    for axis, channel, title in zip(
        axes[:2], ("stale", "operator"), ("Stale-channel reversal", "Operator-channel reversal")
    ):
        data = rates_summary[(rates_summary["floor"] == floor) & (rates_summary["channel"] == channel)]
        for operator in ("fedavg", "fedprox", "fedadam"):
            group = data[data["operator"] == operator].set_index("scenario").reindex(scenarios)
            x = np.arange(len(scenarios), dtype=float)
            y = group["mean_rate"].to_numpy(float)
            low = group["ci_low"].to_numpy(float)
            high = group["ci_high"].to_numpy(float)
            axis.plot(x, y, marker="o", linewidth=1.6, markersize=4.5, color=colors[operator], label=operator)
            axis.fill_between(x, low, high, color=colors[operator], alpha=0.13, linewidth=0)
        axis.set_xticks(np.arange(len(labels)), labels, fontsize=7)
        axis.set_ylabel("Resolved-round rate", fontsize=8)
        axis.set_title(title, fontsize=9)
        axis.spines[["top", "right"]].set_visible(False)
        axis.tick_params(labelsize=7)
    axes[0].legend(frameon=False, fontsize=7, loc="upper left")

    paired = directional[
        directional["operator"] == "fedadam"
    ].dropna(subset=["anti_task_audit_delta", "rescue_audit_delta"])
    for _, row in paired.iterrows():
        color = colors.get(str(row["operator"]), "#777777")
        axes[2].plot(
            [0, 1],
            [row["rescue_audit_delta"], row["anti_task_audit_delta"]],
            color=color,
            alpha=0.35,
            linewidth=0.9,
        )
        axes[2].scatter(
            [0, 1],
            [row["rescue_audit_delta"], row["anti_task_audit_delta"]],
            color=color,
            alpha=0.7,
            s=15,
        )
    axes[2].axhline(0.0, color="#555555", linewidth=0.8, linestyle="--")
    axes[2].set_xticks([0, 1], ["Rescue", "Anti-task"], fontsize=8)
    axes[2].set_ylabel("Independent audit loss change", fontsize=8)
    axes[2].set_title("Direction-conditioned response", fontsize=9)
    axes[2].spines[["top", "right"]].set_visible(False)
    axes[2].tick_params(labelsize=7)
    fig.tight_layout(w_pad=1.6)
    fig.savefig(output / "natural_reversal_holdout.png", dpi=240)
    fig.savefig(output / "natural_reversal_holdout.pdf")
    plt.close(fig)


def main() -> int:
    parser = argparse.ArgumentParser(description="Analyze the prospective natural-reversal holdout.")
    parser.add_argument("--result", nargs="+", required=True, type=Path)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()

    config = load_yaml(args.config)
    protocol = config["protocol"]
    formal_keys = expected_keys(config)
    found = discover_traces(args.result)
    unexpected = sorted(set(found).difference(formal_keys))
    missing = sorted(formal_keys.difference(found))
    if unexpected:
        raise ValueError(f"Unexpected formal trajectories: {unexpected[:10]}")

    args.out.mkdir(parents=True, exist_ok=True)
    integrity_rows: list[dict[str, Any]] = []
    frames: list[pd.DataFrame] = []
    for key, path in sorted(found.items()):
        frame, checks = read_trace(
            path,
            key=key,
            rounds=int(config["experiment"]["rounds"]),
            local_epochs=int(config["experiment"]["local_epochs"]),
        )
        frame = frame.copy(deep=True)
        frame["source_path"] = str(path)
        frames.append(frame)
        integrity_rows.append({
            "seed": key[0],
            "scenario": key[1],
            "operator": key[2],
            "path": str(path),
            **checks,
        })

    integrity_frame = pd.DataFrame(integrity_rows)
    integrity_frame.to_csv(args.out / "trajectory_integrity.csv", index=False)
    complete_matrix = not missing and len(found) == int(protocol["expected_jobs"])
    required_checks = [
            "round_count",
            "round_sequence",
            "identity",
            "fixed_local_epochs",
            "zero_correction",
            "partition_hash_present",
            "selection_hash_present",
            "schedule_hash_present",
            "required_numeric_finite",
    ]
    per_trace_checks = bool(
        len(integrity_frame)
        and integrity_frame[required_checks].to_numpy(dtype=bool).all()
    )

    if frames:
        all_rounds = pd.concat(frames, ignore_index=True)
        hash_counts = (
            all_rounds.groupby(["seed", "scenario", "round"])["schedule_hash"]
            .nunique()
        )
        schedules_match = bool((hash_counts == 1).all())
        matched_partitions = True
        matched_selections = True
        for synchronized, delayed in protocol.get("matched_scenario_pairs", []):
            pair_frame = all_rounds[
                all_rounds["scenario"].isin([str(synchronized), str(delayed)])
            ]
            partition_counts = pair_frame.groupby("seed")["partition_hash"].nunique()
            selection_counts = pair_frame.groupby(["seed", "round"])["selection_hash"].nunique()
            matched_partitions = bool(matched_partitions and (partition_counts == 1).all())
            matched_selections = bool(matched_selections and (selection_counts == 1).all())
    else:
        all_rounds = pd.DataFrame()
        schedules_match = False
        matched_partitions = False
        matched_selections = False

    integrity = {
        "status": "complete" if (
            complete_matrix
            and per_trace_checks
            and schedules_match
            and matched_partitions
            and matched_selections
        ) else "incomplete",
        "expected_trajectories": int(protocol["expected_jobs"]),
        "found_trajectories": int(len(found)),
        "missing_trajectories": [list(value) for value in missing],
        "unexpected_trajectories": [list(value) for value in unexpected],
        "per_trace_checks_passed": per_trace_checks,
        "required_checks": required_checks,
        "cross_operator_schedules_match": schedules_match,
        "pressure_pair_partitions_match": matched_partitions,
        "pressure_pair_client_selections_match": matched_selections,
        "formal_seeds": [int(value) for value in config["experiment"]["seeds"]],
        "development_seed_excluded": int(protocol["development_seed"]) not in set(config["experiment"]["seeds"]),
    }
    (args.out / "integrity.json").write_text(
        json.dumps(jsonable(integrity), indent=2), encoding="utf-8"
    )

    if all_rounds.empty:
        verdict = {"status": "INCOMPLETE", "integrity": integrity}
        (args.out / "formal_verdict.json").write_text(json.dumps(verdict, indent=2), encoding="utf-8")
        print(json.dumps(verdict, indent=2))
        return 0

    floors = [float(value) for value in protocol["sensitivity_alignment_floors"]]
    rate_frames = [seed_rates(all_rounds, floor) for floor in floors]
    rates = pd.concat(rate_frames, ignore_index=True)
    rates.to_csv(args.out / "seed_channel_rates.csv", index=False)
    rng = np.random.default_rng(int(protocol["bootstrap_seed"]))
    replicates = int(protocol["bootstrap_replicates"])
    rate_summary = summarize_rates(rates, replicates=replicates, rng=rng)
    rate_summary.to_csv(args.out / "channel_rate_inference.csv", index=False)
    matched_pairs = [
        (str(pair[0]), str(pair[1]))
        for pair in protocol.get("matched_scenario_pairs", [])
    ]
    delay_seed, delay_summary = paired_delay_effects(
        rates, matched_pairs, replicates=replicates, rng=rng
    )
    delay_seed.to_csv(args.out / "seed_paired_delay_effects.csv", index=False)
    delay_summary.to_csv(args.out / "paired_delay_effect_inference.csv", index=False)

    primary_floor = float(protocol["primary_alignment_floor"])
    primary_rounds = add_reversal_quantities(all_rounds, primary_floor)
    primary_columns = [
        "round",
        "seed",
        "scenario",
        "operator",
        "schedule_hash",
        "probe_innovation_alignment",
        "probe_message_alignment",
        "probe_operator_alignment",
        "proj_innovation",
        "proj_message",
        "proj_operator",
        "resolved_stale",
        "reversal_stale",
        "resolved_operator",
        "reversal_operator",
        "resolved_total",
        "reversal_total",
        "anti_task",
        "rescue",
        "relative_centered_gap",
        "stale_transverse_energy",
        "relative_fiber_residual",
        "stale_common_energy_fraction",
        "trajectory_control_probe_loss_delta",
        "trajectory_audit_probe_loss_delta",
        "source_path",
    ]
    primary_rounds[primary_columns].to_csv(
        args.out / "primary_round_events.csv", index=False
    )
    centered_gap_rows: list[dict[str, Any]] = []
    for (seed, operator, scenario), group in primary_rounds.groupby(
        ["seed", "operator", "scenario"]
    ):
        reversal = group[group["reversal_total"] == 1]["relative_centered_gap"]
        reversal_residual = group[group["reversal_total"] == 1]["relative_fiber_residual"]
        stale_reversal_residual = group[group["reversal_stale"] == 1]["relative_fiber_residual"]
        stale_reversal_common = group[group["reversal_stale"] == 1]["stale_common_energy_fraction"]
        nonreversal = group[
            (group["resolved_total"] == 1) & (group["reversal_total"] == 0)
        ]["relative_centered_gap"]
        centered_gap_rows.append({
            "seed": int(seed),
            "operator": str(operator),
            "scenario": str(scenario),
            "reversal_rounds": int(len(reversal)),
            "median_gap_reversal": float(reversal.median()) if len(reversal) else float("nan"),
            "median_gap_nonreversal": float(nonreversal.median()) if len(nonreversal) else float("nan"),
            "median_fiber_residual_total_reversal": (
                float(reversal_residual.median()) if len(reversal_residual) else float("nan")
            ),
            "stale_reversal_rounds": int(len(stale_reversal_residual)),
            "median_fiber_residual_stale_reversal": (
                float(stale_reversal_residual.median())
                if len(stale_reversal_residual) else float("nan")
            ),
            "median_stale_common_energy_fraction": (
                float(stale_reversal_common.median())
                if len(stale_reversal_common) else float("nan")
            ),
        })
    pd.DataFrame(centered_gap_rows).to_csv(
        args.out / "seed_centered_gap.csv", index=False
    )
    residual_rows: list[dict[str, Any]] = []
    for event_name, event_column in (
        ("total_reversal", "reversal_total"),
        ("stale_reversal", "reversal_stale"),
    ):
        events = primary_rounds[primary_rounds[event_column] == 1]
        for (operator, scenario), group in events.groupby(["operator", "scenario"]):
            residual_rows.append({
                "event": event_name,
                "operator": str(operator),
                "scenario": str(scenario),
                "round_events": int(len(group)),
                "median_relative_centered_energy_gap": float(
                    group["relative_centered_gap"].median()
                ),
                "median_relative_fiber_residual": float(
                    group["relative_fiber_residual"].median()
                ),
                "q25_relative_fiber_residual": float(
                    group["relative_fiber_residual"].quantile(0.25)
                ),
                "q75_relative_fiber_residual": float(
                    group["relative_fiber_residual"].quantile(0.75)
                ),
                "median_stale_common_energy_fraction": float(
                    group["stale_common_energy_fraction"].median()
                ),
            })
    pd.DataFrame(residual_rows).to_csv(
        args.out / "fiber_residual_summary.csv", index=False
    )
    directional, directional_summary = directional_audit(
        all_rounds,
        primary_floor,
        replicates=replicates,
        rng=np.random.default_rng(int(protocol["bootstrap_seed"])),
    )
    directional.to_csv(args.out / "seed_operator_directional_audit.csv", index=False)

    primary_rates = rates[rates["floor"] == primary_floor]
    primary_summary = rate_summary[rate_summary["floor"] == primary_floor]
    configured_zero_delay = tuple(
        scenario["name"]
        for scenario in config["experiment"]["scenarios"]
        if int(scenario.get("delay", 0)) == 0
    )
    configured_delayed = tuple(
        scenario["name"]
        for scenario in config["experiment"]["scenarios"]
        if int(scenario.get("delay", 0)) > 0
    )
    pooled_operator = pooled_zero_delay_operator_rates(rates, configured_zero_delay)
    pooled_operator.to_csv(args.out / "zero_delay_operator_rates.csv", index=False)
    stale_zero = primary_rates[
        (primary_rates["channel"] == "stale")
        & primary_rates["scenario"].isin(configured_zero_delay)
    ]
    h1_expected = (
        len(config["experiment"]["operators"])
        * len(configured_zero_delay)
        * len(config["experiment"]["seeds"])
    )
    h1 = bool(len(stale_zero) == h1_expected and stale_zero["events"].sum() == 0)

    h2_details: list[dict[str, Any]] = []
    h3_details: list[dict[str, Any]] = []
    minimum_positive_seeds = int(protocol.get("minimum_positive_seeds", 8))
    for operator in ("fedavg", "fedprox", "fedadam"):
        for delayed_scenario in configured_delayed:
            stale_row = primary_summary[
                (primary_summary["operator"] == operator)
                & (primary_summary["scenario"] == delayed_scenario)
                & (primary_summary["channel"] == "stale")
            ].iloc[0]
            h2_details.append({
                "operator": operator,
                "scenario": delayed_scenario,
                "ci_low": float(stale_row["ci_low"]),
                "positive_seeds": int(stale_row["positive_seeds"]),
                "passed": bool(
                    stale_row["ci_low"] > 0.0
                    and stale_row["positive_seeds"] >= minimum_positive_seeds
                ),
            })
        total_row = primary_summary[
            (primary_summary["operator"] == operator)
            & (primary_summary["scenario"] == "strong_delayed")
            & (primary_summary["channel"] == "total")
        ].iloc[0]
        h3_details.append({
            "operator": operator,
            "ci_low": float(total_row["ci_low"]),
            "positive_seeds": int(total_row["positive_seeds"]),
            "passed": bool(total_row["ci_low"] > 0.0),
        })
    h2 = all(item["passed"] for item in h2_details)
    h3 = all(item["passed"] for item in h3_details)

    fedadam_zero = pooled_operator[
        (pooled_operator["floor"] == primary_floor)
        & (pooled_operator["operator"] == "fedadam")
    ]
    fedadam_mean, fedadam_low, fedadam_high = bootstrap_mean(
        fedadam_zero["rate"].to_numpy(float), replicates=replicates, rng=rng
    )
    fedadam_positive = int((fedadam_zero["rate"] > 0.0).sum())
    structural_operator = pooled_operator[
        (pooled_operator["floor"] == primary_floor)
        & pooled_operator["operator"].isin(["fedavg", "fedprox"])
    ]
    h4 = bool(
        fedadam_low > 0.0
        and fedadam_positive >= minimum_positive_seeds
        and structural_operator["events"].sum() == 0
    )

    integrity_pass = integrity["status"] == "complete"
    verdict = {
        "status": "PASS" if integrity_pass and h1 and h2 and h3 and h4 else (
            "FAIL" if integrity_pass else "INCOMPLETE"
        ),
        "independent_unit": "seed",
        "alignment_floor": primary_floor,
        "integrity": integrity,
        "primary_claims": {
            "structural_zero_delay_stale_control": {"passed": h1},
            "delayed_stale_channel": {"passed": h2, "operators": h2_details},
            "strong_delay_total_reversal": {"passed": h3, "operators": h3_details},
            "zero_delay_fedadam_operator_channel": {
                "passed": h4,
                "mean_rate": fedadam_mean,
                "ci95": [fedadam_low, fedadam_high],
                "positive_seeds": fedadam_positive,
                "fedavg_fedprox_operator_events": int(structural_operator["events"].sum()),
            },
        },
        "secondary_directional_audit": directional_summary,
        "descriptive_fiber_residual": {
            "definition": (
                "sqrt(staleness_energy-stale_mean_norm^2) / "
                "sqrt(local_transverse_energy)"
            ),
            "total_reversal_events": int(primary_rounds["reversal_total"].sum()),
            "total_reversal_median": float(
                primary_rounds.loc[
                    primary_rounds["reversal_total"] == 1,
                    "relative_fiber_residual",
                ].median()
            ),
            "stale_reversal_events": int(primary_rounds["reversal_stale"].sum()),
            "stale_reversal_median": float(
                primary_rounds.loc[
                    primary_rounds["reversal_stale"] == 1,
                    "relative_fiber_residual",
                ].median()
            ),
            "interpretation": (
                "This is the exact normalized transverse stale residual. The relative "
                "centered-energy difference is not a distance to the observation fiber."
            ),
        },
        "interpretation_boundary": (
            "Rates are conditional on the frozen CIFAR10 protocol and simulated delay process; "
            "they are not deployment-wide prevalence estimates or causal operator comparisons."
        ),
    }
    (args.out / "formal_verdict.json").write_text(
        json.dumps(jsonable(verdict), indent=2), encoding="utf-8"
    )

    make_figure(rate_summary, directional, floor=primary_floor, output=args.out)

    report = [
        "# Prospective Natural-Reversal Holdout Report",
        "",
        f"- Formal verdict: **{verdict['status']}**",
        f"- Complete trajectories: {len(found)}/{protocol['expected_jobs']}",
        f"- Independent units: {len(config['experiment']['seeds'])} seeds",
        f"- Primary alignment floor: {primary_floor}",
        "- Task outcomes used to define reversals: no",
        "",
        "## Primary claims",
        "",
        f"- Structural zero-delay stale control: {'PASS' if h1 else 'FAIL'}",
        f"- Delayed stale channel across all operators: {'PASS' if h2 else 'FAIL'}",
        f"- Strong-delay total reversal across all operators: {'PASS' if h3 else 'FAIL'}",
        f"- Zero-delay FedAdam operator channel: {'PASS' if h4 else 'FAIL'}",
        "",
        "## Directional accounting",
        "",
        f"- Anti-task total reversals: {directional_summary['anti_task_events']}",
        f"- Rescue total reversals: {directional_summary['rescue_events']}",
        f"- Paired directional operator: {directional_summary['paired_operator']}",
        f"- Paired directional seeds: {directional_summary['paired_seeds']}",
        f"- Anti-task audit loss change: "
        f"{directional_summary['anti_task_audit_delta']['mean']:+.6f} "
        f"[{directional_summary['anti_task_audit_delta']['ci95'][0]:+.6f}, "
        f"{directional_summary['anti_task_audit_delta']['ci95'][1]:+.6f}]",
        f"- Rescue audit loss change: "
        f"{directional_summary['rescue_audit_delta']['mean']:+.6f} "
        f"[{directional_summary['rescue_audit_delta']['ci95'][0]:+.6f}, "
        f"{directional_summary['rescue_audit_delta']['ci95'][1]:+.6f}]",
        f"- Paired anti-task minus rescue: "
        f"{directional_summary['anti_minus_rescue']['mean']:+.6f} "
        f"[{directional_summary['anti_minus_rescue']['ci95'][0]:+.6f}, "
        f"{directional_summary['anti_minus_rescue']['ci95'][1]:+.6f}]",
        f"- Positive paired seed effects: "
        f"{directional_summary['anti_minus_rescue']['positive_seeds']}/"
        f"{directional_summary['paired_seeds']}",
        "",
        "## Exact stale decomposition diagnostic",
        "",
        f"- Total-reversal median normalized transverse stale residual: "
        f"{verdict['descriptive_fiber_residual']['total_reversal_median']:.6f}",
        f"- Stale-reversal median normalized transverse stale residual: "
        f"{verdict['descriptive_fiber_residual']['stale_reversal_median']:.6f}",
        "- The earlier relative centered-energy gap is a scalar summary, not a fiber distance.",
        "",
        "Rates are protocol-conditioned. Anti-task and rescue events are reported together; "
        "reversal occurrence is not equated with harm.",
    ]
    (args.out / "NATURAL_REVERSAL_HOLDOUT_REPORT.md").write_text(
        "\n".join(report) + "\n", encoding="utf-8"
    )
    print(json.dumps(jsonable(verdict), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
