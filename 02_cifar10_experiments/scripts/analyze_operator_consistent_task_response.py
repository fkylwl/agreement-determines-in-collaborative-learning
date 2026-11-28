#!/usr/bin/env python3
from __future__ import annotations

import argparse
import itertools
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


KEY = ["seed", "operator", "scenario", "arm"]
BASE_KEY = ["seed", "operator", "scenario"]
def bootstrap_interval(values: np.ndarray, *, replicates: int, seed: int) -> tuple[float, float]:
    array = np.asarray(values, dtype=float)
    rng = np.random.default_rng(int(seed))
    draws = rng.choice(array, size=(int(replicates), len(array)), replace=True).mean(axis=1)
    low, high = np.quantile(draws, [0.025, 0.975])
    return float(low), float(high)


def exact_sign_flip_p(values: np.ndarray) -> float:
    array = np.asarray(values, dtype=float)
    if len(array) > 20:
        raise ValueError("Exact sign-flip test supports at most 20 units")
    observed = abs(float(array.mean()))
    extreme = 0
    for signs in itertools.product((-1.0, 1.0), repeat=len(array)):
        statistic = abs(float(np.mean(array * np.asarray(signs))))
        extreme += int(statistic >= observed - 1e-15)
    return float(extreme / (2 ** len(array)))


def parse_numbers(value: object) -> np.ndarray:
    return np.asarray(json.loads(str(value)), dtype=float)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--result", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    metadata = json.loads((args.result / "metadata.json").read_text(encoding="utf-8"))
    config = metadata["config"]
    summary = pd.read_csv(args.result / "summary.csv")
    trace_paths = sorted((args.result / "traces").glob("*.csv"))
    if not trace_paths:
        raise FileNotFoundError("Operator-consistent response traces are missing")
    traces = pd.concat([pd.read_csv(path) for path in trace_paths], ignore_index=True)
    experiment = config["experiment"]
    arms = [str(value) for value in experiment["arms"]]
    if len(arms) != 4 or arms[:2] != ["natural", "static_longitudinal"]:
        raise ValueError("Analysis requires natural, static, blind, and response arms")
    blind_matches = [arm for arm in arms if arm.startswith("task_blind")]
    response_matches = [arm for arm in arms if arm.startswith("task_response")]
    if len(blind_matches) != 1 or len(response_matches) != 1:
        raise ValueError("Exactly one task-blind and one task-response arm are required")
    blind_arm = blind_matches[0]
    response_arm = response_matches[0]
    operators = [str(value) for value in experiment["operators"]]
    scenarios = [str(value["name"]) for value in experiment["scenarios"]]
    expected = {
        (int(seed), operator, scenario, arm)
        for seed in experiment["seeds"]
        for operator in operators
        for scenario in scenarios
        for arm in arms
    }
    rounds = int(experiment["rounds"])
    clients = int(config["partition"]["clients"])
    cfg = config["operator_consistent_task_response"]
    samples = int(cfg["samples_per_client"])
    response_arms = {blind_arm, response_arm}
    response_traces = traces[traces["arm"].isin(response_arms)]
    atol = float(config["protocol"].get("integrity_atol", 5e-5))
    stage = str(config["protocol"]["stage"]).lower()
    expected_response_examples = rounds * clients * samples * 2
    schedule_shared = all(
        frame["schedule_hash"].nunique() == 1
        for _, frame in traces.groupby(BASE_KEY + ["round"])
    )
    response_blocks_shared = all(
        frame["response_block_sha256"].nunique() == 1
        for _, frame in response_traces.groupby(BASE_KEY + ["round"])
    )
    response_values_finite = all(
        np.isfinite(parse_numbers(value)).all()
        for column in ["response_means_json", "response_ses_json", "response_lcbs_json"]
        for value in response_traces[column]
    )
    finite_summary = [
        "final_validation_loss", "final_validation_accuracy",
        "validation_loss_auc", "validation_accuracy_auc",
        "mean_selected_alpha", "nonzero_alpha_rounds", "alpha_switches",
        "max_centered_geometry_error", "max_common_shift_spread",
        "max_target_mean_error", "max_step_replay_error",
    ]
    integrity: dict[str, Any] = {
        "jobs": int(len(summary)),
        "expected_jobs": int(len(expected)),
        "duplicate_jobs": int(summary.duplicated(KEY).sum()),
        "summary_matrix_exact": set(map(tuple, summary[KEY].itertuples(index=False, name=None))) == expected,
        "trace_matrix_exact": set(map(tuple, traces[KEY].drop_duplicates().itertuples(index=False, name=None))) == expected,
        "trace_files": int(len(trace_paths)),
        "trace_complete": bool(all(
            frame.sort_values("round")["round"].astype(int).tolist() == list(range(rounds))
            for _, frame in traces.groupby(KEY)
        )),
        "partition_shared_across_arms": bool(all(
            frame["partition_hash"].nunique() == 1 for _, frame in summary.groupby(BASE_KEY)
        )),
        "schedule_shared_across_arms": bool(schedule_shared),
        "initial_model_shared_across_arms": bool(all(
            frame["initial_model_sha256"].nunique() == 1 for _, frame in summary.groupby(BASE_KEY)
        )),
        "response_partition_shared_across_arms": bool(all(
            frame["response_partition_sha256"].nunique() == 1 for _, frame in summary.groupby(BASE_KEY)
        )),
        "response_overlap_zero": bool(summary["response_overlap"].astype(int).eq(0).all()),
        "response_blocks_shared_between_matched_arms": bool(response_blocks_shared),
        "task_response_uses_response": bool(
            traces[traces["arm"] == response_arm]
            ["selection_used_response"].astype(int).eq(1).all()
        ),
        "task_blind_ignores_response": bool(
            traces[traces["arm"] == blind_arm]
            ["selection_used_response"].astype(int).eq(0).all()
        ),
        "response_values_finite": bool(response_values_finite),
        "response_example_accounting": bool(
            summary[summary["arm"].isin(response_arms)]
            ["total_response_examples"].astype(int).eq(expected_response_examples).all()
        ),
        "response_compute_matched": bool(all(
            frame["total_response_examples"].nunique() == 1
            and frame["total_response_upload_bits"].nunique() == 1
            and frame["total_candidate_payload_bits"].nunique() == 1
            for _, frame in summary[summary["arm"].isin(response_arms)].groupby(BASE_KEY)
        )),
        "local_compute_shared": bool(all(
            frame["total_local_steps"].nunique() == 1
            and frame["total_local_examples"].nunique() == 1
            for _, frame in summary.groupby(BASE_KEY)
        )),
        "centered_geometry_preserved": bool(summary["max_centered_geometry_error"].max() <= atol),
        "correction_is_common": bool(summary["max_common_shift_spread"].max() <= atol),
        "candidate_mean_exact": bool(summary["max_target_mean_error"].max() <= atol),
        "native_step_replay_exact": bool(summary["max_step_replay_error"].max() <= atol),
        "development_test_redacted": bool(
            stage != "development" or (
                summary["test_outcomes_recorded"].astype(int).eq(0).all()
                and summary[["final_test_loss", "final_test_accuracy"]].isna().all().all()
            )
        ),
        "finite_summary": bool(np.isfinite(summary[finite_summary].to_numpy(float)).all()),
        "max_centered_geometry_error": float(summary["max_centered_geometry_error"].max()),
        "max_common_shift_spread": float(summary["max_common_shift_spread"].max()),
        "max_target_mean_error": float(summary["max_target_mean_error"].max()),
        "max_step_replay_error": float(summary["max_step_replay_error"].max()),
    }
    integrity["passed"] = bool(
        integrity["jobs"] == integrity["expected_jobs"]
        and integrity["duplicate_jobs"] == 0
        and integrity["trace_files"] == integrity["expected_jobs"]
        and all(value for key, value in integrity.items() if isinstance(value, bool) and key != "passed")
    )
    (args.out / "integrity.json").write_text(json.dumps(integrity, indent=2), encoding="utf-8")
    if not integrity["passed"]:
        raise ValueError("Operator-consistent task-response integrity checks failed")

    indexed = summary.set_index(KEY)
    rows: list[dict[str, Any]] = []
    for seed in experiment["seeds"]:
        for operator in operators:
            for scenario in scenarios:
                base = (int(seed), operator, scenario)
                values = {arm: indexed.loc[(*base, arm)] for arm in arms}
                response = values[response_arm]
                row: dict[str, Any] = {"seed": int(seed), "operator": operator, "scenario": scenario}
                for comparator in ["natural", "static_longitudinal", blind_arm]:
                    other = values[comparator]
                    suffix = (
                        "task_blind" if comparator == blind_arm
                        else comparator.replace("_longitudinal", "")
                    )
                    row[f"loss_auc_gain_vs_{suffix}"] = float(other["validation_loss_auc"] - response["validation_loss_auc"])
                    row[f"accuracy_auc_gain_vs_{suffix}"] = float(response["validation_accuracy_auc"] - other["validation_accuracy_auc"])
                    row[f"final_loss_gain_vs_{suffix}"] = float(other["final_validation_loss"] - response["final_validation_loss"])
                    row[f"final_accuracy_gain_vs_{suffix}"] = float(response["final_validation_accuracy"] - other["final_validation_accuracy"])
                    if stage == "formal_holdout":
                        row[f"final_test_loss_gain_vs_{suffix}"] = float(
                            other["final_test_loss"] - response["final_test_loss"]
                        )
                        row[f"final_test_accuracy_gain_vs_{suffix}"] = float(
                            response["final_test_accuracy"] - other["final_test_accuracy"]
                        )
                row.update({
                    "response_mean_alpha": float(response["mean_selected_alpha"]),
                    "blind_mean_alpha": float(values[blind_arm]["mean_selected_alpha"]),
                    "response_nonzero_rounds": int(response["nonzero_alpha_rounds"]),
                    "blind_nonzero_rounds": int(values[blind_arm]["nonzero_alpha_rounds"]),
                    "response_switches": int(response["alpha_switches"]),
                    "blind_switches": int(values[blind_arm]["alpha_switches"]),
                })
                rows.append(row)
    units = pd.DataFrame(rows)
    units.to_csv(args.out / "paired_seed_operator_effects.csv", index=False)
    replicates = int(config["protocol"].get("bootstrap_replicates", 20000))
    bootstrap_seed = int(config["protocol"].get("bootstrap_seed", 2026082647))
    inference_rows: list[dict[str, Any]] = []
    for index, operator in enumerate(operators):
        frame = units[units["operator"] == operator]
        for comparator in ["natural", "static", "task_blind"]:
            column = f"loss_auc_gain_vs_{comparator}"
            values = frame[column].to_numpy(float)
            low, high = bootstrap_interval(values, replicates=replicates, seed=bootstrap_seed + 17 * index)
            inference_rows.append({
                "operator": operator, "comparator": comparator,
                "seeds": int(len(values)), "mean_loss_auc_gain": float(values.mean()),
                "ci_low": low, "ci_high": high,
                "positive_seeds": int((values > 0.0).sum()),
                "exact_sign_flip_p": exact_sign_flip_p(values),
            })
    inference = pd.DataFrame(inference_rows)
    inference.to_csv(args.out / "operator_inference.csv", index=False)
    primary = inference[inference["comparator"] == "task_blind"]
    pooled = units.groupby("seed", as_index=False)["loss_auc_gain_vs_task_blind"].mean()
    pooled_values = pooled["loss_auc_gain_vs_task_blind"].to_numpy(float)
    pooled_low, pooled_high = bootstrap_interval(
        pooled_values, replicates=replicates, seed=bootstrap_seed + 991
    )
    pooled_static = float(units.groupby("seed")["loss_auc_gain_vs_static"].mean().mean())
    pooled_natural_accuracy = float(
        units.groupby("seed")["final_accuracy_gain_vs_natural"].mean().mean()
    )
    secondary: dict[str, Any] = {
        "response_nonzero_rounds_mean": float(units["response_nonzero_rounds"].mean()),
        "blind_nonzero_rounds_mean": float(units["blind_nonzero_rounds"].mean()),
    }
    if stage == "formal_holdout":
        pooled_test = (
            units.groupby("seed", as_index=False)["final_test_accuracy_gain_vs_natural"]
            .mean()["final_test_accuracy_gain_vs_natural"]
            .to_numpy(float)
        )
        test_low, test_high = bootstrap_interval(
            pooled_test, replicates=replicates, seed=bootstrap_seed + 1991
        )
        adaptive = summary[summary["arm"].isin(response_arms)].copy()
        response_example_ratio = (
            adaptive["total_response_examples"].to_numpy(float)
            / adaptive["total_local_examples"].to_numpy(float)
        )
        secondary.update({
            "pooled_final_test_accuracy_gain_vs_natural": float(pooled_test.mean()),
            "pooled_final_test_accuracy_gain_vs_natural_ci_low": test_low,
            "pooled_final_test_accuracy_gain_vs_natural_ci_high": test_high,
            "response_example_ratio_mean": float(response_example_ratio.mean()),
            "response_example_ratio_min": float(response_example_ratio.min()),
            "response_example_ratio_max": float(response_example_ratio.max()),
            "response_upload_bytes_per_run": int(adaptive["total_response_upload_bytes"].iloc[0]),
        })
    (args.out / "secondary_summary.json").write_text(
        json.dumps(secondary, indent=2), encoding="utf-8"
    )
    rule = config.get("development_rule", {})
    criteria = {
        "response_beats_compute_matched_blind": bool(
            float(pooled_values.mean()) > float(rule.get("minimum_pooled_blind_loss_auc_gain", 0.0))
        ),
        "operator_support": bool(
            int((primary["mean_loss_auc_gain"] > 0.0).sum())
            >= int(rule.get("minimum_positive_operators", 2))
        ),
        "response_beats_static": bool(
            pooled_static > float(rule.get("minimum_pooled_static_loss_auc_gain", 0.0))
        ),
        "natural_accuracy_noninferiority": bool(
            pooled_natural_accuracy >= -float(rule.get("natural_accuracy_noninferiority_margin", 0.01))
        ),
    }
    criteria_passed = bool(all(criteria.values()))
    is_development = stage == "development"
    is_formal = stage == "formal_holdout"
    proceed = bool(is_development and criteria_passed)
    formal_pass = bool(is_formal and criteria_passed)
    if is_development:
        status = "healthy_for_formal" if proceed else "task_information_gain_not_established"
    elif is_formal:
        status = "formal_pass" if formal_pass else "formal_fail"
    else:
        status = "criteria_passed" if criteria_passed else "criteria_not_passed"
    verdict = {
        "status": status,
        "integrity_passed": True,
        "stage": stage,
        "independent_unit": "seed",
        "primary_comparison": f"{response_arm}_vs_{blind_arm}",
        "blind_arm": blind_arm,
        "response_arm": response_arm,
        "pooled_blind_loss_auc_gain": float(pooled_values.mean()),
        "pooled_blind_ci_low": pooled_low,
        "pooled_blind_ci_high": pooled_high,
        "pooled_static_loss_auc_gain": pooled_static,
        "pooled_final_accuracy_gain_vs_natural": pooled_natural_accuracy,
        "criteria": criteria,
        "secondary": secondary,
        "proceed_to_formal": proceed,
        "formal_pass": formal_pass,
    }
    (args.out / "verdict.json").write_text(json.dumps(verdict, indent=2), encoding="utf-8")
    lines = [
        "# Operator-consistent task-response report", "",
        f"- Status: **{status.upper()}**",
        "- Integrity: **PASS**",
        f"- Pooled response-vs-blind loss-AUC gain: **{float(pooled_values.mean()):+.6f}**",
        f"- 95% CI: **[{pooled_low:+.6f}, {pooled_high:+.6f}]**", "",
        "| operator | response vs blind | 95% CI | positive seeds |",
        "| --- | ---: | ---: | ---: |",
    ]
    for row in primary.itertuples(index=False):
        lines.append(
            f"| {row.operator} | {row.mean_loss_auc_gain:+.6f} | "
            f"[{row.ci_low:+.6f}, {row.ci_high:+.6f}] | {int(row.positive_seeds)} |"
        )
    if stage == "formal_holdout":
        lines.extend([
            "",
            f"- Pooled final test-accuracy gain vs natural: **{100.0 * secondary['pooled_final_test_accuracy_gain_vs_natural']:+.3f} pp**",
            f"- 95% CI: **[{100.0 * secondary['pooled_final_test_accuracy_gain_vs_natural_ci_low']:+.3f}, {100.0 * secondary['pooled_final_test_accuracy_gain_vs_natural_ci_high']:+.3f}] pp**",
            f"- Mean nonzero-action rounds: response **{secondary['response_nonzero_rounds_mean']:.2f}**, blind **{secondary['blind_nonzero_rounds_mean']:.2f}** of {rounds}",
        ])
    report = "\n".join(lines) + "\n"
    (args.out / "OPERATOR_CONSISTENT_TASK_RESPONSE_REPORT.md").write_text(report, encoding="utf-8")
    print(report)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
