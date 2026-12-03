#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats


DEVELOPMENT_ARMS = ["natural", "task_response"]
FORMAL_ARMS = [
    "natural",
    "static_dose_matched",
    "task_blind_schedule",
    "task_response",
]
KEY = ["seed", "operator", "scenario", "arm"]
BASE_KEY = ["seed", "operator", "scenario"]


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_config(result: Path) -> tuple[dict[str, Any], str, str | None]:
    metadata = json.loads((result / "metadata.json").read_text(encoding="utf-8"))
    config = metadata["config"]
    signature = str(metadata["design_signature"])
    stage = str(config["protocol"].get("stage", "")).lower()
    if stage != "formal_holdout" or bool(config.get("protocol", {}).get("portable", False)):
        return config, signature, None
    manifest_name = metadata.get("frozen_manifest_path")
    manifest_hash = metadata.get("frozen_manifest_sha256")
    if manifest_name is None or manifest_hash is None:
        raise ValueError("Formal result is not linked to a frozen manifest")
    manifest = Path(manifest_name)
    if not manifest.exists() or sha256_file(manifest) != manifest_hash:
        raise ValueError("Frozen manifest is missing or changed")
    payload = json.loads(manifest.read_text(encoding="utf-8"))
    current = Path(__file__).resolve()
    expected = next((
        digest for name, digest in payload.get("files", {}).items()
        if Path(name).resolve() == current
    ), None)
    if expected is None or sha256_file(current) != expected:
        raise ValueError("Analysis code is not authenticated by the formal manifest")
    return config, signature, str(manifest_hash)


def parse_json_numbers(value: object) -> np.ndarray:
    return np.asarray(json.loads(str(value)), dtype=float)


def bootstrap_interval(
    values: np.ndarray, *, replicates: int, seed: int
) -> tuple[float, float]:
    array = np.asarray(values, dtype=float)
    rng = np.random.default_rng(int(seed))
    draws = array[
        rng.integers(0, len(array), size=(int(replicates), len(array)))
    ].mean(axis=1)
    low, high = np.quantile(draws, [0.025, 0.975])
    return float(low), float(high)


def t_interval(values: np.ndarray) -> tuple[float, float]:
    array = np.asarray(values, dtype=float)
    mean = float(array.mean())
    se = float(stats.sem(array))
    critical = float(stats.t.ppf(0.975, df=len(array) - 1))
    return mean - critical * se, mean + critical * se


def monte_carlo_sign_flip_p(
    values: np.ndarray, *, replicates: int, seed: int, chunk_size: int = 10_000
) -> float:
    array = np.asarray(values, dtype=float)
    observed = abs(float(array.mean()))
    rng = np.random.default_rng(int(seed))
    extreme = 0
    remaining = int(replicates)
    while remaining:
        size = min(int(chunk_size), remaining)
        signs = rng.integers(0, 2, size=(size, len(array)), dtype=np.int8)
        signs = signs.astype(np.float64) * 2.0 - 1.0
        randomized = np.abs((signs * array).mean(axis=1))
        extreme += int(np.count_nonzero(randomized >= observed - 1e-15))
        remaining -= size
    return float((extreme + 1) / (int(replicates) + 1))


def exact_sign_test(values: np.ndarray) -> tuple[int, int, float]:
    array = np.asarray(values, dtype=float)
    array = array[array != 0.0]
    positive = int(np.count_nonzero(array > 0.0))
    total = int(len(array))
    if total == 0:
        return positive, total, float("nan")
    result = stats.binomtest(positive, total, p=0.5, alternative="two-sided")
    return positive, total, float(result.pvalue)


def expected_matrix(config: dict[str, Any], arms: list[str]) -> set[tuple[Any, ...]]:
    experiment = config["experiment"]
    return {
        (int(seed), str(operator), str(scenario["name"]), arm)
        for seed in experiment["seeds"]
        for operator in experiment["operators"]
        for scenario in experiment["scenarios"]
        for arm in arms
    }


def validate_integrity(
    *, config: dict[str, Any], summary: pd.DataFrame, traces: pd.DataFrame,
    trace_paths: list[Path]
) -> dict[str, Any]:
    stage = str(config["protocol"]["stage"]).lower()
    arms = DEVELOPMENT_ARMS if stage == "development" else FORMAL_ARMS
    configured_arms = [str(value) for value in config["experiment"]["arms"]]
    if configured_arms != arms:
        raise ValueError(f"Expected arms {arms}, got {configured_arms}")
    expected = expected_matrix(config, arms)
    rounds = int(config["experiment"]["rounds"])
    clients = int(config["partition"]["clients"])
    cfg = config["task_information_endpoint"]
    candidates = len(cfg["candidate_thetas"])
    samples = int(cfg["samples_per_client"])
    scalar_bits = int(cfg.get("scalar_bits", 32))
    response_arms = {"task_blind_schedule", "task_response"}

    trace_complete = all(
        frame.sort_values("round")["round"].astype(int).tolist()
        == list(range(rounds))
        for _, frame in traces.groupby(KEY)
    )
    schedule_shared = all(
        frame["schedule_hash"].nunique() == 1
        for _, frame in traces.groupby(BASE_KEY + ["round"])
    )
    response_trace = traces[traces["arm"].isin(response_arms)]
    response_values_finite = all(
        np.isfinite(parse_json_numbers(value)).all()
        for column in [
            "loss_reduction_means_json",
            "loss_reduction_ses_json",
            "decision_scores_json",
        ]
        for value in response_trace[column]
        if not (
            column == "decision_scores_json"
            and np.isnan(parse_json_numbers(value)).all()
        )
    )
    response_blocks_shared = True
    if stage in {"smoke", "formal_holdout"}:
        paired = traces[traces["arm"].isin(response_arms)]
        response_blocks_shared = all(
            frame["response_block_sha256"].nunique() == 1
            for _, frame in paired.groupby(BASE_KEY + ["round"])
        )

    expected_examples = {
        arm: (rounds * clients * samples * candidates if arm in response_arms else 0)
        for arm in arms
    }
    expected_uploads = {
        arm: (
            rounds * clients * candidates * 2 * scalar_bits
            if arm in response_arms else 0
        )
        for arm in arms
    }
    expected_calls = {
        arm: rounds * (candidates if arm in response_arms else 1)
        for arm in arms
    }
    finite_columns = [
        "final_validation_loss",
        "final_validation_accuracy",
        "validation_loss_auc",
        "validation_accuracy_auc",
        "mean_selected_theta",
        "nonzero_theta_rounds",
        "theta_switches",
        "max_step_replay_error",
        "local_training_seconds",
        "candidate_seconds",
        "response_seconds",
        "evaluation_seconds",
        "total_wall_seconds",
        "fedprox_mu",
    ]
    natural = traces[traces["arm"] == "natural"]
    task_response = traces[traces["arm"] == "task_response"]
    checks: dict[str, Any] = {
        "stage": stage,
        "jobs": int(len(summary)),
        "expected_jobs": int(len(expected)),
        "duplicate_jobs": int(summary.duplicated(KEY).sum()),
        "summary_matrix_exact": set(
            summary[KEY].itertuples(index=False, name=None)
        ) == expected,
        "trace_matrix_exact": set(
            traces[KEY].drop_duplicates().itertuples(index=False, name=None)
        ) == expected,
        "trace_files": int(len(trace_paths)),
        "trace_complete": bool(trace_complete),
        "schedule_shared_across_arms": bool(schedule_shared),
        "initial_model_shared_across_arms": bool(all(
            frame["initial_model_sha256"].nunique() == 1
            for _, frame in summary.groupby(BASE_KEY)
        )),
        "response_partition_shared_across_arms": bool(all(
            frame["response_partition_sha256"].nunique() == 1
            for _, frame in summary.groupby(BASE_KEY)
        )),
        "response_overlap_zero": bool(
            summary["response_overlap"].astype(int).eq(0).all()
        ),
        "fedprox_operator_exact": bool(summary["operator"].eq("fedprox").all()),
        "fedprox_mu_exact": bool(np.isclose(
            summary["fedprox_mu"].astype(float),
            float(config.get("federated", {}).get("fedprox_mu", 0.0)),
        ).all()),
        "natural_theta_exact": bool(np.isclose(
            natural["selected_theta"].astype(float), 0.0
        ).all()),
        "task_response_used_response": bool(
            task_response["selection_used_response"].astype(int).eq(1).all()
        ),
        "response_block_shared_between_matched_arms": bool(response_blocks_shared),
        "response_example_accounting": bool(all(
            frame["total_response_examples"].astype(int)
            .eq(expected_examples[arm]).all()
            for arm, frame in summary.groupby("arm")
        )),
        "response_upload_accounting": bool(all(
            frame["total_response_upload_bits"].astype(int)
            .eq(expected_uploads[arm]).all()
            for arm, frame in summary.groupby("arm")
        )),
        "bit_byte_accounting": bool(
            summary["total_response_upload_bytes"].astype(int).eq(
                summary["total_response_upload_bits"].astype(int) // 8
            ).all()
            and summary["total_candidate_payload_bytes"].astype(int).eq(
                summary["total_candidate_payload_bits"].astype(int) // 8
            ).all()
            and summary["incremental_candidate_payload_bytes"].astype(int).eq(
                summary["incremental_candidate_payload_bits"].astype(int) // 8
            ).all()
        ),
        "candidate_operator_accounting": bool(all(
            frame["total_candidate_operator_calls"].astype(int)
            .eq(expected_calls[arm]).all()
            for arm, frame in summary.groupby("arm")
        )),
        "development_test_redacted": bool(
            stage != "development"
            or (
                summary["test_outcomes_recorded"].astype(int).eq(0).all()
                and summary[["final_test_loss", "final_test_accuracy"]]
                .isna().all().all()
            )
        ),
        "formal_test_recorded": bool(
            stage != "formal_holdout"
            or (
                summary["test_outcomes_recorded"].astype(int).eq(1).all()
                and np.isfinite(summary[[
                    "final_test_loss", "final_test_accuracy"
                ]].to_numpy(float)).all()
            )
        ),
        "all_summary_fields_finite": bool(np.isfinite(
            summary[finite_columns].to_numpy(float)
        ).all()),
        "all_response_values_finite": bool(response_values_finite),
        "max_step_replay_error": float(summary["max_step_replay_error"].max()),
    }
    if stage in {"smoke", "formal_holdout"}:
        static = traces[traces["arm"] == "static_dose_matched"]
        blind = traces[traces["arm"] == "task_blind_schedule"]
        cost_columns = [
            "total_response_examples",
            "total_response_upload_bits",
            "total_response_upload_bytes",
            "total_candidate_operator_calls",
            "total_candidate_payload_bits",
            "total_candidate_payload_bytes",
            "incremental_candidate_payload_bits",
            "incremental_candidate_payload_bytes",
        ]
        matched_costs = all(
            np.array_equal(
                frame.set_index("arm").loc["task_blind_schedule", cost_columns]
                .to_numpy(dtype=float),
                frame.set_index("arm").loc["task_response", cost_columns]
                .to_numpy(dtype=float),
            )
            for _, frame in summary.groupby(BASE_KEY)
        )
        checks.update({
            "static_theta_exact": bool(np.isclose(
                static["selected_theta"].astype(float),
                float(cfg["static_theta"]),
            ).all()),
            "task_blind_did_not_use_response": bool(
                blind["selection_used_response"].astype(int).eq(0).all()
            ),
            "matched_response_costs_exact": bool(matched_costs),
        })
    atol = float(config["protocol"].get("integrity_atol", 2e-6))
    checks["passed"] = bool(
        checks["jobs"] == checks["expected_jobs"]
        and checks["duplicate_jobs"] == 0
        and checks["trace_files"] == checks["expected_jobs"]
        and all(
            value for key, value in checks.items()
            if isinstance(value, bool) and key != "passed"
        )
        and checks["max_step_replay_error"] <= atol
    )
    return checks


def development_outputs(
    *, config: dict[str, Any], summary: pd.DataFrame, out: Path
) -> None:
    task = summary[summary["arm"] == "task_response"].copy()
    minimum_switches = int(config["development_rule"].get(
        "minimum_theta_switches_per_seed", 4
    ))
    action_statistics = task[[
        "seed", "operator", "scenario", "mean_selected_theta",
        "nonzero_theta_rounds", "theta_switches", "n00", "n01", "n10", "n11",
    ]].copy()
    action_statistics.to_csv(out / "development_action_statistics.csv", index=False)
    criteria = {
        "both_actions_every_seed": bool(
            task["nonzero_theta_rounds"].astype(int).gt(0).all()
            and task["nonzero_theta_rounds"].astype(int)
            .lt(task["rounds"].astype(int)).all()
        ),
        "minimum_switches_every_seed": bool(
            task["theta_switches"].astype(int).ge(minimum_switches).all()
        ),
        "transition_denominators_positive": bool(
            (task["n00"].astype(int) + task["n01"].astype(int)).sum() > 0
            and (task["n10"].astype(int) + task["n11"].astype(int)).sum() > 0
        ),
        "test_outcomes_redacted": bool(
            task["test_outcomes_recorded"].astype(int).eq(0).all()
            and task[["final_test_loss", "final_test_accuracy"]]
            .isna().all().all()
        ),
    }
    verdict = {
        "status": "development_pass" if all(criteria.values()) else "development_fail",
        "proceed_to_formal": bool(all(criteria.values())),
        "criteria": criteria,
        "independent_units": int(len(task)),
        "outcome_fields_used_for_freeze": False,
    }
    (out / "development_verdict.json").write_text(
        json.dumps(verdict, indent=2), encoding="utf-8"
    )


def formal_outputs(
    *, config: dict[str, Any], summary: pd.DataFrame, out: Path,
    design_signature: str, manifest_hash: str | None
) -> None:
    indexed = summary.set_index(KEY)
    rows: list[dict[str, Any]] = []
    bases = sorted(set(summary[BASE_KEY].itertuples(index=False, name=None)))
    for base in bases:
        arm = {name: indexed.loc[(*base, name)] for name in FORMAL_ARMS}
        informed = arm["task_response"]
        blind = arm["task_blind_schedule"]
        rows.append({
            "seed": int(base[0]),
            "operator": str(base[1]),
            "scenario": str(base[2]),
            "natural_test_accuracy": float(arm["natural"]["final_test_accuracy"]),
            "static_test_accuracy": float(
                arm["static_dose_matched"]["final_test_accuracy"]
            ),
            "task_blind_test_accuracy": float(blind["final_test_accuracy"]),
            "task_response_test_accuracy": float(informed["final_test_accuracy"]),
            "primary_accuracy_difference": float(
                informed["final_test_accuracy"] - blind["final_test_accuracy"]
            ),
            "primary_loss_reduction": float(
                blind["final_test_loss"] - informed["final_test_loss"]
            ),
            "accuracy_difference_vs_natural": float(
                informed["final_test_accuracy"]
                - arm["natural"]["final_test_accuracy"]
            ),
            "accuracy_difference_vs_static": float(
                informed["final_test_accuracy"]
                - arm["static_dose_matched"]["final_test_accuracy"]
            ),
            "accuracy_auc_difference_vs_blind": float(
                informed["validation_accuracy_auc"]
                - blind["validation_accuracy_auc"]
            ),
            "loss_auc_reduction_vs_blind": float(
                blind["validation_loss_auc"] - informed["validation_loss_auc"]
            ),
            "task_response_mean_theta": float(informed["mean_selected_theta"]),
            "task_blind_mean_theta": float(blind["mean_selected_theta"]),
            "task_response_switches": int(informed["theta_switches"]),
            "task_blind_switches": int(blind["theta_switches"]),
            "response_example_ratio": float(
                informed["total_response_examples"]
                / informed["total_local_examples"]
            ),
            "task_response_wall_seconds": float(informed["total_wall_seconds"]),
            "task_blind_wall_seconds": float(blind["total_wall_seconds"]),
        })
    paired = pd.DataFrame(rows)
    paired.to_csv(out / "paired_seed_effects.csv", index=False)

    values = paired["primary_accuracy_difference"].to_numpy(float)
    replicates = int(config["protocol"].get("bootstrap_replicates", 20_000))
    bootstrap_seed = int(config["protocol"].get("bootstrap_seed", 2026082507))
    randomization_replicates = int(
        config["protocol"].get("randomization_replicates", 1_000_000)
    )
    randomization_seed = int(
        config["protocol"].get("randomization_seed", 2026082517)
    )
    t_low, t_high = t_interval(values)
    boot_low, boot_high = bootstrap_interval(
        values, replicates=replicates, seed=bootstrap_seed
    )
    randomization_p = monte_carlo_sign_flip_p(
        values, replicates=randomization_replicates, seed=randomization_seed
    )
    positive, nonzero, sign_p = exact_sign_test(values)
    try:
        wilcoxon_p = float(stats.wilcoxon(
            values, alternative="two-sided", zero_method="wilcox"
        ).pvalue)
    except ValueError:
        wilcoxon_p = float("nan")
    median = float(np.median(values))
    mad = float(np.median(np.abs(values - median)))

    loso_rows = []
    for index, row in paired.iterrows():
        keep = np.delete(values, index)
        loso_rows.append({
            "omitted_seed": int(row["seed"]),
            "leave_one_seed_out_mean": float(keep.mean()),
        })
    loso = pd.DataFrame(loso_rows)
    loso.to_csv(out / "leave_one_seed_out.csv", index=False)

    inference = {
        "endpoint": "task_response_test_accuracy_minus_task_blind_test_accuracy",
        "independent_unit": "seed",
        "seeds": int(len(values)),
        "mean": float(values.mean()),
        "standard_deviation": float(values.std(ddof=1)),
        "median": median,
        "median_absolute_deviation": mad,
        "t_interval_low": float(t_low),
        "t_interval_high": float(t_high),
        "bootstrap_interval_low": boot_low,
        "bootstrap_interval_high": boot_high,
        "positive_seeds": positive,
        "nonzero_seeds": nonzero,
        "exact_sign_test_p": sign_p,
        "wilcoxon_signed_rank_p": wilcoxon_p,
        "paired_sign_flip_randomization_p": randomization_p,
        "randomization_replicates": randomization_replicates,
        "randomization_seed": randomization_seed,
        "minimum_leave_one_seed_out_mean": float(
            loso["leave_one_seed_out_mean"].min()
        ),
    }
    pd.DataFrame([inference]).to_csv(out / "primary_inference.csv", index=False)

    arm_summary = (
        summary.groupby("arm", as_index=False)
        .agg(
            seeds=("seed", "nunique"),
            mean_test_accuracy=("final_test_accuracy", "mean"),
            sd_test_accuracy=("final_test_accuracy", "std"),
            mean_test_loss=("final_test_loss", "mean"),
            mean_validation_accuracy_auc=("validation_accuracy_auc", "mean"),
            mean_selected_theta=("mean_selected_theta", "mean"),
            mean_theta_switches=("theta_switches", "mean"),
            mean_response_examples=("total_response_examples", "mean"),
            mean_response_upload_bits=("total_response_upload_bits", "mean"),
            mean_response_upload_bytes=("total_response_upload_bytes", "mean"),
            mean_incremental_candidate_payload_bits=(
                "incremental_candidate_payload_bits", "mean"
            ),
            mean_incremental_candidate_payload_bytes=(
                "incremental_candidate_payload_bytes", "mean"
            ),
            mean_total_wall_seconds=("total_wall_seconds", "mean"),
        )
    )
    arm_summary.to_csv(out / "arm_summary.csv", index=False)

    criteria = {
        "paired_t_interval_lower_above_zero": bool(t_low > 0.0),
        "paired_sign_flip_randomization_p_at_most_0_05": bool(
            randomization_p <= 0.05
        ),
        "all_leave_one_seed_out_means_positive": bool(
            loso["leave_one_seed_out_mean"].gt(0.0).all()
        ),
    }
    verdict = {
        "status": "joint_pass" if all(criteria.values()) else "not_confirmed",
        "supports_task_information_endpoint_gain": bool(all(criteria.values())),
        "primary_endpoint": inference["endpoint"],
        "criteria": criteria,
        "primary_inference": inference,
        "design_signature": design_signature,
        "frozen_manifest_sha256": manifest_hash,
        "secondary_endpoints_used_in_decision": False,
    }
    (out / "formal_verdict.json").write_text(
        json.dumps(verdict, indent=2), encoding="utf-8"
    )


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--result", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    config, signature, manifest_hash = load_config(args.result)
    summary = pd.read_csv(args.result / "summary.csv")
    trace_paths = sorted((args.result / "traces").glob("*.csv"))
    if not trace_paths:
        raise FileNotFoundError("Task-information endpoint traces are missing")
    traces = pd.concat([pd.read_csv(path) for path in trace_paths], ignore_index=True)
    integrity = validate_integrity(
        config=config, summary=summary, traces=traces, trace_paths=trace_paths
    )
    (args.out / "integrity.json").write_text(
        json.dumps(integrity, indent=2), encoding="utf-8"
    )
    if not integrity["passed"]:
        raise ValueError("Task-information endpoint integrity checks failed")
    stage = str(config["protocol"]["stage"]).lower()
    if stage == "development":
        development_outputs(config=config, summary=summary, out=args.out)
    elif stage == "formal_holdout":
        formal_outputs(
            config=config,
            summary=summary,
            out=args.out,
            design_signature=signature,
            manifest_hash=manifest_hash,
        )
    elif stage != "smoke":
        raise ValueError(f"Unsupported stage: {stage}")
    print(f"Wrote task-information analysis to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
