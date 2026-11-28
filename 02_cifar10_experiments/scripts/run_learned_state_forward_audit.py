#!/usr/bin/env python3
"""Forward-audit saved natural finite-step checkpoints without retraining."""

from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import platform
import sys
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader
import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from controlcore.experiment import (  # noqa: E402
    configure_determinism,
    dirichlet_partition,
    evaluate,
    flatten_parameters,
    load_cifar,
)
from controlcore.horizon_branches import _apply_stack  # noqa: E402
from controlcore.model import CifarResNet20GN  # noqa: E402
from run_natural_finite_step_validation import (  # noqa: E402
    array_hash,
    make_model,
    object_hash,
    sha256_file,
    tensor_hash,
)


ELL_VALUES = (0.25, 0.5, 1.0, 2.0, 4.0, 8.0)
PARAMETER_ATOL = 1e-8
FORWARD_REPORT_ATOL = 1e-5


def weighted_mean(stack: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
    return torch.sum(weights * stack, dim=0)


def l2_error(left: torch.Tensor, right: torch.Tensor) -> float:
    return float(torch.linalg.norm(left.detach().cpu() - right.detach().cpu()).item())


def max_abs_error(left: torch.Tensor, right: torch.Tensor) -> float:
    return float((left.detach().cpu() - right.detach().cpu()).abs().max().item())


def relative_error(left: torch.Tensor, right: torch.Tensor, eps: float = 1e-12) -> float:
    numerator = torch.linalg.norm(left.detach().cpu() - right.detach().cpu())
    denominator = torch.linalg.norm(right.detach().cpu()).clamp_min(eps)
    return float((numerator / denominator).item())


def finite_value_error(new: float, old: float) -> tuple[float, float]:
    if not (math.isfinite(float(new)) and math.isfinite(float(old))):
        return float("nan"), float("nan")
    absolute = abs(float(new) - float(old))
    relative = absolute / max(abs(float(old)), 1e-12)
    return absolute, relative


def evaluate_with_count(
    template: nn.Module,
    vector: torch.Tensor,
    dataset: torch.utils.data.Dataset[Any],
    *,
    batch_size: int,
    device: torch.device,
) -> tuple[float, float, int]:
    loss, accuracy = evaluate(
        template,
        vector,
        dataset,
        batch_size=batch_size,
        max_batches=None,
        device=device,
    )
    return float(loss), float(accuracy), int(len(dataset))


def read_trace_rows(result: Path) -> dict[tuple[str, str, int, int], dict[str, str]]:
    rows: dict[tuple[str, str, int, int], dict[str, str]] = {}
    for path in sorted((result / "traces").glob("*.csv")):
        with path.open(newline="", encoding="utf-8") as handle:
            for row in csv.DictReader(handle):
                key = (str(row["operator"]), str(row["scenario"]), int(row["seed"]), int(row["round"]))
                if key in rows:
                    raise ValueError(f"Duplicate formal trace key: {key}")
                rows[key] = row
    return rows


def environment_payload(device: torch.device) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "python": platform.python_version(),
        "platform": platform.platform(),
        "machine": platform.machine(),
        "torch": torch.__version__,
        "torchvision": __import__("torchvision").__version__,
        "torch_cuda_build": torch.version.cuda,
        "cudnn_version": torch.backends.cudnn.version(),
        "device_requested": str(device),
        "cuda_available": bool(torch.cuda.is_available()),
        "default_dtype": str(torch.get_default_dtype()),
        "float32_matmul_precision": torch.get_float32_matmul_precision(),
        "cudnn_deterministic": bool(torch.backends.cudnn.deterministic),
        "cudnn_benchmark": bool(torch.backends.cudnn.benchmark),
        "cuda_devices": [],
    }
    if torch.cuda.is_available():
        for index in range(torch.cuda.device_count()):
            payload["cuda_devices"].append({
                "index": index,
                "name": torch.cuda.get_device_name(index),
                "capability": list(torch.cuda.get_device_capability(index)),
                "total_memory": int(torch.cuda.get_device_properties(index).total_memory),
            })
    return payload


def build_identity(config: dict[str, Any], data: Any) -> dict[str, Any]:
    checks = {
        "audit_examples": len(data.audit_probe) == 1000,
        "validation_examples": len(data.validation) == 5000,
        "audit_indices_hash": array_hash(data.audit_indices),
        "control_indices_hash": array_hash(data.probe_indices),
        "validation_indices_hash": array_hash(data.validation_indices),
        "train_indices_hash": array_hash(data.train_indices),
        "audit_control_disjoint": np.intersect1d(data.audit_indices, data.probe_indices).size == 0,
        "audit_validation_disjoint": np.intersect1d(data.audit_indices, data.validation_indices).size == 0,
        "control_validation_disjoint": np.intersect1d(data.probe_indices, data.validation_indices).size == 0,
        "train_audit_disjoint": np.intersect1d(data.train_indices, data.audit_indices).size == 0,
        "train_validation_disjoint": np.intersect1d(data.train_indices, data.validation_indices).size == 0,
        "split_covers_training_pool": (
            len(data.train_indices) + len(data.probe_indices) + len(data.audit_indices) + len(data.validation_indices)
            == len(data.labels)
        ),
    }
    return {"config_dataset": config["dataset"], "checks": checks}


def load_scales(config: dict[str, Any]) -> dict[str, dict[str, float]]:
    path = Path(str(config["finite_step"]["scale_file"]))
    if not path.is_absolute():
        path = Path.cwd() / path
    payload = json.loads(path.read_text(encoding="utf-8"))
    return payload.get("scales", payload)


def checkpoint_identity(payload: dict[str, Any]) -> tuple[str, str, int, int]:
    identity = payload["summary_identity"]
    return str(identity["operator"]), str(identity["scenario"]), int(identity["seed"]), int(payload["trace_row"]["round"])


def partition_hash(partitions: list[np.ndarray]) -> str:
    digest = hashlib.sha256()
    for partition in partitions:
        digest.update(np.asarray(partition, dtype=np.int64).tobytes())
    return digest.hexdigest()


def parse_semicolon_ints(value: str) -> list[int]:
    return [int(item) for item in str(value).split(";") if str(item) != ""]


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--formal-result", required=True, type=Path)
    parser.add_argument("--replay-result", required=True, type=Path)
    parser.add_argument("--development-result", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()

    config = yaml.safe_load(args.config.resolve().read_text(encoding="utf-8"))
    formal_result = args.formal_result.resolve()
    replay_result = args.replay_result.resolve()
    development_result = args.development_result.resolve()
    output = args.out.resolve()
    output.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)
    configure_determinism(True)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(f"Requested {device}, but CUDA is unavailable")

    data = load_cifar(config["dataset"])
    identity = build_identity(config, data)
    (output / "data_identity.json").write_text(json.dumps(identity, indent=2, default=str) + "\n", encoding="utf-8")
    if not all(value is True for key, value in identity["checks"].items() if isinstance(value, bool)):
        raise ValueError(f"Data identity checks failed: {identity}")
    environment = environment_payload(device)
    (output / "environment.json").write_text(json.dumps(environment, indent=2, default=str) + "\n", encoding="utf-8")

    formal_rows = read_trace_rows(formal_result)
    scales = load_scales(config)
    checkpoint_paths = sorted((replay_result / "checkpoints").glob("*.pt"))
    expected_jobs = int(config["protocol"]["expected_jobs"])
    checkpoint_rounds = {int(value) for value in config["finite_step"]["replay_checkpoint_rounds"]}
    expected_checkpoints = expected_jobs * len(checkpoint_rounds)
    if len(checkpoint_paths) != expected_checkpoints:
        raise ValueError(f"Expected {expected_checkpoints} checkpoints, found {len(checkpoint_paths)}")
    checkpoint_keys: set[tuple[str, str, int, int]] = set()
    replay_trace_rows = read_trace_rows(replay_result)
    snapshot_identity_rows: list[dict[str, Any]] = []
    for path in checkpoint_paths:
        payload = torch.load(path, map_location="cpu", weights_only=False)
        key = checkpoint_identity(payload)
        if key in checkpoint_keys:
            raise ValueError(f"Duplicate checkpoint key: {key}")
        checkpoint_keys.add(key)
        external = formal_rows.get(key)
        if external is None:
            raise ValueError(f"Checkpoint has no matching formal trace row: {key}")
        replay_row = replay_trace_rows.get(key)
        if replay_row is None or replay_row.get("replay_checkpoint_sha256") != sha256_file(path):
            raise ValueError(f"Checkpoint SHA-256 does not match replay trace: {path.name}")
        trace_row = payload["trace_row"]
        selected = [int(value) for value in payload["selected_clients"].tolist()]
        delays = [int(value) for value in payload["delays"].tolist()]
        trace_selected = parse_semicolon_ints(trace_row["selected_clients"])
        trace_delays = parse_semicolon_ints(trace_row["delays"])
        weights = payload["weights"]
        weight_count = int(weights.numel())
        weight_unit_roundoff = float(torch.finfo(weights.dtype).eps)
        weight_gamma = (weight_count * weight_unit_roundoff) / max(
            1.0 - weight_count * weight_unit_roundoff, 1e-12
        )
        weight_sum_float32_error = abs(float(weights.sum().item()) - 1.0)
        weight_sum_float64_error = abs(float(weights.double().sum().item()) - 1.0)
        identity_checks = {
            "trace_selected_match": selected == trace_selected,
            "trace_delays_match": delays == trace_delays,
            "partition_hash_match": partition_hash(payload["partitions"]) == str(trace_row["partition_hash"]),
            "weights_finite": bool(torch.isfinite(weights).all()),
            "weights_nonnegative": bool((weights >= -1e-7).all()),
            "weights_sum_one_float32": weight_sum_float32_error <= weight_gamma + 1e-12,
            "weights_sum_one_float64": weight_sum_float64_error <= 1e-7,
            "stack_rows_match_selected": int(payload["innovation_stack"].shape[0]) == len(selected),
            "received_shape_match": tuple(payload["received_stack"].shape) == tuple(payload["innovation_stack"].shape),
        }
        if not all(identity_checks.values()):
            raise ValueError(f"Checkpoint identity checks failed for {path.name}: {identity_checks}")
        snapshot_identity_rows.append({
            "operator": key[0], "scenario": key[1], "seed": key[2], "round": key[3],
            "checkpoint": path.name, **identity_checks,
            "weight_count": weight_count,
            "weight_sum_float32_error": weight_sum_float32_error,
            "weight_sum_float64_error": weight_sum_float64_error,
            "weight_sum_float32_gamma_bound": weight_gamma,
        })

    template = make_model(config)
    comparison_rows: list[dict[str, Any]] = []
    learning_rows: list[dict[str, Any]] = []
    forward_log = output / "forward_audit.jsonl"
    with forward_log.open("w", encoding="utf-8") as log_handle:
        for index, checkpoint_path in enumerate(checkpoint_paths, start=1):
            payload = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
            key = checkpoint_identity(payload)
            operator, scenario, seed, round_number = key
            old = formal_rows[key]
            global_vector = payload["global_vector"]
            innovation_stack = payload["innovation_stack"]
            received_stack = payload["received_stack"]
            weights = payload["weights"]
            state_before = payload["server_state_before"]
            server_cfg = config.get("server_optimizer", {})
            eps = float(config.get("eps", 1e-12))

            state_hash_before = object_hash(state_before)
            u_vector, _, u_step = _apply_stack(
                global_vector=global_vector, stack=innovation_stack, weights=weights,
                operator=operator, pre_state=state_before, server_cfg=server_cfg, eps=eps,
            )
            state_hash_after_u = object_hash(state_before)
            r_vector, _, r_step = _apply_stack(
                global_vector=global_vector, stack=received_stack, weights=weights,
                operator=operator, pre_state=state_before, server_cfg=server_cfg, eps=eps,
            )
            state_hash_after_r = object_hash(state_before)
            if state_hash_before != state_hash_after_u or state_hash_before != state_hash_after_r:
                raise ValueError(f"Server pre-state mutated during isolated replay: {checkpoint_path.name}")

            stale = received_stack - innovation_stack
            stale_mean = weighted_mean(stale, weights)
            centered = stale - stale_mean
            rho = float(torch.sqrt(torch.sum(weights * centered.square())).item())
            sx = float(scales[operator]["s_x"])
            sm = float(scales[operator]["s_M"])
            comparison: dict[str, Any] = {
                "operator": operator, "scenario": scenario, "seed": seed, "round": round_number,
                "checkpoint": checkpoint_path.name,
                "checkpoint_sha256": sha256_file(checkpoint_path),
                "saved_global_hash": tensor_hash(global_vector),
                "saved_r_step_hash": tensor_hash(payload["r_step"]),
                "recomputed_r_step_hash": tensor_hash(r_step),
                "u_step_max_abs_error": max_abs_error(u_step, payload["u_step"]),
                "u_step_l2_error": l2_error(u_step, payload["u_step"]),
                "u_step_relative_error": relative_error(u_step, payload["u_step"]),
                "r_step_max_abs_error": max_abs_error(r_step, payload["r_step"]),
                "r_step_l2_error": l2_error(r_step, payload["r_step"]),
                "r_step_relative_error": relative_error(r_step, payload["r_step"]),
                "next_vector_max_abs_error": max_abs_error(r_vector, payload["next_global_vector"]),
                "next_vector_l2_error": l2_error(r_vector, payload["next_global_vector"]),
                "next_vector_relative_error": relative_error(r_vector, payload["next_global_vector"]),
                "rho_recomputed": rho,
                "rho_saved": float(old["rho"]),
                "rho_abs_error": abs(rho - float(old["rho"])),
                "s_x_frozen": sx, "s_M_frozen": sm,
                "state_hash_unchanged": int(state_hash_before == state_hash_after_r),
            }

            eval_vectors = {"w": global_vector, "U": u_vector, "R": r_vector}
            forward_values: dict[str, dict[str, float | int]] = {}
            for split_name, dataset in (("audit", data.audit_probe), ("validation", data.validation)):
                for variant, vector in eval_vectors.items():
                    loss, accuracy, count = evaluate_with_count(
                        template, vector, dataset,
                        batch_size=int(config["evaluation"]["audit_batch_size"]), device=device,
                    )
                    values = {"cross_entropy": loss, "accuracy": accuracy, "n": count}
                    forward_values[f"{split_name}_{variant}"] = values
                    learning_rows.append({
                        "operator": operator, "scenario": scenario, "seed": seed, "round": round_number,
                        "model_variant": variant, "split": split_name,
                        "cross_entropy": loss, "accuracy": accuracy, "n": count,
                        "checkpoint": checkpoint_path.name, "checkpoint_sha256": comparison["checkpoint_sha256"],
                    })
            l0 = float(forward_values["audit_w"]["cross_entropy"])
            lu = float(forward_values["audit_U"]["cross_entropy"])
            lr = float(forward_values["audit_R"]["cross_entropy"])
            delta = lu - lr
            comparison.update({
                "new_l0": l0, "old_l0": float(old["l0"]),
                "new_lu": lu, "old_lu": float(old["lu"]),
                "new_lr": lr, "old_lr": float(old["lr"]),
                "new_delta_m": delta, "old_delta_m": float(old["delta_m"]),
            })
            for name, new_value, old_name in (
                ("l0", l0, "l0"), ("lu", lu, "lu"), ("lr", lr, "lr"),
                ("delta_m", delta, "delta_m"), ("rho", rho, "rho"),
            ):
                absolute, relative = finite_value_error(new_value, float(old[old_name]))
                comparison[f"{name}_abs_error"] = absolute
                comparison[f"{name}_relative_error"] = relative
            for ell in ELL_VALUES:
                bound = 0.5 * max(0.0, abs(delta) - ell * (sm / max(sx, eps)) * rho)
                old_bound = float(old[f"b_ell_{ell:g}"])
                comparison[f"new_b_ell_{ell:g}"] = bound
                comparison[f"old_b_ell_{ell:g}"] = old_bound
                comparison[f"b_ell_{ell:g}_abs_error"] = abs(bound - old_bound)
                comparison[f"b_ell_{ell:g}_relative_error"] = abs(bound - old_bound) / max(abs(old_bound), 1e-12)
            comparison["parameter_replay_pass"] = int(
                comparison["u_step_max_abs_error"] <= PARAMETER_ATOL
                and comparison["r_step_max_abs_error"] <= PARAMETER_ATOL
                and comparison["next_vector_max_abs_error"] <= PARAMETER_ATOL
            )
            comparison["forward_value_screen_pass"] = int(
                max(comparison["l0_abs_error"], comparison["lu_abs_error"], comparison["lr_abs_error"], comparison["delta_m_abs_error"], comparison["rho_abs_error"]) <= FORWARD_REPORT_ATOL
            )
            comparison_rows.append(comparison)
            log_handle.write(json.dumps({"index": index, "key": key, "comparison": comparison, "learning": forward_values}) + "\n")
            log_handle.flush()

    with (output / "checkpoint_forward_comparison.csv").open("w", newline="", encoding="utf-8") as handle:
        fields = list(comparison_rows[0].keys())
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader(); writer.writerows(comparison_rows)
    with (output / "checkpoint_identity_checks.csv").open("w", newline="", encoding="utf-8") as handle:
        fields = list(snapshot_identity_rows[0].keys())
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader(); writer.writerows(snapshot_identity_rows)
    with (output / "checkpoint_learning_metrics.csv").open("w", newline="", encoding="utf-8") as handle:
        fields = list(learning_rows[0].keys())
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader(); writer.writerows(learning_rows)

    source = {
        "audit_timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "historical_metadata": {},
        "current_files": {},
        "replay_resume_note": "The replay metadata records a resume after a runner source change; the pre-resume source file was not found in the workspace.",
        "source_version_status": "PARTIALLY_VERIFIED",
    }
    for name, result_dir in (("engineering", ROOT / "results/cifar10_natural_finite_step_engineering"), ("development", development_result), ("formal", formal_result), ("replay", replay_result)):
        metadata_path = result_dir / "metadata.json"
        if metadata_path.exists():
            metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
            source["historical_metadata"][name] = {
                "config_path": metadata.get("config_path"),
                "created_at": metadata.get("created_at"),
                "design_signature": metadata.get("design_signature"),
                "code_hashes": metadata.get("code_hashes"),
                "resumed_from_design_signature": metadata.get("resumed_from_design_signature"),
                "resume_design_signature": metadata.get("resume_design_signature"),
            }
    for relative in (
        "scripts/run_natural_finite_step_validation.py",
        "scripts/analyze_natural_finite_step_development.py",
        "scripts/analyze_natural_finite_step_formal.py",
        "scripts/verify_natural_finite_step_replay.py",
        "scripts/compare_natural_finite_step_replay.py",
        "controlcore/experiment.py", "controlcore/horizon_branches.py", "controlcore/model.py",
    ):
        path = ROOT / relative
        source["current_files"][relative] = sha256_file(path)
    (output / "source_snapshot.json").write_text(json.dumps(source, indent=2, default=str) + "\n", encoding="utf-8")

    manifest_paths = [args.config, formal_result / "summary.csv", replay_result / "summary.csv", output / "checkpoint_forward_comparison.csv", output / "checkpoint_learning_metrics.csv"]
    with (output / "SHA256SUMS.txt").open("w", encoding="utf-8") as handle:
        for path in manifest_paths:
            handle.write(f"{sha256_file(path)}  {path}\n")
        for path in sorted(checkpoint_paths):
            handle.write(f"{sha256_file(path)}  {path}\n")

    print(json.dumps({
        "status": "PASS",
        "checkpoints": len(comparison_rows),
        "learning_rows": len(learning_rows),
        "parameter_replay_pass_count": int(sum(row["parameter_replay_pass"] for row in comparison_rows)),
        "forward_value_screen_pass_count": int(sum(row["forward_value_screen_pass"] for row in comparison_rows)),
        "out": str(output),
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
