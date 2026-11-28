from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import Dataset


@dataclass(frozen=True)
class ClientSplits:
    region: str
    train: Dataset[Any]
    control: Dataset[Any]
    audit: Dataset[Any]
    validation: Dataset[Any]
    test: Dataset[Any]


@dataclass(frozen=True)
class Era5Data:
    clients: list[ClientSplits]
    input_dim: int
    output_dim: int
    feature_names: list[str]
    target_names: list[str]
    target_mean: np.ndarray
    target_std: np.ndarray
    split_bounds: dict[str, tuple[str, str]]


class PatchWindowDataset(Dataset[tuple[torch.Tensor, torch.Tensor, torch.Tensor]]):
    """Patch-stat windows whose complete input/target span stays inside one period."""

    def __init__(
        self,
        *,
        raw_path: str | Path,
        time: np.ndarray,
        period_start: str,
        period_end: str,
        input_steps: int,
        horizon_steps: int,
        mean: np.ndarray,
        std: np.ndarray,
        target_indices: list[int],
        max_examples: int | None,
        sample_seed: int,
    ) -> None:
        self.raw = np.load(raw_path, mmap_mode="r")
        self.input_steps = int(input_steps)
        self.horizon_steps = int(horizon_steps)
        self.mean = np.asarray(mean, dtype=np.float32)
        self.std = np.asarray(std, dtype=np.float32)
        self.target_indices = np.asarray(target_indices, dtype=np.int64)
        self.target_mean = self.mean[self.target_indices]
        self.target_std = self.std[self.target_indices]
        self.sample_seed = int(sample_seed)

        times = np.asarray(time).astype("datetime64[ns]")
        self.time = times
        start_bound = np.datetime64(period_start, "ns")
        end_bound = np.datetime64(period_end, "ns")
        last_start = len(times) - self.input_steps - self.horizon_steps + 1
        candidates = np.arange(max(0, last_start), dtype=np.int64)
        targets = candidates + self.input_steps + self.horizon_steps - 1
        inside = (times[candidates] >= start_bound) & (times[targets] < end_bound)
        self.starts = candidates[inside]
        self.num_patches = int(self.raw.shape[1])
        self.full_examples = int(self.starts.size * self.num_patches)
        if max_examples is None or int(max_examples) <= 0:
            self.max_examples = self.full_examples
        else:
            self.max_examples = min(self.full_examples, int(max_examples))

    def set_sampling_seed(self, seed: int) -> None:
        self.sample_seed = int(seed)

    def __len__(self) -> int:
        return self.max_examples

    def _map_index(self, index: int) -> tuple[int, int]:
        if self.full_examples <= 0:
            raise IndexError("Empty ERA5 period dataset")
        mapped = (
            int(index) * 1_103_515_245 + self.sample_seed * 97_531 + 12_345
        ) % self.full_examples
        start_pos = mapped // self.num_patches
        patch_pos = mapped % self.num_patches
        return int(self.starts[start_pos]), int(patch_pos)

    def sample_coordinates(self, index: int) -> dict[str, Any]:
        """Return the physical coordinates used by a deterministic sample index."""
        start, patch = self._map_index(index)
        target = start + self.input_steps + self.horizon_steps - 1
        return {
            "sample_index": int(index),
            "start_index": start,
            "patch_index": patch,
            "target_index": target,
            "input_start_time": self.time[start],
            "target_time": self.time[target],
        }

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        start, patch = self._map_index(index)
        x_raw = np.asarray(
            self.raw[start : start + self.input_steps, patch, :], dtype=np.float32
        )
        target = start + self.input_steps + self.horizon_steps - 1
        y_raw = np.asarray(
            self.raw[target, patch, :][self.target_indices], dtype=np.float32
        )
        x_norm = (x_raw - self.mean) / self.std
        y_norm = (y_raw - self.target_mean) / self.target_std
        x_norm = np.nan_to_num(x_norm, nan=0.0, posinf=0.0, neginf=0.0)
        y_norm = np.nan_to_num(y_norm, nan=0.0, posinf=0.0, neginf=0.0)
        y_raw = np.nan_to_num(y_raw, nan=0.0, posinf=0.0, neginf=0.0)
        return (
            torch.from_numpy(x_norm.astype(np.float32)),
            torch.from_numpy(y_norm.astype(np.float32)),
            torch.from_numpy(y_raw.astype(np.float32)),
        )


def _resolve(project_root: Path, path: str | Path) -> Path:
    candidate = Path(path)
    return candidate if candidate.is_absolute() else project_root / candidate


def load_era5_data(config: dict[str, Any], project_root: str | Path) -> Era5Data:
    root = _resolve(Path(project_root), config["dataset"]["root"])
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    if manifest.get("task") != "regional_patch_forecasting":
        raise ValueError("E7 requires the regional_patch_forecasting dataset")

    metadata = manifest["metadata"]
    scaler = np.load(root / "global_scaler.npz", allow_pickle=True)
    mean = np.asarray(scaler["mean"], dtype=np.float32)
    std = np.asarray(scaler["std"], dtype=np.float32)
    target_indices = [int(value) for value in scaler["target_indices"]]
    periods = {
        str(name): (str(bounds["start"]), str(bounds["end"]))
        for name, bounds in config["temporal_splits"].items()
    }
    required = {"train", "control", "audit", "validation", "test"}
    if set(periods) != required:
        raise ValueError(f"temporal_splits must be exactly {sorted(required)}")

    dataset_cfg = config["dataset"]
    limits = {
        "train": dataset_cfg.get("max_train_examples", 0),
        "control": dataset_cfg.get("max_probe_examples", 0),
        "audit": dataset_cfg.get("max_probe_examples", 0),
        "validation": dataset_cfg.get("max_eval_examples", 0),
        "test": dataset_cfg.get("max_eval_examples", 0),
    }
    base_seed = int(dataset_cfg.get("sample_seed", 20260529))
    clients: list[ClientSplits] = []
    for region_index, region in enumerate(manifest["regions"]):
        meta_path = _resolve(Path(project_root), region["meta_path"])
        raw_path = _resolve(Path(project_root), region["raw_path"])
        meta = np.load(meta_path, allow_pickle=True)
        common = {
            "raw_path": raw_path,
            "time": np.asarray(meta["time"]),
            "input_steps": int(metadata["input_window_steps"]),
            "horizon_steps": int(metadata["horizon_steps"]),
            "mean": mean,
            "std": std,
            "target_indices": target_indices,
        }
        split_data: dict[str, Dataset[Any]] = {}
        for split_index, split in enumerate(["train", "control", "audit", "validation", "test"]):
            start, end = periods[split]
            split_data[split] = PatchWindowDataset(
                period_start=start,
                period_end=end,
                max_examples=limits[split],
                sample_seed=base_seed + region_index * 1009 + split_index * 104729,
                **common,
            )
            if len(split_data[split]) == 0:
                raise ValueError(f"{region['region']} has no examples in split {split}")
        clients.append(
            ClientSplits(
                region=str(region["region"]),
                train=split_data["train"],
                control=split_data["control"],
                audit=split_data["audit"],
                validation=split_data["validation"],
                test=split_data["test"],
            )
        )

    return Era5Data(
        clients=clients,
        input_dim=len(metadata["feature_names"]),
        output_dim=len(metadata["target_features"]),
        feature_names=[str(value) for value in metadata["feature_names"]],
        target_names=[str(value) for value in metadata["target_features"]],
        target_mean=mean[target_indices],
        target_std=std[target_indices],
        split_bounds=periods,
    )
