from __future__ import annotations

import csv
import hashlib
import json
import os
from pathlib import Path
import sys
from typing import Any

import torch
import yaml
import numpy as np
import scipy
import sklearn


ROOT = Path(__file__).resolve().parents[1]
ARRAY_COLUMNS = {"geometry", "context", "mean", "response", "geometry_u", "geometry_r"}


def software_versions() -> dict[str, Any]:
    return {"python": sys.version.split()[0], "numpy": np.__version__, "torch": str(torch.__version__), "scipy": scipy.__version__, "sklearn": sklearn.__version__, "cuda_build": torch.version.cuda, "cudnn": torch.backends.cudnn.version()}


def load_config(path: Path, ancestors: tuple[Path, ...] = ()) -> dict[str, Any]:
    path = path.resolve()
    if path in ancestors:
        raise ValueError("Cyclic configuration inheritance")
    value = yaml.safe_load(path.read_text())
    if not isinstance(value, dict):
        raise ValueError("Configuration must be a mapping")
    parent = value.pop("extends", None)
    if parent is None:
        return value
    base = load_config(path.parent / parent, (*ancestors, path))

    def merge(left, right):
        result = dict(left)
        for key, item in right.items():
            result[key] = merge(result[key], item) if isinstance(item, dict) and isinstance(result.get(key), dict) else item
        return result

    return merge(base, value)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def object_hash(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def code_hashes() -> dict[str, str]:
    paths = list((ROOT / "controlcore").glob("*.py"))
    paths += [ROOT / "scripts" / name for name in (
        "collect_natural_information.py", "fit_information_selectors.py",
        "freeze_information_increment.py", "run_information_increment.py", "analyze_information_increment.py",
    )]
    return {str(p.relative_to(ROOT)): sha256(p) for p in sorted(paths)}


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("w", encoding="utf-8") as handle:
        json.dump(value, handle, indent=2, sort_keys=True, allow_nan=False)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(tmp, path)


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("w", newline="", encoding="utf-8") as handle:
        if rows:
            fields = list(dict.fromkeys(key for row in rows for key in row))
            writer = csv.DictWriter(handle, fieldnames=fields)
            writer.writeheader()
            for row in rows:
                writer.writerow({key: json.dumps(value, allow_nan=False) if isinstance(value, (list, dict)) else value for key, value in row.items()})
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(tmp, path)


def read_csv(path: Path) -> list[dict[str, Any]]:
    rows = []
    with path.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            converted: dict[str, Any] = {}
            for key, value in row.items():
                if value == "":
                    converted[key] = None
                elif key in ARRAY_COLUMNS:
                    converted[key] = json.loads(value)
                else:
                    try:
                        converted[key] = int(value)
                    except ValueError:
                        try:
                            converted[key] = float(value)
                        except ValueError:
                            converted[key] = value
            rows.append(converted)
    return rows


def save_checkpoint(path: Path, value: dict[str, Any]) -> None:
    tmp = path.with_name(path.name + ".tmp")
    torch.save(value, tmp)
    with tmp.open("rb") as handle:
        os.fsync(handle.fileno())
    os.replace(tmp, path)


def training_contract(config: dict[str, Any]) -> dict[str, Any]:
    training = {key: value for key, value in config["training"].items() if key not in {"device", "threads"}}
    experiment = {key: config["experiment"][key] for key in ("rounds", "learning_rate", "local_epochs", "client_fraction", "dirichlet_alpha")}
    return {
        "dataset": config["dataset"], "partition": config["partition"],
        "training": training, "experiment": experiment,
        "server_optimizer": config.get("server_optimizer", {}),
        "history_window": config["information_increment"]["history_window"],
        "response_pool_size": config["information_increment"]["response_pool_size"],
        "response_examples": config["information_increment"]["response_examples"],
        "response_seed": config["information_increment"]["response_seed"],
        "evaluation_batch_size": config["evaluation"]["batch_size"],
    }


def dataset_hashes(config: dict[str, Any]) -> dict[str, str]:
    root = Path(config["dataset"]["root"]).resolve() / "cifar-10-batches-py"
    paths = [*root.glob("data_batch_*"), root / "test_batch", root / "batches.meta"]
    if len(paths) != 7 or any(not path.is_file() for path in paths):
        raise ValueError("CIFAR-10 must already be downloaded and extracted")
    return {str(p.name): sha256(p) for p in sorted(paths)}
