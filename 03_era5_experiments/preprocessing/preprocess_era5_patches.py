#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

DEFAULT_STATS = ["mean", "std", "min", "max"]


@dataclass(frozen=True)
class PatchRegionProduct:
    region: str
    num_steps: int
    num_patches: int
    patch_size: int
    stride: int
    start_time: str
    end_time: str
    raw_path: str
    meta_path: str
    train_steps: int
    val_steps: int
    test_steps: int
    train_windows_per_patch: int
    val_windows_per_patch: int
    test_windows_per_patch: int


def _windows_per_patch(indices: np.ndarray, input_steps: int, horizon_steps: int) -> int:
    if indices.size == 0:
        return 0
    return max(0, int(indices.size) - int(input_steps) - int(horizon_steps) + 1)


def _feature_names(variables: list[str], stats: list[str]) -> list[str]:
    # _patch_stats concatenates blocks as [all means, all stds, all mins, all maxs].
    return [f"{var}_{stat}" for stat in stats for var in variables]


def _candidate_patches(n_lat: int, n_lon: int, patch_size: int, stride: int) -> list[tuple[int, int]]:
    out: list[tuple[int, int]] = []
    if n_lat < patch_size or n_lon < patch_size:
        return out
    for i in range(0, n_lat - patch_size + 1, stride):
        for j in range(0, n_lon - patch_size + 1, stride):
            out.append((i, j))
    return out


def _patch_stats(block: np.ndarray) -> np.ndarray:
    # block: [T, patch_lat, patch_lon, V]
    mean = np.nanmean(block, axis=(1, 2))
    std = np.nanstd(block, axis=(1, 2))
    minv = np.nanmin(block, axis=(1, 2))
    maxv = np.nanmax(block, axis=(1, 2))
    return np.concatenate([mean, std, minv, maxv], axis=1).astype(np.float32)


def _write_clients(products: list[PatchRegionProduct], out_dir: Path) -> None:
    with (out_dir / "clients.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["client_id"] + [k for k in asdict(products[0]).keys() if k != "region"])
        writer.writeheader()
        for product in products:
            row = asdict(product)
            row["client_id"] = row.pop("region")
            writer.writerow(row)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build ERA5 regional patch-stat forecasting dataset from grid-point arrays.")
    parser.add_argument("--grid-root", default="data/prepared/era5_gridpoints_v1")
    parser.add_argument("--out", default="data/prepared/era5_patches_v1")
    parser.add_argument("--patch-size", type=int, default=7)
    parser.add_argument("--stride", type=int, default=7)
    parser.add_argument("--max-patches-per-region", type=int, default=128)
    parser.add_argument("--patch-seed", type=int, default=20260529)
    parser.add_argument("--input-window-steps", type=int, default=56)
    parser.add_argument("--horizon-steps", type=int, default=4)
    parser.add_argument("--target-features", default="t2m_mean,tp_mean")
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    grid_root = Path(args.grid_root)
    out_dir = Path(args.out)
    region_out = out_dir / "regions"
    if out_dir.exists() and not args.overwrite:
        raise FileExistsError(f"{out_dir} already exists; use --overwrite")
    out_dir.mkdir(parents=True, exist_ok=True)
    region_out.mkdir(exist_ok=True)
    manifest = json.loads((grid_root / "manifest.json").read_text(encoding="utf-8"))
    metadata = manifest["metadata"]
    variables = [str(v) for v in metadata["variables"]]
    stats = list(DEFAULT_STATS)
    feature_names = _feature_names(variables, stats)
    target_features = [v.strip() for v in args.target_features.split(",") if v.strip()]
    target_indices = [feature_names.index(name) for name in target_features]
    rng = np.random.default_rng(int(args.patch_seed))

    global_sum = np.zeros(len(feature_names), dtype=np.float64)
    global_sumsq = np.zeros(len(feature_names), dtype=np.float64)
    global_count = np.zeros(len(feature_names), dtype=np.float64)
    products: list[PatchRegionProduct] = []

    for region_idx, region in enumerate(manifest["regions"], start=1):
        region_name = str(region["region"])
        print(f"[{region_idx}/{len(manifest['regions'])}] {region_name}", flush=True)
        meta = np.load(region["meta_path"], allow_pickle=True)
        raw = np.load(region["raw_path"], mmap_mode="r")
        lat_1d = np.asarray(meta["latitude_1d"], dtype=np.float32)
        lon_1d = np.asarray(meta["longitude_1d"], dtype=np.float32)
        n_time, n_grid, n_var = raw.shape
        n_lat = int(lat_1d.size)
        n_lon = int(lon_1d.size)
        if n_lat * n_lon != n_grid:
            raise ValueError(f"{region_name}: cannot reshape {n_grid} grid points into {n_lat}x{n_lon}")
        candidates = _candidate_patches(n_lat, n_lon, int(args.patch_size), int(args.stride))
        if not candidates:
            raise ValueError(f"{region_name}: no candidate patches")
        if int(args.max_patches_per_region) > 0 and len(candidates) > int(args.max_patches_per_region):
            keep = np.sort(rng.choice(len(candidates), size=int(args.max_patches_per_region), replace=False))
            patches = [candidates[int(idx)] for idx in keep]
        else:
            patches = candidates
        n_patch = len(patches)
        patch_path = region_out / f"{region_name}_patches.npy"
        patch_meta_path = region_out / f"{region_name}_patches_meta.npz"
        patch_arr = np.lib.format.open_memmap(patch_path, mode="w+", dtype=np.float32, shape=(n_time, n_patch, len(feature_names)))
        grid = raw.reshape(n_time, n_lat, n_lon, n_var)
        centers_lat: list[float] = []
        centers_lon: list[float] = []
        patch_rows: list[int] = []
        patch_cols: list[int] = []
        for patch_idx, (row, col) in enumerate(patches):
            block = np.asarray(grid[:, row : row + int(args.patch_size), col : col + int(args.patch_size), :], dtype=np.float32)
            patch_arr[:, patch_idx, :] = _patch_stats(block)
            center_row = row + int(args.patch_size) // 2
            center_col = col + int(args.patch_size) // 2
            centers_lat.append(float(lat_1d[center_row]))
            centers_lon.append(float(lon_1d[center_col]))
            patch_rows.append(int(row))
            patch_cols.append(int(col))
        patch_arr.flush()
        train_idx = np.asarray(meta["train_idx"], dtype=np.int64)
        train = np.asarray(patch_arr[train_idx], dtype=np.float32)
        flat = train.reshape(-1, len(feature_names))
        mask = np.isfinite(flat)
        vals = np.where(mask, flat, 0.0)
        global_sum += vals.sum(axis=0)
        global_sumsq += (vals * vals).sum(axis=0)
        global_count += mask.sum(axis=0)
        np.savez_compressed(
            patch_meta_path,
            region=np.asarray(region_name),
            time=np.asarray(meta["time"]),
            variables=np.asarray(variables),
            stats=np.asarray(stats),
            feature_names=np.asarray(feature_names),
            target_features=np.asarray(target_features),
            target_indices=np.asarray(target_indices, dtype=np.int64),
            patch_size=np.asarray(int(args.patch_size), dtype=np.int64),
            stride=np.asarray(int(args.stride), dtype=np.int64),
            patch_row=np.asarray(patch_rows, dtype=np.int64),
            patch_col=np.asarray(patch_cols, dtype=np.int64),
            patch_center_lat=np.asarray(centers_lat, dtype=np.float32),
            patch_center_lon=np.asarray(centers_lon, dtype=np.float32),
            train_idx=train_idx,
            val_idx=np.asarray(meta["val_idx"], dtype=np.int64),
            test_idx=np.asarray(meta["test_idx"], dtype=np.int64),
        )
        products.append(
            PatchRegionProduct(
                region=region_name,
                num_steps=int(n_time),
                num_patches=int(n_patch),
                patch_size=int(args.patch_size),
                stride=int(args.stride),
                start_time=str(np.asarray(meta["time"])[0]),
                end_time=str(np.asarray(meta["time"])[-1]),
                raw_path=str(patch_path),
                meta_path=str(patch_meta_path),
                train_steps=int(train_idx.size),
                val_steps=int(np.asarray(meta["val_idx"]).size),
                test_steps=int(np.asarray(meta["test_idx"]).size),
                train_windows_per_patch=_windows_per_patch(train_idx, int(args.input_window_steps), int(args.horizon_steps)),
                val_windows_per_patch=_windows_per_patch(np.asarray(meta["val_idx"]), int(args.input_window_steps), int(args.horizon_steps)),
                test_windows_per_patch=_windows_per_patch(np.asarray(meta["test_idx"]), int(args.input_window_steps), int(args.horizon_steps)),
            )
        )
        print(f"  patches={n_patch}, wrote={patch_path}", flush=True)

    mean = global_sum / np.maximum(global_count, 1.0)
    var = global_sumsq / np.maximum(global_count, 1.0) - mean * mean
    std = np.sqrt(np.maximum(var, 1e-12))
    std[std == 0] = 1.0
    np.savez_compressed(
        out_dir / "global_scaler.npz",
        mean=mean.astype(np.float32),
        std=std.astype(np.float32),
        feature_names=np.asarray(feature_names),
        target_features=np.asarray(target_features),
        target_indices=np.asarray(target_indices, dtype=np.int64),
    )
    manifest_out = {
        "dataset": "era5",
        "task": "regional_patch_forecasting",
        "source": str(grid_root),
        "regions": [asdict(product) for product in products],
        "metadata": {
            "variables": variables,
            "stats": stats,
            "feature_names": feature_names,
            "target_features": target_features,
            "time_step_hours": int(metadata.get("time_step_hours", 6)),
            "input_window_steps": int(args.input_window_steps),
            "horizon_steps": int(args.horizon_steps),
            "horizon_hours": int(args.horizon_steps) * int(metadata.get("time_step_hours", 6)),
            "train_years": metadata.get("train_years", [2018, 2019, 2020, 2021, 2022]),
            "val_years": metadata.get("val_years", [2023]),
            "test_years": metadata.get("test_years", [2024]),
            "patch_size": int(args.patch_size),
            "stride": int(args.stride),
            "max_patches_per_region": int(args.max_patches_per_region),
            "normalization": "global feature mean/std fitted on train years across all regions and patches",
        },
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest_out, indent=2), encoding="utf-8")
    _write_clients(products, out_dir)
    print(f"wrote {out_dir}")


if __name__ == "__main__":
    main()
