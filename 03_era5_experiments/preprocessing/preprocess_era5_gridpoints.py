#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import xarray as xr

DEFAULT_REGIONS = [
    "europe",
    "north_america",
    "east_asia",
    "south_asia",
    "tropics",
    "arctic",
    "south_america",
    "africa",
    "australia",
]
DEFAULT_VARS = ["t2m", "d2m", "sp", "u10", "v10", "tp"]
INSTANT_FILE = "data_stream-oper_stepType-instant.nc"
ACCUM_FILE = "data_stream-oper_stepType-accum.nc"


@dataclass(frozen=True)
class GridRegionProduct:
    region: str
    num_steps: int
    num_grid_points: int
    start_time: str
    end_time: str
    raw_path: str
    meta_path: str
    train_steps: int
    val_steps: int
    test_steps: int
    train_windows_per_grid: int
    val_windows_per_grid: int
    test_windows_per_grid: int


def _parse_list(value: str) -> list[str]:
    return [item.strip() for item in value.split(",") if item.strip()]


def _parse_years(value: str) -> list[int]:
    years: list[int] = []
    for part in _parse_list(value):
        if ":" in part:
            start_s, end_s = part.split(":", 1)
            years.extend(range(int(start_s), int(end_s) + 1))
        else:
            years.append(int(part))
    return sorted(set(years))


def _open_month_dataset(month_dir: Path) -> xr.Dataset:
    datasets: list[xr.Dataset] = []
    for name in [INSTANT_FILE, ACCUM_FILE]:
        path = month_dir / name
        if path.exists():
            datasets.append(xr.open_dataset(path))
    if not datasets:
        raise FileNotFoundError(f"no NetCDF files found in {month_dir}")
    try:
        return xr.merge(datasets, compat="override", join="outer")
    except Exception:
        for ds in datasets:
            ds.close()
        raise


def _time_dim(ds: xr.Dataset) -> str:
    if "valid_time" in ds.sizes:
        return "valid_time"
    if "time" in ds.sizes:
        return "time"
    raise KeyError("expected valid_time or time dimension")


def _month_dir(raw_dir: Path, region: str, year: int, month: int) -> Path:
    path = raw_dir / f"era5_{region}_{year}_{month:02d}"
    if not path.exists():
        raise FileNotFoundError(f"missing ERA5 month directory: {path}")
    done = path / ".download_complete"
    if not done.exists():
        raise FileNotFoundError(f"missing completion marker: {done}")
    return path


def _split_indices(times: np.ndarray, train_years: set[int], val_years: set[int], test_years: set[int]) -> dict[str, np.ndarray]:
    years = pd.to_datetime(times).year
    return {
        "train": np.flatnonzero(np.isin(years, list(train_years))),
        "val": np.flatnonzero(np.isin(years, list(val_years))),
        "test": np.flatnonzero(np.isin(years, list(test_years))),
    }


def _windows_per_grid(indices: np.ndarray, input_steps: int, output_steps: int) -> int:
    if indices.size == 0:
        return 0
    return max(0, int(indices.size) - int(input_steps) - int(output_steps) + 1)


def _load_month_values(ds: xr.Dataset, variables: list[str]) -> np.ndarray:
    time_dim = _time_dim(ds)
    if "latitude" not in ds.coords or "longitude" not in ds.coords:
        raise KeyError("expected latitude/longitude coordinates")
    n_time = int(ds.sizes[time_dim])
    n_grid = int(ds.sizes["latitude"] * ds.sizes["longitude"])
    out = np.full((n_time, n_grid, len(variables)), np.nan, dtype=np.float32)
    for col, var in enumerate(variables):
        if var not in ds.data_vars:
            continue
        da = ds[var].transpose(time_dim, "latitude", "longitude")
        values = np.asarray(da.values, dtype=np.float32).reshape(n_time, n_grid)
        out[:, :, col] = values
    return out


def _scan_region_months(raw_dir: Path, region: str, years: list[int], months: list[int]) -> tuple[list[Path], list[np.ndarray], np.ndarray, np.ndarray]:
    month_dirs: list[Path] = []
    time_blocks: list[np.ndarray] = []
    lat: np.ndarray | None = None
    lon: np.ndarray | None = None
    for year in years:
        for month in months:
            month_dir = _month_dir(raw_dir, region, year, month)
            ds = _open_month_dataset(month_dir)
            try:
                time_dim = _time_dim(ds)
                month_time = pd.to_datetime(ds[time_dim].values).to_numpy(dtype="datetime64[ns]")
                month_lat = np.asarray(ds["latitude"].values, dtype=np.float32)
                month_lon = np.asarray(ds["longitude"].values, dtype=np.float32)
                if lat is None:
                    lat = month_lat
                    lon = month_lon
                elif not (np.array_equal(lat, month_lat) and np.array_equal(lon, month_lon)):
                    raise ValueError(f"latitude/longitude grid changed within region {region}: {month_dir}")
                month_dirs.append(month_dir)
                time_blocks.append(month_time)
            finally:
                ds.close()
    if lat is None or lon is None:
        raise RuntimeError(f"no months found for {region}")
    return month_dirs, time_blocks, lat, lon


def _write_clients_csv(products: list[GridRegionProduct], out_dir: Path) -> None:
    with (out_dir / "clients.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "client_id",
                "num_grid_points",
                "num_steps",
                "train_steps",
                "val_steps",
                "test_steps",
                "train_windows_per_grid",
                "val_windows_per_grid",
                "test_windows_per_grid",
                "raw_path",
                "meta_path",
                "start_time",
                "end_time",
            ],
        )
        writer.writeheader()
        for product in products:
            row = asdict(product)
            row["client_id"] = row.pop("region")
            writer.writerow(row)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Preprocess ERA5 region NetCDF files into lazy grid-point FL arrays.")
    parser.add_argument("--raw-dir", default="data/raw/era5/single_levels")
    parser.add_argument("--out", default="data/prepared/era5_gridpoints_v1")
    parser.add_argument("--regions", default=",".join(DEFAULT_REGIONS))
    parser.add_argument("--years", default="2018:2024")
    parser.add_argument("--months", default="1:12")
    parser.add_argument("--variables", default=",".join(DEFAULT_VARS))
    parser.add_argument("--train-years", default="2018:2022")
    parser.add_argument("--val-years", default="2023")
    parser.add_argument("--test-years", default="2024")
    parser.add_argument("--input-window-steps", type=int, default=224)
    parser.add_argument("--output-window-steps", type=int, default=28)
    parser.add_argument("--target-variables", default="t2m,tp")
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    raw_dir = Path(args.raw_dir)
    out_dir = Path(args.out)
    region_dir = out_dir / "regions"
    regions = _parse_list(args.regions)
    years = _parse_years(args.years)
    months = _parse_years(args.months)
    variables = _parse_list(args.variables)
    target_variables = _parse_list(args.target_variables)
    train_years = set(_parse_years(args.train_years))
    val_years = set(_parse_years(args.val_years))
    test_years = set(_parse_years(args.test_years))

    missing_targets = [var for var in target_variables if var not in variables]
    if missing_targets:
        raise KeyError(f"target variables must be present in variables: {missing_targets}")

    if out_dir.exists() and not args.overwrite:
        raise FileExistsError(f"{out_dir} already exists; use --overwrite to replace derived files")
    out_dir.mkdir(parents=True, exist_ok=True)
    region_dir.mkdir(exist_ok=True)

    print(f"raw_dir={raw_dir}")
    print(f"out={out_dir}")
    print(f"regions={regions}")
    print(f"years={years}, months={months}")
    print(f"variables={variables}")
    print(f"target_variables={target_variables}")

    global_sum = np.zeros(len(variables), dtype=np.float64)
    global_sumsq = np.zeros(len(variables), dtype=np.float64)
    global_count = np.zeros(len(variables), dtype=np.float64)
    products: list[GridRegionProduct] = []

    for region_idx, region in enumerate(regions, start=1):
        print(f"[{region_idx}/{len(regions)}] scanning {region}")
        month_dirs, time_blocks, lat_1d, lon_1d = _scan_region_months(raw_dir, region, years, months)
        times = np.concatenate(time_blocks).astype("datetime64[ns]")
        n_time = int(times.size)
        n_grid = int(lat_1d.size * lon_1d.size)
        raw_path = region_dir / f"{region}_raw.npy"
        meta_path = region_dir / f"{region}_meta.npz"
        raw = np.lib.format.open_memmap(raw_path, mode="w+", dtype=np.float32, shape=(n_time, n_grid, len(variables)))
        offset = 0
        for month_dir in month_dirs:
            ds = _open_month_dataset(month_dir)
            try:
                values = _load_month_values(ds, variables)
                next_offset = offset + values.shape[0]
                raw[offset:next_offset] = values
                offset = next_offset
            finally:
                ds.close()
        raw.flush()

        splits = _split_indices(times, train_years, val_years, test_years)
        train = np.asarray(raw[splits["train"]], dtype=np.float32)
        for col in range(len(variables)):
            vals = train[:, :, col]
            mask = np.isfinite(vals)
            global_sum[col] += float(np.nansum(vals))
            global_sumsq[col] += float(np.nansum(vals * vals))
            global_count[col] += float(np.sum(mask))
        del train

        lat_grid, lon_grid = np.meshgrid(lat_1d, lon_1d, indexing="ij")
        np.savez_compressed(
            meta_path,
            region=np.asarray(region),
            time=times,
            latitude=lat_grid.reshape(-1).astype(np.float32),
            longitude=lon_grid.reshape(-1).astype(np.float32),
            latitude_1d=lat_1d.astype(np.float32),
            longitude_1d=lon_1d.astype(np.float32),
            variables=np.asarray(variables),
            target_variables=np.asarray(target_variables),
            train_idx=splits["train"],
            val_idx=splits["val"],
            test_idx=splits["test"],
        )
        product = GridRegionProduct(
            region=region,
            num_steps=n_time,
            num_grid_points=n_grid,
            start_time=str(pd.to_datetime(times[0])),
            end_time=str(pd.to_datetime(times[-1])),
            raw_path=str(raw_path),
            meta_path=str(meta_path),
            train_steps=int(splits["train"].size),
            val_steps=int(splits["val"].size),
            test_steps=int(splits["test"].size),
            train_windows_per_grid=_windows_per_grid(splits["train"], args.input_window_steps, args.output_window_steps),
            val_windows_per_grid=_windows_per_grid(splits["val"], args.input_window_steps, args.output_window_steps),
            test_windows_per_grid=_windows_per_grid(splits["test"], args.input_window_steps, args.output_window_steps),
        )
        products.append(product)
        print(f"  grid={n_grid}, steps={n_time}, train windows/grid={product.train_windows_per_grid}")
        del raw

    mean = global_sum / np.maximum(global_count, 1.0)
    var = global_sumsq / np.maximum(global_count, 1.0) - mean * mean
    std = np.sqrt(np.maximum(var, 1e-12))
    std = np.where(std < 1e-8, 1.0, std).astype(np.float32)
    mean = mean.astype(np.float32)
    target_indices = np.asarray([variables.index(var) for var in target_variables], dtype=np.int64)
    np.savez_compressed(
        out_dir / "global_scaler.npz",
        variables=np.asarray(variables),
        target_variables=np.asarray(target_variables),
        target_indices=target_indices,
        mean=mean,
        std=std,
    )
    _write_clients_csv(products, out_dir)

    manifest = {
        "dataset": "era5",
        "task": "grid_point_multistep_forecasting",
        "root": str(out_dir),
        "raw_dir": str(raw_dir),
        "regions": [asdict(product) for product in products],
        "metadata": {
            "variables": variables,
            "feature_names": variables,
            "target_variables": target_variables,
            "target_features": target_variables,
            "time_step_hours": 6,
            "input_window_steps": int(args.input_window_steps),
            "output_window_steps": int(args.output_window_steps),
            "horizon_steps": int(args.output_window_steps),
            "horizon_hours": int(args.output_window_steps * 6),
            "train_years": sorted(train_years),
            "val_years": sorted(val_years),
            "test_years": sorted(test_years),
            "normalization": "global variable mean/std fitted on train years across all regions and grid points",
            "split": "temporal split over all grid points",
        },
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"wrote {out_dir / 'manifest.json'}")
    print(f"global mean={mean.tolist()}")
    print(f"global std={std.tolist()}")


if __name__ == "__main__":
    main()
