"""Download ERA5 single-level data in FL-friendly monthly chunks.

The Copernicus CDS API may return a ZIP archive even when NetCDF is requested.
This script stores the raw response as ``.zip`` and extracts the contained
NetCDF files into one directory per region-year-month.

Examples
--------
Small smoke download:
    python scripts/download_era5_monthly.py --regions europe --years 2018 --months 1

Two regions, three years:
    python scripts/download_era5_monthly.py \
        --regions europe,east_asia --years 2018:2020

Faster low-resolution pilot:
    python scripts/download_era5_monthly.py --regions europe --years 2018 --grid 2.5
"""

from __future__ import annotations

import argparse
import calendar
import os
import shutil
import time
import zipfile
from pathlib import Path
from typing import Iterable

import cdsapi


DATASET = "reanalysis-era5-single-levels"

DEFAULT_VARIABLES = [
    "2m_temperature",
    "2m_dewpoint_temperature",
    "surface_pressure",
    "10m_u_component_of_wind",
    "10m_v_component_of_wind",
    "total_precipitation",
]

DEFAULT_TIMES = ["00:00", "06:00", "12:00", "18:00"]

# ERA5 area order: North, West, South, East.
REGIONS = {
    "europe": [75, -30, 25, 45],
    "north_america": [75, -170, 15, -50],
    "east_asia": [55, 90, 15, 150],
    "south_asia": [35, 60, -10, 110],
    "tropics": [23.5, -180, -23.5, 180],
    "arctic": [90, -180, 66.5, 180],
    "south_america": [15, -85, -60, -30],
    "africa": [38, -20, -35, 55],
    "australia": [-10, 110, -45, 155],
}


def _parse_list(value: str) -> list[str]:
    return [item.strip() for item in value.split(",") if item.strip()]


def _parse_int_range(value: str, valid_min: int, valid_max: int) -> list[int]:
    values: list[int] = []
    for part in _parse_list(value):
        if ":" in part:
            start_s, end_s = part.split(":", 1)
            start, end = int(start_s), int(end_s)
            values.extend(range(start, end + 1))
        else:
            values.append(int(part))
    unique = sorted(set(values))
    bad = [v for v in unique if v < valid_min or v > valid_max]
    if bad:
        raise ValueError(f"values out of range [{valid_min}, {valid_max}]: {bad}")
    return unique


def _selected_regions(value: str) -> dict[str, list[float]]:
    if value == "all":
        return REGIONS
    names = _parse_list(value)
    missing = [name for name in names if name not in REGIONS]
    if missing:
        available = ", ".join(sorted(REGIONS))
        raise ValueError(f"unknown regions {missing}; available: {available}")
    return {name: REGIONS[name] for name in names}


def _is_zip(path: Path) -> bool:
    with path.open("rb") as f:
        return f.read(4) == b"PK\x03\x04"


def _extract_response(download_path: Path, extract_dir: Path, keep_zip: bool) -> None:
    extract_dir.mkdir(parents=True, exist_ok=True)
    if _is_zip(download_path):
        with zipfile.ZipFile(download_path) as zf:
            zf.extractall(extract_dir)
    else:
        # Older CDS responses or some requests can produce a single NetCDF file.
        shutil.copy2(download_path, extract_dir / "data.nc")
    if not keep_zip:
        download_path.unlink(missing_ok=True)


def _done_marker(extract_dir: Path) -> Path:
    return extract_dir / ".download_complete"


def _is_complete(extract_dir: Path) -> bool:
    return _done_marker(extract_dir).exists() and any(extract_dir.glob("*.nc"))


def _days_for_month(year: int, month: int) -> list[str]:
    _, num_days = calendar.monthrange(year, month)
    return [f"{day:02d}" for day in range(1, num_days + 1)]


def _iter_jobs(
    regions: dict[str, list[float]], years: Iterable[int], months: Iterable[int]
) -> Iterable[tuple[str, list[float], int, int]]:
    for region_name, area in regions.items():
        for year in years:
            for month in months:
                yield region_name, area, year, month


def _request(
    *,
    variables: list[str],
    year: int,
    month: int,
    times: list[str],
    area: list[float],
    grid: float | None,
) -> dict:
    request = {
        "product_type": ["reanalysis"],
        "variable": variables,
        "year": [str(year)],
        "month": [f"{month:02d}"],
        "day": _days_for_month(year, month),
        "time": times,
        "data_format": "netcdf",
        "download_format": "unarchived",
        "area": area,
    }
    if grid is not None:
        request["grid"] = [grid, grid]
    return request


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out-dir",
        default=os.environ.get("ERA5_OUT_DIR", "data/raw/era5/single_levels"),
        help="Output directory for downloaded and extracted ERA5 chunks.",
    )
    parser.add_argument(
        "--regions",
        default=os.environ.get("ERA5_REGIONS", "all"),
        help="Comma-separated region names, or 'all'.",
    )
    parser.add_argument(
        "--years",
        default=os.environ.get("ERA5_YEARS", "2018:2024"),
        help="Comma-separated years or inclusive ranges, e.g. 2018,2020:2022.",
    )
    parser.add_argument(
        "--months",
        default=os.environ.get("ERA5_MONTHS", "1:12"),
        help="Comma-separated months or inclusive ranges, e.g. 1,6:8.",
    )
    parser.add_argument(
        "--variables",
        default=os.environ.get("ERA5_VARIABLES", ",".join(DEFAULT_VARIABLES)),
        help="Comma-separated CDS variable names.",
    )
    parser.add_argument(
        "--times",
        default=os.environ.get("ERA5_TIMES", ",".join(DEFAULT_TIMES)),
        help="Comma-separated times, e.g. 00:00,06:00,12:00,18:00.",
    )
    parser.add_argument(
        "--grid",
        type=float,
        default=float(os.environ.get("ERA5_GRID", "1.0")),
        help="Output grid spacing in degrees. Use 1.0 for pilot, 2.5 for smoke.",
    )
    parser.add_argument(
        "--no-grid",
        action="store_true",
        help="Do not send a grid option; downloads native ERA5 resolution.",
    )
    parser.add_argument(
        "--keep-zip",
        action="store_true",
        help="Keep raw CDS ZIP responses after extraction.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Re-download chunks even when .download_complete exists.",
    )
    parser.add_argument(
        "--sleep",
        type=float,
        default=float(os.environ.get("ERA5_SLEEP", "1.0")),
        help="Seconds to sleep between requests.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print planned jobs without downloading.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    regions = _selected_regions(args.regions)
    years = _parse_int_range(args.years, 1940, 2100)
    months = _parse_int_range(args.months, 1, 12)
    variables = _parse_list(args.variables)
    times = _parse_list(args.times)
    grid = None if args.no_grid else args.grid

    jobs = list(_iter_jobs(regions, years, months))
    print(f"planned jobs: {len(jobs)}")
    print(f"regions: {', '.join(regions)}")
    print(f"years: {years}")
    print(f"months: {months}")
    print(f"variables: {variables}")
    print(f"times: {times}")
    print(f"grid: {grid if grid is not None else 'native'}")

    if args.dry_run:
        for region_name, _area, year, month in jobs:
            print(f"DRY RUN {region_name} {year}-{month:02d}")
        return

    client = cdsapi.Client()
    for idx, (region_name, area, year, month) in enumerate(jobs, start=1):
        stem = f"era5_{region_name}_{year}_{month:02d}"
        extract_dir = out_dir / stem
        zip_path = out_dir / f"{stem}.zip"
        tmp_path = out_dir / f"{stem}.download"

        if _is_complete(extract_dir) and not args.overwrite:
            print(f"[{idx}/{len(jobs)}] skip complete {stem}")
            continue

        if args.overwrite and extract_dir.exists():
            shutil.rmtree(extract_dir)
        tmp_path.unlink(missing_ok=True)

        print(f"[{idx}/{len(jobs)}] download {stem}")
        request = _request(
            variables=variables,
            year=year,
            month=month,
            times=times,
            area=area,
            grid=grid,
        )
        client.retrieve(DATASET, request, str(tmp_path))
        tmp_path.replace(zip_path)

        print(f"[{idx}/{len(jobs)}] extract {stem}")
        _extract_response(zip_path, extract_dir, keep_zip=args.keep_zip)
        _done_marker(extract_dir).write_text("ok\n", encoding="utf-8")

        if args.sleep > 0:
            time.sleep(args.sleep)


if __name__ == "__main__":
    main()
