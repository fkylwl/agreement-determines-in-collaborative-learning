from __future__ import annotations

from pathlib import Path
from typing import Any

from .base import ClientPartition, DataManifest, write_manifest
from .partitioning import write_client_table


def _count_region_examples(path: str | None, time_dim: str) -> int:
    if path is None:
        return 0
    try:
        import xarray as xr
    except ImportError as exc:
        raise ImportError("ERA5 NetCDF counting requires optional dependency xarray") from exc

    dataset = xr.open_dataset(path)
    try:
        if time_dim not in dataset.sizes:
            raise KeyError(f"time_dim {time_dim!r} not found in {path}")
        return int(dataset.sizes[time_dim])
    finally:
        dataset.close()


def prepare_era5_manifest(config: dict[str, Any], out_dir: str | Path) -> DataManifest:
    """Prepare an ERA5 region-client manifest.

    The raw NetCDF/Zarr files are expected to be downloaded separately. This
    function records region definitions and, when paths exist, counts time steps.
    """

    out_dir = Path(out_dir)
    time_dim = str(config.get("time_dim", "time"))
    variables = list(config.get("variables", []))
    regions = list(config["regions"])
    count_examples = bool(config.get("count_examples", False))

    rows: list[dict[str, object]] = []
    clients: list[ClientPartition] = []
    for idx, region in enumerate(regions):
        client_id = str(region.get("client_id", f"region_{idx:03d}"))
        path = region.get("path")
        num_examples = (
            _count_region_examples(path, time_dim)
            if count_examples and path is not None
            else int(region.get("num_examples", 0))
        )
        metadata = {
            "name": region.get("name", client_id),
            "lat_range": region.get("lat_range"),
            "lon_range": region.get("lon_range"),
            "variables": variables,
            "prediction_horizon_hours": config.get("prediction_horizon_hours"),
        }
        rows.append(
            {
                "client_id": client_id,
                "split": region.get("split", "train"),
                "num_examples": num_examples,
                "path": path or "",
                "name": metadata["name"],
                "lat_range": metadata["lat_range"],
                "lon_range": metadata["lon_range"],
            }
        )
        clients.append(
            ClientPartition(
                client_id=client_id,
                num_examples=num_examples,
                split=str(region.get("split", "train")),
                path=path,
                metadata=metadata,
            )
        )

    write_client_table(rows, out_dir / "clients.csv")
    manifest = DataManifest(
        dataset="era5",
        task=str(config.get("task", "multivariate_forecasting")),
        root=str(out_dir),
        clients=clients,
        metadata={
            "variables": variables,
            "time_dim": time_dim,
            "prediction_horizon_hours": config.get("prediction_horizon_hours"),
            "window_hours": config.get("window_hours"),
            "source": "ERA5 files are referenced by path; download is not performed by this script.",
        },
    )
    write_manifest(manifest, out_dir / "manifest.json")
    return manifest
