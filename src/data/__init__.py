"""Data ingestion, catalog management, lake filtering, and ERA5 extraction."""

from __future__ import annotations

from typing import Any

from src.data.catalog import (
    AccessType,
    DatasetSpec,
    LicenseType,
    get_dataset_catalog,
    get_open_datasets,
    get_restricted_datasets,
    verify_open_license,
)
from src.data.ingestion import (
    filter_by_bounding_box,
    filter_by_river_basins,
    prepare_open_dataset,
)

__all__: list[str] = [
    "AccessType",
    "DatasetSpec",
    "LicenseType",
    "get_dataset_catalog",
    "get_open_datasets",
    "get_restricted_datasets",
    "verify_open_license",
    "filter_by_bounding_box",
    "filter_by_river_basins",
    "prepare_open_dataset",
    "assign_basin",
    "calculate_expansion_rate",
    "filter_and_process_lakes",
    "extract_year_with_retry",
    "run_era5_extraction_pipeline",
]


def __getattr__(name: str) -> Any:
    """Lazy-load CLI pipeline functions to avoid runpy warnings under `python -m`."""
    if name in {"assign_basin", "calculate_expansion_rate", "filter_and_process_lakes"}:
        from src.data import filter_lakes

        return getattr(filter_lakes, name)
    if name in {"extract_year_with_retry", "run_era5_extraction_pipeline"}:
        from src.data import extract_era5_gee

        return getattr(extract_era5_gee, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
