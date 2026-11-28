"""Tests for dataset cataloging, licensing verification, and spatial filtering."""

import pandas as pd
import pytest

from src.data.catalog import (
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
from src.utils.config import load_config


def test_dataset_catalog_loading() -> None:
    """Verify that dataset catalog parses from config.yaml."""
    catalog = get_dataset_catalog()
    assert len(catalog) >= 5

    assert "global_lake_ice_phenology" in catalog
    assert "icimod_central_himalaya_lakes" in catalog
    assert "scidb_nepal_glacial_lakes_2023" in catalog
    assert "era5_land_reanalysis" in catalog
    assert "zenodo_hma_glacial_lakes" in catalog


def test_open_vs_restricted_datasets() -> None:
    """Verify open licenses vs restricted access are properly classified."""
    open_datasets = get_open_datasets()
    restricted_datasets = get_restricted_datasets()

    open_names = [d.name for d in open_datasets]
    restricted_names = [d.name for d in restricted_datasets]

    # Open access datasets
    assert "global_lake_ice_phenology" in open_names
    assert "icimod_central_himalaya_lakes" in open_names
    assert "scidb_nepal_glacial_lakes_2023" in open_names
    assert "era5_land_reanalysis" in open_names

    # Restricted access datasets
    assert "zenodo_hma_glacial_lakes" in restricted_names


def test_license_verification_guard() -> None:
    """Verify that verify_open_license approves open and blocks restricted datasets."""
    assert verify_open_license("global_lake_ice_phenology") is True
    assert verify_open_license("icimod_central_himalaya_lakes") is True
    assert verify_open_license("scidb_nepal_glacial_lakes_2023") is True
    assert verify_open_license("era5_land_reanalysis") is True

    # Blocked restricted dataset
    assert verify_open_license("zenodo_hma_glacial_lakes") is False
    assert verify_open_license("non_existent_dataset") is False


def test_bounding_box_filtering() -> None:
    """Verify spatial bounding box filtering restricts to Central Himalaya."""
    sample_data = pd.DataFrame(
        {
            "lake_id": [1, 2, 3, 4],
            "latitude": [28.0, 27.5, 45.0, 20.0],   # 1 & 2 inside [26.5, 31.5]
            "longitude": [85.0, 86.5, 10.0, 95.0],  # 1 & 2 inside [80.0, 89.0]
        }
    )

    filtered = filter_by_bounding_box(
        sample_data,
        lat_col="latitude",
        lon_col="longitude",
        lat_range=(26.5, 31.5),
        lon_range=(80.0, 89.0),
    )
    assert len(filtered) == 2
    assert list(filtered["lake_id"]) == [1, 2]


def test_river_basin_filtering() -> None:
    """Verify filtering records by Koshi, Gandaki, and Karnali river basins."""
    sample_data = pd.DataFrame(
        {
            "lake_id": [101, 102, 103, 104],
            "basin": ["Koshi", "Gandaki", "Karnali", "Indus"],
        }
    )

    filtered = filter_by_river_basins(sample_data, basin_col="basin", basins=["Koshi", "Gandaki", "Karnali"])
    assert len(filtered) == 3
    assert "Indus" not in filtered["basin"].values


def test_prepare_open_dataset_pipeline(tmp_path) -> None:
    """Verify prepare_open_dataset filters and persists parquet for open dataset."""
    sample_data = pd.DataFrame(
        {
            "lake_id": [1, 2, 3],
            "latitude": [27.8, 28.2, 55.0],
            "longitude": [86.2, 84.1, 12.0],
            "basin": ["Koshi", "Gandaki", "Volga"],
            "ice_off_doy": [120, 115, 90],
        }
    )

    config = load_config()
    # Override path to tmp_path for test isolation
    config["datasets"]["global_lake_ice_phenology"]["processed_path"] = str(tmp_path / "lake_ice.parquet")

    processed = prepare_open_dataset(
        "global_lake_ice_phenology",
        sample_data,
        config=config,
        save_parquet=True,
    )

    assert len(processed) == 2
    # Saved file should exist either as parquet (if engine installed) or fallback csv
    saved_file = tmp_path / "lake_ice.parquet"
    saved_csv = tmp_path / "lake_ice.csv"
    assert saved_file.exists() or saved_csv.exists()


def test_prepare_open_dataset_raises_on_restricted() -> None:
    """Ensure attempting to prepare a restricted dataset raises PermissionError."""
    sample_data = pd.DataFrame({"lake_id": [1], "latitude": [28.0], "longitude": [85.0]})
    with pytest.raises(PermissionError):
        prepare_open_dataset("zenodo_hma_glacial_lakes", sample_data)
