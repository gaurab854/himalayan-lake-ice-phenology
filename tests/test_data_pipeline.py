"""Unit tests for lake filtering, spatial alignment, expansion-rate math, and ERA5 extraction."""

from pathlib import Path
import numpy as np
import pandas as pd
import pytest

from src.data.extract_era5_gee import run_era5_extraction_pipeline
from src.data.filter_lakes import (
    assign_basin,
    calculate_expansion_rate,
    filter_and_process_lakes,
    locate_raw_files,
)
from src.data.ingestion import filter_by_bounding_box
from src.utils.config import load_config


def test_bounding_box_filtering_strict() -> None:
    """Verify that points inside the Central Himalaya bounding box pass and points outside fail."""
    test_df = pd.DataFrame(
        {
            "lake_id": ["L1", "L2", "L3", "L4", "L5"],
            "latitude": [27.85, 29.50, 31.40, 25.50, 32.00],  # L4 too low, L5 too high
            "longitude": [86.47, 82.10, 85.00, 84.00, 79.50],  # L5 too far west
        }
    )

    filtered = filter_by_bounding_box(
        test_df,
        lat_col="latitude",
        lon_col="longitude",
        lat_range=(26.5, 31.5),
        lon_range=(80.0, 89.0),
    )

    assert len(filtered) == 3
    assert list(filtered["lake_id"]) == ["L1", "L2", "L3"]


def test_basin_assignment_rules() -> None:
    """Verify assignment to Koshi, Gandaki, Karnali, or Transboundary-HMA."""
    # Karnali basin (Western Nepal)
    assert assign_basin(lat=29.53, lon=82.08) == "Karnali"

    # Gandaki basin (Central Nepal)
    assert assign_basin(lat=28.50, lon=84.48) == "Gandaki"

    # Koshi basin (Eastern Nepal)
    assert assign_basin(lat=27.85, lon=86.48) == "Koshi"

    # Transboundary Tibetan plateau
    assert assign_basin(lat=30.80, lon=84.50) == "Transboundary-HMA"
    assert assign_basin(lat=29.20, lon=87.50) == "Transboundary-HMA"

    # Basin hints override
    assert assign_basin(lat=28.0, lon=85.0, basin_hint="Koshi sub-basin") == "Koshi"
    assert assign_basin(lat=28.0, lon=85.0, basin_hint="Karnali River") == "Karnali"


def test_expansion_rate_math() -> None:
    """Verify expansion rate percentage calculation and edge case handling."""
    # 25% expansion
    rate1 = calculate_expansion_rate(area_2016_km2=2.0, area_2022_km2=2.5)
    assert rate1 == 25.0

    # 15% shrinkage
    rate2 = calculate_expansion_rate(area_2016_km2=2.0, area_2022_km2=1.7)
    assert rate2 == -15.0

    # Stable (0%)
    rate3 = calculate_expansion_rate(area_2016_km2=5.25, area_2022_km2=5.25)
    assert rate3 == 0.0

    # Edge cases: zero, negative, None, NaN
    assert calculate_expansion_rate(area_2016_km2=0.0, area_2022_km2=1.0) is None
    assert calculate_expansion_rate(area_2016_km2=-1.0, area_2022_km2=1.0) is None
    assert calculate_expansion_rate(area_2016_km2=None, area_2022_km2=1.0) is None
    assert calculate_expansion_rate(area_2016_km2=1.0, area_2022_km2=None) is None
    assert calculate_expansion_rate(area_2016_km2=np.nan, area_2022_km2=1.0) is None


def test_missing_raw_files_raises_informative_error(tmp_path: Path) -> None:
    """Verify that missing raw files raise FileNotFoundError showing exact expected paths."""
    empty_liccr = tmp_path / "liccr"
    empty_inv = tmp_path / "inventories"

    with pytest.raises(FileNotFoundError) as exc_info:
        locate_raw_files(empty_liccr, empty_inv)

    msg = str(exc_info.value)
    assert "LI-CCR raw directory does not exist" in msg or "Inventories directory does not exist" in msg
    assert "--smoke-test" in msg


def test_filter_lakes_smoke_test_pipeline(tmp_path: Path) -> None:
    """Verify filter_and_process_lakes with --smoke-test generates valid parquets."""
    config = load_config()

    # Isolate test directories inside tmp_path
    config["lake_filtering"]["raw_liccr_dir"] = str(tmp_path / "raw" / "liccr")
    config["lake_filtering"]["raw_inventories_dir"] = str(tmp_path / "raw" / "inventories")
    config["lake_filtering"]["output_meta_path"] = str(tmp_path / "processed" / "himalayan_lakes_meta.parquet")
    config["lake_filtering"]["output_liccr_path"] = str(tmp_path / "processed" / "liccr_filtered_daily.parquet")

    meta_df, liccr_df = filter_and_process_lakes(config=config, smoke_test=True)

    # 5 representative lakes
    assert len(meta_df) == 5
    assert set(meta_df["lake_id"]) == {"HMA_L001", "HMA_L002", "HMA_L003", "HMA_L004", "HMA_L005"}

    # Required columns
    expected_meta_cols = [
        "lake_id",
        "latitude",
        "longitude",
        "basin",
        "area_2016_km2",
        "area_2022_km2",
        "expansion_rate_pct",
    ]
    for col in expected_meta_cols:
        assert col in meta_df.columns, f"Missing column: {col}"

    # Basins represented
    basins = set(meta_df["basin"].unique())
    assert "Koshi" in basins
    assert "Gandaki" in basins
    assert "Karnali" in basins
    assert "Transboundary-HMA" in basins

    # Check expansion rate math on smoke-test data (Tsho Rolpa: 1.54 -> 1.68)
    tsho_rolpa = meta_df[meta_df["lake_id"] == "HMA_L001"].iloc[0]
    expected_expansion = np.round(((1.68 - 1.54) / 1.54) * 100.0, 4)
    assert np.isclose(tsho_rolpa["expansion_rate_pct"], expected_expansion, atol=1e-3)

    # Parquet files generated
    meta_path = Path(config["lake_filtering"]["output_meta_path"])
    liccr_path = Path(config["lake_filtering"]["output_liccr_path"])
    assert meta_path.is_file()
    assert liccr_path.is_file()

    # Daily time-series non-empty
    assert len(liccr_df) > 0
    assert "ice_cover_pct" in liccr_df.columns
    assert "ice_status" in liccr_df.columns


def test_extract_era5_gee_smoke_test_and_resume(tmp_path: Path) -> None:
    """Verify ERA5 extraction smoke test, chunking, resume support, and output schema."""
    config = load_config()

    # First prepare smoke test lake metadata
    config["lake_filtering"]["raw_liccr_dir"] = str(tmp_path / "raw" / "liccr")
    config["lake_filtering"]["raw_inventories_dir"] = str(tmp_path / "raw" / "inventories")
    meta_path = tmp_path / "processed" / "himalayan_lakes_meta.parquet"
    config["lake_filtering"]["output_meta_path"] = str(meta_path)
    config["lake_filtering"]["output_liccr_path"] = str(tmp_path / "processed" / "liccr_filtered_daily.parquet")

    meta_df, _ = filter_and_process_lakes(config=config, smoke_test=True)

    # Configure ERA5 extraction paths
    chunks_dir = tmp_path / "processed" / "era5_chunks"
    out_era5_path = tmp_path / "processed" / "era5_daily.parquet"
    config["era5_gee"]["chunks_dir"] = str(chunks_dir)
    config["era5_gee"]["output_path"] = str(out_era5_path)

    # Extract 2 test years
    era5_df = run_era5_extraction_pipeline(
        config=config,
        smoke_test=True,
        start_year=2021,
        end_year=2022,
        force_recompute=False,
    )

    # Validate output shape and rows (5 lakes * (365 + 365) days = 3650 rows)
    assert len(era5_df) == 5 * (365 + 365)
    assert out_era5_path.is_file()

    # Validate all 8 required variables
    expected_vars = [
        "temperature_2m",
        "temperature_2m_min",
        "temperature_2m_max",
        "total_precipitation_sum",
        "snowfall_sum",
        "surface_solar_radiation_downwards_sum",
        "snowmelt_sum",
        "runoff_sum",
    ]
    for var in expected_vars:
        assert var in era5_df.columns, f"Missing ERA5 variable: {var}"

    # Verify chunks exist
    chunk_2021 = chunks_dir / "era5_2021.parquet"
    chunk_2022 = chunks_dir / "era5_2022.parquet"
    assert chunk_2021.is_file()
    assert chunk_2022.is_file()

    # Verify resume: re-running without force_recompute reuses chunk without error
    era5_resumed = run_era5_extraction_pipeline(
        config=config,
        smoke_test=True,
        start_year=2021,
        end_year=2022,
        force_recompute=False,
    )
    assert len(era5_resumed) == len(era5_df)
