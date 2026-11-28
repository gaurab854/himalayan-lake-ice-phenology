"""Data ingestion, spatial filtering, and preprocessing for open lake datasets."""

from pathlib import Path
from typing import Any
import pandas as pd

from src.data.catalog import get_dataset_catalog, verify_open_license
from src.utils.config import get_bounding_box, get_river_basins, load_config
from src.utils.logger import get_logger

logger = get_logger("lake_ice.ingestion")


def filter_by_bounding_box(
    df: pd.DataFrame,
    lat_col: str = "latitude",
    lon_col: str = "longitude",
    lat_range: tuple[float, float] = (26.5, 31.5),
    lon_range: tuple[float, float] = (80.0, 89.0),
) -> pd.DataFrame:
    """Filter records to the Central Himalaya bounding box.

    Args:
        df: Input DataFrame containing latitude and longitude.
        lat_col: Column name for latitude.
        lon_col: Column name for longitude.
        lat_range: (min_lat, max_lat).
        lon_range: (min_lon, max_lon).

    Returns:
        Spatially filtered DataFrame.
    """
    min_lat, max_lat = lat_range
    min_lon, max_lon = lon_range

    mask = (
        (df[lat_col] >= min_lat)
        & (df[lat_col] <= max_lat)
        & (df[lon_col] >= min_lon)
        & (df[lon_col] <= max_lon)
    )
    filtered = df.loc[mask].copy()
    logger.info(
        "Filtered from %d to %d records within bounding box lat [%s, %s], lon [%s, %s]",
        len(df),
        len(filtered),
        min_lat,
        max_lat,
        min_lon,
        max_lon,
    )
    return filtered


def filter_by_river_basins(
    df: pd.DataFrame,
    basin_col: str = "basin",
    basins: list[str] | None = None,
) -> pd.DataFrame:
    """Filter records by target river basins (Koshi, Gandaki, Karnali).

    Args:
        df: Input DataFrame containing basin names.
        basin_col: Column name for river basin.
        basins: Target basin list. If None, loaded from config.

    Returns:
        Filtered DataFrame.
    """
    if basins is None:
        config = load_config()
        basins = get_river_basins(config)

    basins_lower = [b.strip().lower() for b in basins]
    mask = df[basin_col].astype(str).str.strip().str.lower().isin(basins_lower)
    filtered = df.loc[mask].copy()
    logger.info(
        "Filtered from %d to %d records matching basins: %s",
        len(df),
        len(filtered),
        basins,
    )
    return filtered


def prepare_open_dataset(
    dataset_name: str,
    raw_df: pd.DataFrame,
    config: dict[str, Any] | None = None,
    save_parquet: bool = True,
) -> pd.DataFrame:
    """Preprocess and store an open dataset restricted to Central Himalaya.

    Args:
        dataset_name: Name of the dataset in the catalog.
        raw_df: Raw input DataFrame.
        config: Loaded config dictionary.
        save_parquet: Whether to persist processed parquet file.

    Returns:
        Processed DataFrame.

    Raises:
        PermissionError: If dataset is not licensed under an open license.
        KeyError: If dataset is missing in catalog.
    """
    if config is None:
        config = load_config()

    if not verify_open_license(dataset_name, config):
        raise PermissionError(
            f"Dataset '{dataset_name}' cannot be ingested automatically because "
            "it is not under an open license or requires restricted author access."
        )

    catalog = get_dataset_catalog(config)
    spec = catalog[dataset_name]

    bbox = get_bounding_box(config)
    lat_range = (bbox["lat"][0], bbox["lat"][1])
    lon_range = (bbox["lon"][0], bbox["lon"][1])

    # Determine coordinate columns
    lat_col = next((c for c in ["latitude", "lat", "Lat", "LAT"] if c in raw_df.columns), None)
    lon_col = next((c for c in ["longitude", "lon", "Lon", "LON", "long"] if c in raw_df.columns), None)

    processed_df = raw_df.copy()
    if lat_col and lon_col:
        processed_df = filter_by_bounding_box(
            processed_df,
            lat_col=lat_col,
            lon_col=lon_col,
            lat_range=lat_range,
            lon_range=lon_range,
        )

    # Basin filter if basin column is present
    basin_col = next((c for c in ["basin", "Basin", "river_basin"] if c in processed_df.columns), None)
    if basin_col:
        target_basins = get_river_basins(config)
        processed_df = filter_by_river_basins(
            processed_df,
            basin_col=basin_col,
            basins=target_basins,
        )

    if save_parquet:
        out_path = Path(spec.processed_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        try:
            processed_df.to_parquet(out_path, index=False)
            logger.info("Saved processed dataset to parquet: %s (%d rows)", out_path, len(processed_df))
        except (ImportError, ModuleNotFoundError):
            csv_path = out_path.with_suffix(".csv")
            processed_df.to_csv(csv_path, index=False)
            logger.warning(
                "pyarrow/fastparquet not installed; fallen back to CSV: %s (%d rows)",
                csv_path,
                len(processed_df),
            )

    return processed_df
