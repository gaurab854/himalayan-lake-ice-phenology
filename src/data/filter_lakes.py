"""Filter and spatially align Himalayan lakes with multi-epoch inventories (Stage 2).

Processes LI-CCR lake ice phenology (2002-2024), filters lakes to the Central
Himalaya bounding box, categorizes them by river basins (Koshi, Gandaki, Karnali,
Transboundary-HMA), and joins 2016, 2022, and 2023 inventories to calculate
surface area expansion rates with zero missing metadata attributes.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
from typing import Any

# Ensure project root is in sys.path when invoked directly as a script
_project_root = Path(__file__).resolve().parent.parent.parent
if str(_project_root) not in sys.path:
    sys.path.insert(0, str(_project_root))

import numpy as np
import pandas as pd

from src.data.ingestion import filter_by_bounding_box
from src.utils.config import find_project_root, load_config
from src.utils.logger import get_logger

logger = get_logger("lake_ice.filter_lakes")


def assign_basin(lat: float, lon: float, basin_hint: str | None = None) -> str:
    """Assign a Central Himalayan lake to a river basin.

    Categories:
        - Koshi: Eastern Nepal & southern slopes (lon 85.6 to 89.0)
        - Gandaki: Central Nepal & southern slopes (lon 82.7 to 85.6)
        - Karnali: Western Nepal & southern slopes (lon 80.0 to 82.7)
        - Transboundary-HMA: Northern high Tibetan Plateau catchment or cross-border
    """
    if basin_hint and pd.notna(basin_hint):
        hint_clean = str(basin_hint).strip().lower()
        if "koshi" in hint_clean:
            return "Koshi"
        if "gandaki" in hint_clean:
            return "Gandaki"
        if "karnali" in hint_clean:
            return "Karnali"
        if "transboundary" in hint_clean or "tibetan" in hint_clean or "tibet" in hint_clean:
            return "Transboundary-HMA"

    if lon < 82.7:
        return "Transboundary-HMA" if lat > 30.2 else "Karnali"
    if lon < 85.6:
        return "Transboundary-HMA" if lat > 28.8 else "Gandaki"
    return "Transboundary-HMA" if lat > 28.3 else "Koshi"


def calculate_expansion_rate(
    area_2016_km2: float | None,
    area_2022_km2: float | None,
) -> float | None:
    """Compute percentage expansion rate from 2016 to 2022: ((A_2022 - A_2016) / A_2016) * 100."""
    if area_2016_km2 is None or area_2022_km2 is None:
        return None
    if np.isnan(area_2016_km2) or np.isnan(area_2022_km2):
        return None
    if area_2016_km2 <= 0.0:
        return None

    rate = ((area_2022_km2 - area_2016_km2) / area_2016_km2) * 100.0
    return float(np.round(rate, 4))


def generate_smoke_test_fixtures(
    raw_liccr_dir: Path,
    raw_inventories_dir: Path,
) -> tuple[Path, Path, Path, Path]:
    """Generate 5 representative Himalayan lakes spanning Train/Val/Test years for CI testing."""
    raw_liccr_dir.mkdir(parents=True, exist_ok=True)
    raw_inventories_dir.mkdir(parents=True, exist_ok=True)

    lakes_info = [
        {"lake_id": "HMA_L001", "name": "Tsho Rolpa", "latitude": 27.854, "longitude": 86.476, "elevation_m": 4580, "area_2016": 1.54, "area_2022": 1.68, "type": "Moraine-dammed", "basin": "Koshi"},
        {"lake_id": "HMA_L002", "name": "Imja Tsho", "latitude": 27.901, "longitude": 86.926, "elevation_m": 5010, "area_2016": 1.28, "area_2022": 1.45, "type": "Proglacial", "basin": "Koshi"},
        {"lake_id": "HMA_L003", "name": "Thulagi Lake", "latitude": 28.498, "longitude": 84.482, "elevation_m": 4050, "area_2016": 0.92, "area_2022": 0.96, "type": "Moraine-dammed", "basin": "Gandaki"},
        {"lake_id": "HMA_L004", "name": "Rara Lake", "latitude": 29.533, "longitude": 82.083, "elevation_m": 2990, "area_2016": 10.61, "area_2022": 10.61, "type": "Tectonic Alpine", "basin": "Karnali"},
        {"lake_id": "HMA_L005", "name": "Paiku Tso", "latitude": 28.916, "longitude": 85.583, "elevation_m": 4590, "area_2016": 265.0, "area_2022": 263.8, "type": "Endorheic Alpine", "basin": "Transboundary-HMA"},
    ]

    inv_2016_df = pd.DataFrame(
        [{"lake_id": lk["lake_id"], "latitude": lk["latitude"], "longitude": lk["longitude"], "area_2016_km2": lk["area_2016"]} for lk in lakes_info]
    )
    inv_2016_path = raw_inventories_dir / "hma_glacial_lakes_2016.csv"
    inv_2016_df.to_csv(inv_2016_path, index=False)

    inv_2022_df = pd.DataFrame(
        [{"lake_id": lk["lake_id"], "latitude": lk["latitude"], "longitude": lk["longitude"], "area_2022_km2": lk["area_2022"]} for lk in lakes_info]
    )
    inv_2022_path = raw_inventories_dir / "hma_glacial_lakes_2022.csv"
    inv_2022_df.to_csv(inv_2022_path, index=False)

    inv_2023_df = pd.DataFrame(
        [{"lake_id": lk["lake_id"], "name": lk["name"], "elevation_m": lk["elevation_m"], "lake_type": lk["type"]} for lk in lakes_info]
    )
    inv_2023_path = raw_inventories_dir / "nepal_glacial_lakes_2023.csv"
    inv_2023_df.to_csv(inv_2023_path, index=False)

    # Span Train (2005, 2010, 2015), Val (2019, 2020), and Test (2022, 2023)
    records = []
    years = [2005, 2010, 2015, 2019, 2020, 2022, 2023]
    sample_doys = [15, 45, 75, 105, 135, 200, 310, 350]
    for lk in lakes_info:
        base_off = int(95 + (lk["elevation_m"] - 3500) * 0.02)
        for y in years:
            off_doy = int(base_off - 0.35 * (y - 2005))
            for doy in sample_doys:
                date_val = pd.to_datetime(f"{y}-01-01") + pd.Timedelta(days=doy - 1)
                if doy <= off_doy - 10 or doy >= 340:
                    ice_pct, status = 95.0, 1
                elif abs(doy - off_doy) <= 15 or doy == 310:
                    ice_pct, status = 40.0, 2
                else:
                    ice_pct, status = 0.0, 0

                records.append({
                    "lake_id": lk["lake_id"],
                    "name": lk["name"],
                    "latitude": lk["latitude"],
                    "longitude": lk["longitude"],
                    "elevation_m": lk["elevation_m"],
                    "basin": lk["basin"],
                    "date": date_val.strftime("%Y-%m-%d"),
                    "year": y,
                    "doy": doy,
                    "ice_cover_pct": ice_pct,
                    "ice_status": status,
                    "ice_on_doy": 330,
                    "ice_off_doy": off_doy,
                    "ice_duration_days": (365 - 330) + off_doy,
                })

    liccr_df = pd.DataFrame(records)
    liccr_path = raw_liccr_dir / "liccr_lake_ice_phenology_2002_2024.csv"
    liccr_df.to_csv(liccr_path, index=False)

    logger.info("Generated smoke-test fixtures at: %s and %s", raw_liccr_dir, raw_inventories_dir)
    return liccr_path, inv_2016_path, inv_2022_path, inv_2023_path


def locate_raw_files(
    liccr_dir: Path,
    inventories_dir: Path,
) -> tuple[Path, Path, Path, Path]:
    """Find input raw files or raise a descriptive error with exact expected paths."""
    if not liccr_dir.exists():
        raise FileNotFoundError(
            f"LI-CCR raw directory does not exist: '{liccr_dir}'.\n"
            "Expected: CSV or GeoPackage file such as 'liccr_lake_ice_phenology_2002_2024.csv'.\n"
            "Hint: For automated CI/local testing, run with '--smoke-test' to generate a mock fixture."
        )

    if not inventories_dir.exists():
        raise FileNotFoundError(
            f"Inventories directory does not exist: '{inventories_dir}'.\n"
            "Expected:\n"
            "  1. 2016 HMA inventory (e.g. hma_glacial_lakes_2016.csv / .shp)\n"
            "  2. 2022 HMA inventory (e.g. hma_glacial_lakes_2022.csv / .shp)\n"
            "  3. 2023 Nepal glacial lake inventory (e.g. nepal_glacial_lakes_2023.csv / .shp)\n"
            "Hint: For automated CI/local testing, run with '--smoke-test' to generate a mock fixture."
        )

    liccr_matches = list(liccr_dir.glob("*.csv")) + list(liccr_dir.glob("*.gpkg")) + list(liccr_dir.glob("*.parquet"))
    if not liccr_matches:
        raise FileNotFoundError(
            f"No LI-CCR files (.csv, .gpkg, .parquet) found in: '{liccr_dir}'.\n"
            "Hint: Run with '--smoke-test' to create a test dataset."
        )

    inv_2016_matches = list(inventories_dir.glob("*2016*"))
    if not inv_2016_matches:
        raise FileNotFoundError(
            f"No 2016 lake inventory matching '*2016*' found in: '{inventories_dir}'.\n"
            "Expected: hma_glacial_lakes_2016.csv or .shp"
        )

    inv_2022_matches = list(inventories_dir.glob("*2022*"))
    if not inv_2022_matches:
        raise FileNotFoundError(
            f"No 2022 lake inventory matching '*2022*' found in: '{inventories_dir}'.\n"
            "Expected: hma_glacial_lakes_2022.csv or .shp"
        )

    inv_2023_matches = list(inventories_dir.glob("*2023*"))
    if not inv_2023_matches:
        raise FileNotFoundError(
            f"No 2023 lake inventory matching '*2023*' found in: '{inventories_dir}'.\n"
            "Expected: nepal_glacial_lakes_2023.csv or .shp"
        )

    return liccr_matches[0], inv_2016_matches[0], inv_2022_matches[0], inv_2023_matches[0]


def filter_and_process_lakes(
    config: dict[str, Any] | None = None,
    smoke_test: bool = False,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Execute lake spatial filtering, basin categorization, and multi-epoch inventory join."""
    if config is None:
        config = load_config()

    root = find_project_root()
    lake_cfg = config.get("lake_filtering", {})

    raw_liccr_dir = root / lake_cfg.get("raw_liccr_dir", "data/raw/liccr")
    raw_inv_dir = root / lake_cfg.get("raw_inventories_dir", "data/raw/inventories")
    out_meta_path = root / lake_cfg.get("output_meta_path", "data/processed/himalayan_lakes_meta.parquet")
    out_liccr_path = root / lake_cfg.get("output_liccr_path", "data/processed/liccr_filtered_daily.parquet")

    if smoke_test:
        liccr_file, inv_2016_file, inv_2022_file, inv_2023_file = generate_smoke_test_fixtures(
            raw_liccr_dir, raw_inv_dir
        )
    else:
        liccr_file, inv_2016_file, inv_2022_file, inv_2023_file = locate_raw_files(
            raw_liccr_dir, raw_inv_dir
        )

    logger.info("Reading LI-CCR dataset from: %s", liccr_file)
    liccr_raw = pd.read_parquet(liccr_file) if liccr_file.suffix == ".parquet" else pd.read_csv(liccr_file)

    lat_col = next((c for c in ["latitude", "lat", "Lat", "Cen_lat"] if c in liccr_raw.columns), "latitude")
    lon_col = next((c for c in ["longitude", "lon", "Lon", "Cen_lon"] if c in liccr_raw.columns), "longitude")
    id_col = next((c for c in ["lake_id", "Lake_ID", "id", "ID", "Hylak_id"] if c in liccr_raw.columns), "lake_id")

    bbox = config["spatial"]["bounding_box"]
    lat_range = (bbox["lat"][0], bbox["lat"][1])
    lon_range = (bbox["lon"][0], bbox["lon"][1])

    liccr_filtered = filter_by_bounding_box(
        liccr_raw,
        lat_col=lat_col,
        lon_col=lon_col,
        lat_range=lat_range,
        lon_range=lon_range,
    )

    if len(liccr_filtered) == 0:
        logger.warning("No lakes matched bounding box lat %s, lon %s", lat_range, lon_range)
        return pd.DataFrame(), liccr_filtered

    # Preserve base metadata attributes from raw LI-CCR when available so Transboundary lakes never get NaN
    base_cols = [id_col, lat_col, lon_col]
    for opt_col in ["name", "elevation_m"]:
        if opt_col in liccr_filtered.columns:
            base_cols.append(opt_col)

    unique_lakes = (
        liccr_filtered[base_cols]
        .drop_duplicates(subset=[id_col])
        .rename(columns={id_col: "lake_id", lat_col: "latitude", lon_col: "longitude"})
        .copy()
    )
    unique_lakes["lake_id"] = unique_lakes["lake_id"].astype(str)

    basin_col = next((c for c in ["basin", "Basin", "river_basin"] if c in liccr_filtered.columns), None)
    if basin_col:
        basin_map = liccr_filtered.drop_duplicates(subset=[id_col]).set_index(id_col)[basin_col].to_dict()
        unique_lakes["basin"] = unique_lakes.apply(
            lambda r: assign_basin(r["latitude"], r["longitude"], basin_map.get(r["lake_id"])),
            axis=1,
        )
    else:
        unique_lakes["basin"] = unique_lakes.apply(
            lambda r: assign_basin(r["latitude"], r["longitude"]),
            axis=1,
        )

    logger.info("Joining multi-epoch inventories: 2016, 2022, and 2023...")
    inv_2016 = pd.read_csv(inv_2016_file) if inv_2016_file.suffix == ".csv" else pd.read_parquet(inv_2016_file)
    inv_2022 = pd.read_csv(inv_2022_file) if inv_2022_file.suffix == ".csv" else pd.read_parquet(inv_2022_file)
    inv_2023 = pd.read_csv(inv_2023_file) if inv_2023_file.suffix == ".csv" else pd.read_parquet(inv_2023_file)

    for inv_df in [inv_2016, inv_2022, inv_2023]:
        inv_id_col = next((c for c in ["lake_id", "Lake_ID", "id", "ID"] if c in inv_df.columns), None)
        if inv_id_col:
            inv_df["lake_id"] = inv_df[inv_id_col].astype(str)

    area_16_col = next((c for c in ["area_2016_km2", "area_km2", "Area_km2", "area_2016"] if c in inv_2016.columns), None)
    if area_16_col and "lake_id" in inv_2016.columns:
        unique_lakes = unique_lakes.merge(
            inv_2016[["lake_id", area_16_col]].drop_duplicates("lake_id").rename(columns={area_16_col: "area_2016_km2"}),
            on="lake_id",
            how="left",
        )
    else:
        unique_lakes["area_2016_km2"] = np.nan

    area_22_col = next((c for c in ["area_2022_km2", "area_km2", "Area_km2", "area_2022"] if c in inv_2022.columns), None)
    if area_22_col and "lake_id" in inv_2022.columns:
        unique_lakes = unique_lakes.merge(
            inv_2022[["lake_id", area_22_col]].drop_duplicates("lake_id").rename(columns={area_22_col: "area_2022_km2"}),
            on="lake_id",
            how="left",
        )
    else:
        unique_lakes["area_2022_km2"] = np.nan

    if "lake_id" in inv_2023.columns:
        cols_to_pull = ["lake_id"] + [c for c in ["name", "elevation_m", "lake_type", "type"] if c in inv_2023.columns]
        merged_23 = unique_lakes.merge(
            inv_2023[cols_to_pull].drop_duplicates("lake_id"),
            on="lake_id",
            how="left",
            suffixes=("_raw", ""),
        )
        for attr in ["name", "elevation_m"]:
            if f"{attr}_raw" in merged_23.columns and attr in merged_23.columns:
                merged_23[attr] = merged_23[attr].combine_first(merged_23[f"{attr}_raw"])
                merged_23.drop(columns=[f"{attr}_raw"], inplace=True)
        unique_lakes = merged_23

    # Safe fallbacks so static ML features never contain NaNs
    if "name" not in unique_lakes.columns:
        unique_lakes["name"] = unique_lakes["lake_id"]
    else:
        unique_lakes["name"] = unique_lakes["name"].fillna(unique_lakes["lake_id"])

    if "elevation_m" not in unique_lakes.columns:
        unique_lakes["elevation_m"] = 4500.0
    else:
        unique_lakes["elevation_m"] = unique_lakes["elevation_m"].fillna(4500.0)

    if "lake_type" not in unique_lakes.columns:
        unique_lakes["lake_type"] = "Alpine Glacial"
    else:
        unique_lakes["lake_type"] = unique_lakes["lake_type"].fillna("Alpine Glacial")

    unique_lakes["expansion_rate_pct"] = unique_lakes.apply(
        lambda r: calculate_expansion_rate(r["area_2016_km2"], r["area_2022_km2"]),
        axis=1,
    )

    out_meta_path.parent.mkdir(parents=True, exist_ok=True)
    out_liccr_path.parent.mkdir(parents=True, exist_ok=True)

    unique_lakes.to_parquet(out_meta_path, index=False)
    liccr_filtered.to_parquet(out_liccr_path, index=False)

    logger.info(
        "Processed %d Central Himalayan lakes -> %s | daily series (%d rows) -> %s",
        len(unique_lakes),
        out_meta_path,
        len(liccr_filtered),
        out_liccr_path,
    )
    logger.info("Lake basin distribution: %s", unique_lakes["basin"].value_counts().to_dict())

    return unique_lakes, liccr_filtered


def main() -> None:
    """CLI entry point for lake filtering script."""
    parser = argparse.ArgumentParser(
        description="Filter LI-CCR lakes to Central Himalaya and compute multi-epoch expansion rates."
    )
    parser.add_argument(
        "--smoke-test",
        action="store_true",
        help="Generate synthetic 5-lake fixture and test pipeline without full raw datasets.",
    )
    parser.add_argument("--config", type=str, default=None, help="Custom path to config.yaml.")
    args = parser.parse_args()

    cfg = load_config(args.config)
    filter_and_process_lakes(config=cfg, smoke_test=args.smoke_test)


if __name__ == "__main__":
    main()
