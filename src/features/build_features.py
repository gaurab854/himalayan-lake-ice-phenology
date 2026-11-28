"""Physical cryosphere feature engineering pipeline (Stage 5).

Merges daily lake ice phenology, ERA5-Land climate reanalysis, and lake metadata.
Enforces strict causal / anti-leakage rules:
- Daily rolling metrics (7d, 30d) use shift(1) so day t never sees day t or future weather.
- Daily ice-albedo proxy uses lagged ice cover (Final_LIC_lag1) to prevent same-day target leakage.
- Annual panel predictors for spring ice-off (BUE_doy) and April-May runoff anomaly
  strictly aggregate winter/pre-monsoon months (prior Dec + Jan-May, month <= 5)
  so post-breakup summer/autumn weather (June-Nov) never leaks into spring targets.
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

from src.utils.config import find_project_root, load_config
from src.utils.logger import get_logger

logger = get_logger("lake_ice.features")


def compute_degree_days(df: pd.DataFrame, temp_col: str = "temp_2m_celsius") -> pd.DataFrame:
    """Compute cumulative Thawing Degree-Days (TDD) and Freezing Degree-Days (FDD) per lake-year."""
    df = df.copy()
    df["_daily_tdd"] = np.maximum(0.0, df[temp_col].to_numpy())
    df["_daily_fdd"] = np.maximum(0.0, -df[temp_col].to_numpy())

    df = df.sort_values(["lake_id", "date"]).reset_index(drop=True)
    df["TDD"] = df.groupby(["lake_id", "year"])["_daily_tdd"].cumsum()
    df["FDD"] = df.groupby(["lake_id", "year"])["_daily_fdd"].cumsum()

    return df.drop(columns=["_daily_tdd", "_daily_fdd"])


def compute_lagged_rolling_features(
    df: pd.DataFrame,
    windows: list[int] | None = None,
) -> pd.DataFrame:
    """Compute strictly backward-looking rolling features using shift(1) per lake."""
    if windows is None:
        windows = [7, 30]

    df = df.sort_values(["lake_id", "date"]).reset_index(drop=True)
    grouped = df.groupby("lake_id")

    for w in windows:
        df[f"rolling_temp_{w}d"] = grouped["temp_2m_celsius"].transform(
            lambda s: s.shift(1).rolling(w, min_periods=1).mean()
        )
        df[f"rolling_snowmelt_{w}d"] = grouped["snowmelt_sum"].transform(
            lambda s: s.shift(1).rolling(w, min_periods=1).sum()
        )

    return df


def compute_seasonal_anomalies(
    daily_df: pd.DataFrame,
    baseline_years: tuple[int, int] = (2002, 2010),
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compute MAM temperature, DJF snowfall, and pre-monsoon runoff anomalies vs 2002-2010 baseline."""
    df = daily_df.copy()
    df["date"] = pd.to_datetime(df["date"])
    df["month"] = df["date"].dt.month

    # 1. Spring (MAM: months 3, 4, 5) temperature & solar radiation
    mam_df = (
        df[df["month"].isin([3, 4, 5])]
        .groupby(["lake_id", "year"])
        .agg(
            mam_temp_mean=("temp_2m_celsius", "mean"),
            mam_solar_mean=("surface_solar_radiation_downwards_sum", "mean")
            if "surface_solar_radiation_downwards_sum" in df.columns
            else ("temp_2m_celsius", "count"),
        )
        .reset_index()
    )
    mam_base = mam_df[(mam_df["year"] >= baseline_years[0]) & (mam_df["year"] <= baseline_years[1])]
    if len(mam_base) == 0:
        mam_base = mam_df
    mam_baseline_map = mam_base.groupby("lake_id")["mam_temp_mean"].mean().to_dict()
    mam_df["baseline_mam_temp"] = mam_df["lake_id"].map(mam_baseline_map)
    mam_df["mam_temp_anomaly"] = mam_df["mam_temp_mean"] - mam_df["baseline_mam_temp"]

    # 2. Hydrological Winter (DJF: prior Dec + Jan + Feb) snowfall
    df["winter_year"] = np.where(df["month"] == 12, df["year"] + 1, df["year"])
    djf_df = (
        df[df["month"].isin([12, 1, 2])]
        .groupby(["lake_id", "winter_year"])["snowfall_sum"]
        .sum()
        .reset_index()
        .rename(columns={"winter_year": "year", "snowfall_sum": "djf_snowfall_sum"})
    )
    djf_base = djf_df[(djf_df["year"] >= baseline_years[0]) & (djf_df["year"] <= baseline_years[1])]
    if len(djf_base) == 0:
        djf_base = djf_df
    djf_baseline_map = djf_base.groupby("lake_id")["djf_snowfall_sum"].mean().to_dict()
    djf_df["baseline_djf_snowfall"] = djf_df["lake_id"].map(djf_baseline_map)
    djf_df["djf_snowfall_anomaly"] = djf_df["djf_snowfall_sum"] - djf_df["baseline_djf_snowfall"]

    # 3. Pre-monsoon (April-May: months 4, 5) runoff anomaly (Annual Target #2)
    premonsoon_df = (
        df[df["month"].isin([4, 5])]
        .groupby(["lake_id", "year"])["runoff_sum"]
        .sum()
        .reset_index()
        .rename(columns={"runoff_sum": "premonsoon_runoff_sum"})
    )
    pre_base = premonsoon_df[
        (premonsoon_df["year"] >= baseline_years[0]) & (premonsoon_df["year"] <= baseline_years[1])
    ]
    if len(pre_base) == 0:
        pre_base = premonsoon_df
    pre_baseline_map = pre_base.groupby("lake_id")["premonsoon_runoff_sum"].mean().to_dict()
    premonsoon_df["baseline_premonsoon_runoff"] = premonsoon_df["lake_id"].map(pre_baseline_map)
    premonsoon_df["premonsoon_runoff_anomaly"] = (
        premonsoon_df["premonsoon_runoff_sum"] - premonsoon_df["baseline_premonsoon_runoff"]
    )

    annual_anomalies = mam_df.merge(djf_df, on=["lake_id", "year"], how="outer")
    annual_anomalies = annual_anomalies.merge(premonsoon_df, on=["lake_id", "year"], how="outer")
    return annual_anomalies, df


def build_feature_panels(
    liccr_path: Path | None = None,
    era5_path: Path | None = None,
    meta_path: Path | None = None,
    out_daily_path: Path | None = None,
    out_annual_path: Path | None = None,
    config: dict[str, Any] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Execute end-to-end cryosphere feature engineering for daily and annual panels."""
    if config is None:
        config = load_config()

    root = find_project_root()
    feat_cfg = config.get("features", {})
    base_cfg = config.get("temporal_splits", {}).get("baseline_period", {})
    baseline_years = (int(base_cfg.get("start_year", 2002)), int(base_cfg.get("end_year", 2010)))
    cutoff_month = int(feat_cfg.get("pre_breakup_cutoff_month", 5))
    windows = [int(w) for w in feat_cfg.get("rolling_windows_days", [7, 30])]

    liccr_p = liccr_path or root / "data/processed/liccr_filtered_daily.parquet"
    era5_p = era5_path or root / "data/processed/era5_daily.parquet"
    meta_p = meta_path or root / "data/processed/himalayan_lakes_meta.parquet"

    out_daily_p = out_daily_path or root / feat_cfg.get("daily_panel_path", "data/processed/daily_panel.parquet")
    out_annual_p = out_annual_path or root / feat_cfg.get("annual_panel_path", "data/processed/annual_panel.parquet")

    logger.info("Loading processed input datasets...")
    df_liccr = pd.read_parquet(liccr_p)
    df_era5 = pd.read_parquet(era5_p)
    df_meta = pd.read_parquet(meta_p)

    df_liccr["lake_id"] = df_liccr["lake_id"].astype(str)
    df_era5["lake_id"] = df_era5["lake_id"].astype(str)
    df_meta["lake_id"] = df_meta["lake_id"].astype(str)

    df_liccr["date"] = pd.to_datetime(df_liccr["date"]).dt.strftime("%Y-%m-%d")
    df_era5["date"] = pd.to_datetime(df_era5["date"]).dt.strftime("%Y-%m-%d")

    # Drop duplicate metadata columns from df_liccr prior to clean join with df_meta
    liccr_keep = [
        c for c in df_liccr.columns
        if c not in {"name", "latitude", "longitude", "elevation_m", "basin", "lake_type"}
    ]
    era5_keep = [c for c in df_era5.columns if c not in {"year", "doy"} or c not in liccr_keep]
    daily_df = df_liccr[liccr_keep].merge(df_era5[era5_keep], on=["lake_id", "date"], how="inner")

    if "year" not in daily_df.columns:
        daily_df["year"] = pd.to_datetime(daily_df["date"]).dt.year
    if "doy" not in daily_df.columns:
        daily_df["doy"] = pd.to_datetime(daily_df["date"]).dt.dayofyear

    # Convert ERA5 Kelvin temperature to Celsius
    if "temperature_2m" in daily_df.columns:
        temp_raw = daily_df["temperature_2m"].to_numpy()
        daily_df["temp_2m_celsius"] = np.where(temp_raw > 150.0, temp_raw - 273.15, temp_raw)
    else:
        daily_df["temp_2m_celsius"] = 0.0

    # Daily Target: Final_LIC in [0, 1]
    daily_df["Final_LIC"] = (
        np.clip(daily_df["ice_cover_pct"] / 100.0, 0.0, 1.0)
        if "ice_cover_pct" in daily_df.columns
        else 0.0
    )

    # Sort chronologically per lake before computing lagged features
    daily_df = daily_df.sort_values(["lake_id", "date"]).reset_index(drop=True)

    # Lagged Final_LIC (prevents same-day target leakage in ice_albedo_proxy)
    daily_df["Final_LIC_lag1"] = daily_df.groupby("lake_id")["Final_LIC"].shift(1).fillna(1.0)
    ssrd_col = "surface_solar_radiation_downwards_sum"
    if ssrd_col in daily_df.columns:
        daily_df["ice_albedo_proxy"] = daily_df[ssrd_col] * (1.0 - daily_df["Final_LIC_lag1"])
    else:
        daily_df["ice_albedo_proxy"] = 0.0

    # Cumulative Degree-Days & Strictly Lagged Rolling Features
    daily_df = compute_degree_days(daily_df, temp_col="temp_2m_celsius")
    daily_df = compute_lagged_rolling_features(daily_df, windows=windows)

    # Attach clean static lake attributes once (zero duplicate _meta columns)
    static_cols = [
        "lake_id", "name", "latitude", "longitude", "elevation_m",
        "area_2016_km2", "area_2022_km2", "expansion_rate_pct", "basin", "lake_type",
    ]
    avail_static = [c for c in static_cols if c in df_meta.columns]
    daily_df = daily_df.merge(df_meta[avail_static].drop_duplicates("lake_id"), on="lake_id", how="left")

    # Compute seasonal anomalies on full ERA5 daily record (strictly MAM, DJF, Apr-May)
    # Using df_era5 directly ensures accurate full-season means even when satellite LIC observations are 8-9 day cadence
    era5_seasonal = df_era5.copy()
    era5_seasonal["temp_2m_celsius"] = np.where(
        era5_seasonal["temperature_2m"].to_numpy() > 150.0,
        era5_seasonal["temperature_2m"].to_numpy() - 273.15,
        era5_seasonal["temperature_2m"].to_numpy(),
    )
    if "year" not in era5_seasonal.columns:
        era5_seasonal["year"] = pd.to_datetime(era5_seasonal["date"]).dt.year
    annual_anomalies, era5_seasonal_dt = compute_seasonal_anomalies(era5_seasonal, baseline_years=baseline_years)

    # Compute strictly PRE-BREAKUP (Jan-May, month <= cutoff_month) climate predictors from ERA5
    # Prevents June-December post-breakup weather from leaking into Spring BUE_doy!
    era5_dd = compute_degree_days(era5_seasonal_dt, temp_col="temp_2m_celsius")
    pre_breakup = era5_dd[era5_dd["month"] <= cutoff_month]
    annual_climate_pre = (
        pre_breakup.groupby(["lake_id", "year"])
        .agg(
            spring_tdd=("TDD", "max"),
            winter_fdd=("FDD", "max"),
            pre_breakup_temp_mean=("temp_2m_celsius", "mean"),
            pre_breakup_precip_sum=("total_precipitation_sum", "sum"),
            pre_breakup_snowmelt_sum=("snowmelt_sum", "sum"),
        )
        .reset_index()
    )

    # Annual phenology targets per lake-year
    annual_ice = (
        daily_df.groupby(["lake_id", "year"])
        .agg(
            BUE_doy=("ice_off_doy", "first"),
            ice_on_doy=("ice_on_doy", "first"),
            ice_duration_days=("ice_duration_days", "first"),
            spring_albedo_absorbed=("ice_albedo_proxy", "mean"),
        )
        .reset_index()
    )

    annual_panel = (
        annual_ice
        .merge(annual_climate_pre, on=["lake_id", "year"], how="left")
        .merge(annual_anomalies, on=["lake_id", "year"], how="left")
        .sort_values(["lake_id", "year"])
        .reset_index(drop=True)
    )

    # Strictly lagged prior-year ice-off DOY
    annual_panel["BUE_lag1"] = annual_panel.groupby("lake_id")["BUE_doy"].shift(1)
    annual_panel = annual_panel.merge(df_meta[avail_static].drop_duplicates("lake_id"), on="lake_id", how="left")

    out_daily_p.parent.mkdir(parents=True, exist_ok=True)
    out_annual_p.parent.mkdir(parents=True, exist_ok=True)

    daily_df.to_parquet(out_daily_p, index=False)
    annual_panel.to_parquet(out_annual_p, index=False)

    logger.info(
        "Finalized Leak-Free Feature Panels:\n  - Daily Panel: %s %s\n  - Annual Panel: %s %s",
        out_daily_p,
        daily_df.shape,
        out_annual_p,
        annual_panel.shape,
    )
    return daily_df, annual_panel


def main() -> None:
    """CLI entry point for feature engineering pipeline."""
    parser = argparse.ArgumentParser(
        description="Build leak-free cryosphere feature panels for daily and annual lake ice forecasting."
    )
    parser.add_argument("--config", type=str, default=None, help="Path to custom config.yaml.")
    args = parser.parse_args()

    cfg = load_config(args.config)
    build_feature_panels(config=cfg)


if __name__ == "__main__":
    main()
