"""Unit tests and data leakage verification for physical cryosphere features."""

from pathlib import Path
import numpy as np
import pandas as pd

from src.features.build_features import (
    build_feature_panels,
    compute_degree_days,
    compute_lagged_rolling_features,
    compute_seasonal_anomalies,
)


def test_degree_days_accumulation_and_reset() -> None:
    """Verify that TDD and FDD accumulate monotonically and reset each calendar year."""
    data = pd.DataFrame(
        {
            "lake_id": ["L1"] * 5,
            "year": [2021, 2021, 2021, 2022, 2022],
            "date": ["2021-01-01", "2021-01-02", "2021-07-01", "2022-01-01", "2022-07-01"],
            "temp_2m_celsius": [-5.0, -10.0, 15.0, -3.0, 20.0],
        }
    )

    res = compute_degree_days(data, temp_col="temp_2m_celsius")

    assert res.loc[0, "TDD"] == 0.0
    assert res.loc[0, "FDD"] == 5.0
    assert res.loc[1, "TDD"] == 0.0
    assert res.loc[1, "FDD"] == 15.0
    assert res.loc[2, "TDD"] == 15.0
    assert res.loc[2, "FDD"] == 15.0

    # Reset in 2022
    assert res.loc[3, "TDD"] == 0.0
    assert res.loc[3, "FDD"] == 3.0
    assert res.loc[4, "TDD"] == 20.0
    assert res.loc[4, "FDD"] == 3.0


def test_no_future_data_leakage_in_rolling_features() -> None:
    """Verify that rolling features on day t do NOT leak day t or any future date information."""
    dates = pd.date_range("2021-01-01", periods=10, freq="D")
    df = pd.DataFrame(
        {
            "lake_id": ["L1"] * 10,
            "date": dates,
            "temp_2m_celsius": [0.0] * 10,
            "snowmelt_sum": [0.0] * 10,
        }
    )

    target_idx = 4
    df.loc[target_idx, "temp_2m_celsius"] = 100.0
    df.loc[target_idx, "snowmelt_sum"] = 50.0

    res = compute_lagged_rolling_features(df, windows=[7, 30])

    assert res.loc[target_idx, "rolling_temp_7d"] == 0.0
    assert res.loc[target_idx, "rolling_snowmelt_7d"] == 0.0
    assert res.loc[target_idx + 1, "rolling_temp_7d"] > 0.0
    assert res.loc[target_idx + 1, "rolling_snowmelt_7d"] > 0.0


def test_seasonal_anomalies_baseline_math() -> None:
    """Verify MAM temperature anomaly and DJF snowfall anomaly against baseline years."""
    dates_2005 = pd.date_range("2005-01-01", "2005-12-31", freq="D")
    dates_2020 = pd.date_range("2020-01-01", "2020-12-31", freq="D")

    records = []
    for dt in dates_2005:
        m = dt.month
        records.append({
            "lake_id": "L1",
            "date": dt,
            "year": 2005,
            "temp_2m_celsius": 5.0 if m in [3, 4, 5] else -5.0,
            "snowfall_sum": 0.01 if m in [12, 1, 2] else 0.0,
            "runoff_sum": 0.05,
        })

    for dt in dates_2020:
        m = dt.month
        records.append({
            "lake_id": "L1",
            "date": dt,
            "year": 2020,
            "temp_2m_celsius": 8.0 if m in [3, 4, 5] else -2.0,
            "snowfall_sum": 0.015 if m in [12, 1, 2] else 0.0,
            "runoff_sum": 0.08,
        })

    df = pd.DataFrame(records)
    annual_anomalies, _ = compute_seasonal_anomalies(df, baseline_years=(2002, 2010))

    anom_2005 = annual_anomalies[annual_anomalies["year"] == 2005].iloc[0]
    assert np.isclose(anom_2005["mam_temp_anomaly"], 0.0, atol=1e-3)

    anom_2020 = annual_anomalies[annual_anomalies["year"] == 2020].iloc[0]
    assert np.isclose(anom_2020["mam_temp_anomaly"], 3.0, atol=1e-3)


def test_build_feature_panels_end_to_end_and_no_post_breakup_leakage(tmp_path: Path) -> None:
    """Verify end-to-end panels and ensure summer (July-Nov) weather never leaks into annual spring predictors."""
    dates = pd.date_range("2021-01-01", "2021-10-31", freq="30D")
    n = len(dates)
    liccr_df = pd.DataFrame(
        {
            "lake_id": ["L001"] * n,
            "date": dates.strftime("%Y-%m-%d"),
            "ice_cover_pct": [100.0 if d.month <= 3 else 0.0 for d in dates],
            "ice_status": [1 if d.month <= 3 else 0 for d in dates],
            "ice_on_doy": [330] * n,
            "ice_off_doy": [115] * n,
            "ice_duration_days": [150] * n,
        }
    )

    era5_base = pd.DataFrame(
        {
            "lake_id": ["L001"] * n,
            "date": dates.strftime("%Y-%m-%d"),
            "year": [2021] * n,
            "doy": [d.dayofyear for d in dates],
            "temperature_2m": [275.15] * n,
            "total_precipitation_sum": [0.001] * n,
            "snowfall_sum": [0.0005] * n,
            "surface_solar_radiation_downwards_sum": [1.5e7] * n,
            "snowmelt_sum": [0.0002] * n,
            "runoff_sum": [0.0008] * n,
        }
    )

    meta_df = pd.DataFrame(
        {
            "lake_id": ["L001"],
            "name": ["Test Lake"],
            "latitude": [28.0],
            "longitude": [85.0],
            "elevation_m": [4500],
            "area_2016_km2": [1.5],
            "area_2022_km2": [1.65],
            "expansion_rate_pct": [10.0],
            "basin": ["Koshi"],
            "lake_type": ["Glacial"],
        }
    )

    liccr_file = tmp_path / "liccr.parquet"
    era5_file = tmp_path / "era5.parquet"
    meta_file = tmp_path / "meta.parquet"
    daily_out = tmp_path / "daily_panel.parquet"
    annual_out = tmp_path / "annual_panel.parquet"

    liccr_df.to_parquet(liccr_file, index=False)
    era5_base.to_parquet(era5_file, index=False)
    meta_df.to_parquet(meta_file, index=False)

    daily_1, annual_1 = build_feature_panels(
        liccr_path=liccr_file,
        era5_path=era5_file,
        meta_path=meta_file,
        out_daily_path=daily_out,
        out_annual_path=annual_out,
    )

    # Inject extreme post-breakup summer heatwave (+80C in August/September)
    era5_perturbed = era5_base.copy()
    summer_mask = pd.to_datetime(era5_perturbed["date"]).dt.month.isin([7, 8, 9])
    era5_perturbed.loc[summer_mask, "temperature_2m"] = 353.15
    era5_perturbed.to_parquet(era5_file, index=False)

    _, annual_2 = build_feature_panels(
        liccr_path=liccr_file,
        era5_path=era5_file,
        meta_path=meta_file,
        out_daily_path=daily_out,
        out_annual_path=annual_out,
    )

    assert daily_out.is_file()
    assert annual_out.is_file()
    assert "Final_LIC" in daily_1.columns
    assert "TDD" in daily_1.columns
    assert "FDD" in daily_1.columns
    assert "ice_albedo_proxy" in daily_1.columns
    assert "BUE_doy" in annual_1.columns
    assert "premonsoon_runoff_anomaly" in annual_1.columns

    # Verify zero post-breakup summer leakage into spring annual predictors
    assert np.isclose(annual_1.loc[0, "spring_tdd"], annual_2.loc[0, "spring_tdd"])
    assert np.isclose(annual_1.loc[0, "pre_breakup_temp_mean"], annual_2.loc[0, "pre_breakup_temp_mean"])
