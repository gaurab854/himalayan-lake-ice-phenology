"""Unit tests for climate warming & snowfall scenario inference (Step 5)."""

from pathlib import Path
import pickle
import numpy as np
import pandas as pd
import pytest

from src.inference.predict import (
    assess_cryosphere_risk,
    build_perturbed_features,
    doy_to_calendar_str,
    format_prediction_report,
    predict_lake_scenario,
)
from src.models.train_tabular import FEATURE_COLUMNS, RidgeFallbackRegressor


def test_doy_to_calendar_str() -> None:
    """Verify DOY conversion produces expected calendar dates and clamps bounds."""
    assert doy_to_calendar_str(1.0) == "Jan 01"
    assert doy_to_calendar_str(105.0) == "Apr 15"
    assert doy_to_calendar_str(365.0) == "Dec 31"
    assert doy_to_calendar_str(400.0) == "Dec 31"


def test_build_perturbed_features_warming_physics() -> None:
    """Warmer temperatures must increase TDD, decrease FDD, and raise MAM anomaly."""
    base = {
        "elevation_m": 4580.0,
        "pre_breakup_temp_mean": -4.0,
        "mam_temp_anomaly": 0.5,
        "spring_tdd": 85.0,
        "winter_fdd": 920.0,
        "djf_snowfall_anomaly": 0.0,
        "pre_breakup_snowmelt_sum": 0.08,
        "spring_albedo_absorbed": 1.2e7,
    }
    warm = build_perturbed_features(base, temp_delta_c=2.5, snow_delta_pct=-20.0, baseline_djf_snowfall=0.30)

    assert np.isclose(warm["pre_breakup_temp_mean"], -1.5)
    assert np.isclose(warm["mam_temp_anomaly"], 3.0)
    assert warm["spring_tdd"] > base["spring_tdd"]
    assert warm["winter_fdd"] < base["winter_fdd"]
    assert warm["djf_snowfall_anomaly"] < base["djf_snowfall_anomaly"]
    assert warm["spring_albedo_absorbed"] > base["spring_albedo_absorbed"]


def test_predict_lake_scenario_end_to_end(tmp_path: Path) -> None:
    """Verify end-to-end scenario inference using synthetic annual panel and trained bundles."""
    rng = np.random.default_rng(42)
    rows = []
    for yr in range(2005, 2025):
        t_anom = 0.08 * (yr - 2005)
        bue = 122.0 - 4.2 * t_anom + rng.normal(0.0, 0.3)
        runoff_anom = 0.015 * t_anom + rng.normal(0.0, 0.001)
        rows.append(
            {
                "lake_id": "HMA_L001",
                "name": "Tsho Rolpa",
                "basin": "Koshi",
                "lake_type": "Moraine-dammed Proglacial",
                "year": yr,
                "elevation_m": 4580.0,
                "latitude": 27.854,
                "longitude": 86.476,
                "area_2016_km2": 1.54,
                "area_2022_km2": 1.68,
                "expansion_rate_pct": 9.09,
                "spring_tdd": 75.0 + 30.0 * t_anom,
                "winter_fdd": 900.0 - 45.0 * t_anom,
                "pre_breakup_temp_mean": -4.5 + t_anom,
                "pre_breakup_precip_sum": 0.25,
                "pre_breakup_snowmelt_sum": 0.09 + 0.01 * t_anom,
                "mam_temp_anomaly": t_anom,
                "djf_snowfall_anomaly": -0.01 * t_anom,
                "baseline_djf_snowfall": 0.30,
                "baseline_premonsoon_runoff": 0.08,
                "spring_albedo_absorbed": 1.2e7 * (1.0 + 0.03 * t_anom),
                "BUE_lag1": bue + 0.3,
                "BUE_doy": bue,
                "premonsoon_runoff_anomaly": runoff_anom,
            }
        )

    panel_df = pd.DataFrame(rows)
    panel_p = tmp_path / "annual_panel.parquet"
    meta_p = tmp_path / "meta.parquet"
    tuned_dir = tmp_path / "tuned"
    tuned_dir.mkdir(parents=True)

    panel_df.to_parquet(panel_p, index=False)
    panel_df.tail(1)[
        ["lake_id", "name", "basin", "lake_type", "elevation_m", "latitude", "longitude", "area_2022_km2", "expansion_rate_pct"]
    ].to_parquet(meta_p, index=False)

    x_mat = panel_df[FEATURE_COLUMNS].to_numpy(dtype=np.float64)
    medians = panel_df[FEATURE_COLUMNS].median().to_dict()

    for target in ("BUE_doy", "premonsoon_runoff_anomaly"):
        reg = RidgeFallbackRegressor(alpha=1.0).fit(x_mat, panel_df[target].to_numpy(dtype=np.float64))
        with open(tuned_dir / f"best_{target}.pkl", "wb") as f:
            pickle.dump(
                {
                    "model": reg,
                    "model_name": "RidgeFallback",
                    "target": target,
                    "features": FEATURE_COLUMNS,
                    "medians": medians,
                },
                f,
            )

    res = predict_lake_scenario(
        lake_name="tsho rolpa",
        temp_delta_c=2.0,
        snow_delta_pct=-15.0,
        annual_panel_path=panel_p,
        meta_path=meta_p,
        models_tuned_dir=tuned_dir,
    )

    assert res["lake_id"] == "HMA_L001"
    assert res["basin"] == "Koshi"
    # +2C warming should shift ice break-up earlier (negative shift -> positive open-water gain)
    assert res["phenology_forecast"]["ice_off_shift_days"] < 0.0
    assert res["phenology_forecast"]["spring_open_water_gain_days"] > 0.0
    assert "High" in res["cryosphere_risk_signal"]

    report = format_prediction_report(res)
    assert "Tsho Rolpa" in report
    assert "Pre-Monsoon Runoff" in report


def test_predict_unknown_lake_raises_error(tmp_path: Path) -> None:
    """Querying a non-existent lake ID must raise a clean ValueError."""
    df = pd.DataFrame({"lake_id": ["HMA_L001"], "name": ["Tsho Rolpa"], "year": [2023]})
    p = tmp_path / "annual.parquet"
    df.to_parquet(p, index=False)

    with pytest.raises(ValueError, match="not found"):
        predict_lake_scenario(lake_id="UNKNOWN_999", annual_panel_path=p, models_tuned_dir=tmp_path)


def test_assess_cryosphere_risk_tiers() -> None:
    """Verify high/moderate/low qualitative hazard tiers."""
    assert assess_cryosphere_risk("Moraine-dammed Proglacial", 12.0, -8.5, 14.0).startswith("High")
    assert assess_cryosphere_risk("Glacial", 4.0, -3.0, 2.0).startswith("Moderate")
    assert assess_cryosphere_risk("Alpine Tectonic", 0.0, -1.0, 0.5).startswith("Low")
