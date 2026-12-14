"""Unit tests for Step 3: 4-Fold Spatial LOBO-CV U-Net Trainer & Tabular LOBO Trainer."""

from pathlib import Path
import pandas as pd

from src.models.train_tabular import run_tabular_training
from src.models.train_unet_lobo import run_unet_lobo_cv
from src.utils.config import load_config


def test_unet_lobo_cv_4fold_rotation_and_elevation_metrics(tmp_path: Path) -> None:
    """Verify full 4-basin LOBO rotation (`Koshi`, `Gandaki`, `Karnali`, `Transboundary-HMA`) in isolated tmp_path."""
    cfg = load_config()
    manifest_p = tmp_path / "s2_patches" / "patch_manifest.parquet"
    models_dir = tmp_path / "models" / "unet_lobo"
    results_dir = tmp_path / "results"

    basin_df, elev_df = run_unet_lobo_cv(
        config=cfg,
        channel_modes=["physics_7"],
        smoke_test=True,
        epochs_override=12,
        manifest_path=manifest_p,
        models_dir=models_dir,
        results_dir=results_dir,
    )

    # 4 folds + MEAN + STD = 6 rows
    assert len(basin_df) == 6
    fold_rows = basin_df[basin_df["fold"].isin([1, 2, 3, 4])]
    assert set(fold_rows["held_out_basin"]) == {"Koshi", "Gandaki", "Karnali", "Transboundary-HMA"}

    mean_row = basin_df[basin_df["fold"] == "MEAN"].iloc[0]
    assert mean_row["miou"] > 0.60
    assert mean_row["owf_mae"] < 0.25

    # Elevation zones evaluated
    assert len(elev_df) >= 2
    assert (results_dir / "unet_lobo_metrics.csv").is_file()
    assert (results_dir / "unet_elevation_metrics.csv").is_file()
    assert len(list((results_dir / "segmentation").glob("lobo_heldout_*.png"))) == 4


def test_tabular_temporal_and_lobo_cv_smoke(tmp_path: Path) -> None:
    """Verify Temporal Split + Spatial LOBO-CV tabular training produces metrics & saved models."""
    cfg = load_config()
    rows = []
    basins = ["Koshi", "Gandaki", "Karnali", "Transboundary-HMA"]
    for i, basin in enumerate(basins):
        elev = 3600 + i * 450
        for yr in [2005, 2010, 2015, 2019, 2020, 2022, 2023]:
            temp_anom = 0.04 * (yr - 2005)
            rows.append({
                "lake_id": f"L_{i}",
                "basin": basin,
                "year": yr,
                "elevation_m": elev,
                "latitude": 28.0 + 0.3 * i,
                "longitude": 82.0 + 1.5 * i,
                "area_2022_km2": 1.5 + i,
                "expansion_rate_pct": 5.0 + i,
                "spring_tdd": 45.0 + 5.0 * temp_anom,
                "winter_fdd": 600.0 + 0.2 * elev,
                "pre_breakup_temp_mean": -4.0 + temp_anom,
                "pre_breakup_precip_sum": 0.12,
                "pre_breakup_snowmelt_sum": 0.04,
                "mam_temp_anomaly": temp_anom,
                "djf_snowfall_anomaly": 0.0,
                "spring_albedo_absorbed": 1.2e7,
                "BUE_lag1": 100.0 + 0.02 * (elev - 3600),
                "BUE_doy": 100.0 + 0.02 * (elev - 3600) - 3.0 * temp_anom,
                "premonsoon_runoff_anomaly": 0.002 * temp_anom,
            })

    panel_file = tmp_path / "annual_panel.parquet"
    pd.DataFrame(rows).to_parquet(panel_file, index=False)

    metrics_df = run_tabular_training(
        config=cfg,
        annual_panel_path=panel_file,
        models_dir=tmp_path / "models" / "baselines",
        results_csv_path=tmp_path / "results" / "baseline_metrics.csv",
    )

    assert len(metrics_df) > 0
    assert set(metrics_df["scheme"]) == {"Temporal_2021_2024", "Spatial_LOBO_CV"}
    assert (tmp_path / "results" / "baseline_metrics.csv").is_file()
    assert (tmp_path / "models" / "tuned" / "best_BUE_doy.pkl").is_file()
