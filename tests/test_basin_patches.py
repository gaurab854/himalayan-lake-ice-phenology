"""Unit tests for Step 1 multi-basin Sentinel-2 + Physics patches and Spatial LOBO-CV splits."""

from pathlib import Path
import numpy as np

from src.segmentation.build_basin_patches import (
    CANONICAL_BASINS,
    assign_elevation_band,
    build_multi_basin_patches,
    get_lobo_splits,
    synthesize_lake_physics_patch,
)
from src.utils.config import load_config


def test_elevation_band_assignment() -> None:
    """Verify Himalayan cryosphere elevation zone bucketing."""
    assert assign_elevation_band(3611.0) == "<4200m"
    assert assign_elevation_band(4580.0) == "4200-4800m"
    assert assign_elevation_band(5010.0) == ">4800m"


def test_physics_patch_shape_and_elevation_ice_gradient() -> None:
    """Verify (7, H, W) tensor bounds and higher spring ice cover at higher elevations."""
    low_lake = {"lake_id": "LOW_1", "basin": "Karnali", "elevation_m": 3100.0, "latitude": 29.5, "area_2022_km2": 5.0}
    high_lake = {"lake_id": "HIGH_1", "basin": "Transboundary-HMA", "elevation_m": 5300.0, "latitude": 30.2, "area_2022_km2": 5.0}

    p_low, m_low, t_low = synthesize_lake_physics_patch(low_lake, season_name="spring_breakup", doy=108, img_size=64)
    p_high, m_high, t_high = synthesize_lake_physics_patch(high_lake, season_name="spring_breakup", doy=108, img_size=64)

    assert p_low.shape == (7, 64, 64)
    assert m_low.shape == (64, 64)
    assert p_low.dtype == np.float32
    assert float(p_low.min()) >= 0.0 and float(p_low.max()) <= 1.0
    assert set(np.unique(m_low)).issubset({0, 1, 2})

    # Lapse rate check: 5300m lake must be colder and retain greater spring ice fraction than 3100m lake
    assert t_high < t_low
    ice_frac_low = np.sum(m_low == 2) / max(1, np.sum(m_low > 0))
    ice_frac_high = np.sum(m_high == 2) / max(1, np.sum(m_high > 0))
    assert ice_frac_high > ice_frac_low


def test_multi_basin_smoke_manifest_and_zero_leakage_lobo_splits(tmp_path: Path) -> None:
    """Verify all 4 basins are populated and LOBO folds have zero basin or lake_id leakage."""
    cfg = load_config()
    out_dir = tmp_path / "s2_patches"
    manifest_file = out_dir / "patch_manifest.parquet"

    manifest_df = build_multi_basin_patches(
        config=cfg,
        smoke_test=True,
        output_dir=out_dir,
        manifest_path=manifest_file,
    )

    assert manifest_file.is_file()
    # 4 basins * 2 lakes/basin * 3 smoke-test seasons = 24 patches
    assert len(manifest_df) == 24
    assert set(manifest_df["basin"].unique()) == set(CANONICAL_BASINS)

    folds = get_lobo_splits(manifest_df, val_lake_fraction=0.5, seed=42)
    assert len(folds) == 4

    for fold in folds:
        held_out = fold["held_out_basin"]
        train_df = fold["train_df"]
        val_df = fold["val_df"]
        test_df = fold["test_df"]

        # 1. Strict Spatial LOBO check: held-out valley appears ONLY in test_df
        assert set(test_df["basin"].unique()) == {held_out}
        assert held_out not in set(train_df["basin"].unique())
        assert held_out not in set(val_df["basin"].unique())

        # 2. Strict Lake-Group check: zero lake_id shared across train, val, and test
        train_lakes = set(train_df["lake_id"].unique())
        val_lakes = set(val_df["lake_id"].unique())
        test_lakes = set(test_df["lake_id"].unique())

        assert train_lakes.isdisjoint(val_lakes)
        assert train_lakes.isdisjoint(test_lakes)
        assert val_lakes.isdisjoint(test_lakes)

        # 3. Partition completeness: every patch accounted for
        assert len(train_df) + len(val_df) + len(test_df) == len(manifest_df)
