"""Unit tests for Sentinel-2 water/ice segmentation, NDWI/NDSI thresholds, and overlays."""

from pathlib import Path
import numpy as np

from src.segmentation.sentinel_water_ice import (
    compute_ndsi,
    compute_ndwi,
    compute_open_water_fraction,
    export_sentinel_patches,
    generate_synthetic_sentinel_patch,
    generate_weak_supervision_mask,
    save_segmentation_overlay,
)


def test_ndwi_and_ndsi_formulas() -> None:
    """Verify correct calculation of NDWI and NDSI indices."""
    green = np.array([0.5, 0.6])
    nir = np.array([0.1, 0.6])
    swir = np.array([0.1, 0.05])

    # NDWI = (0.5 - 0.1) / (0.5 + 0.1) = 0.4 / 0.6 = 0.6667
    ndwi = compute_ndwi(green, nir)
    assert np.isclose(ndwi[0], 0.666667, atol=1e-4)

    # NDSI = (0.6 - 0.05) / (0.6 + 0.05) = 0.55 / 0.65 = 0.84615
    ndsi = compute_ndsi(green, swir)
    assert np.isclose(ndsi[1], 0.84615, atol=1e-4)


def test_weak_supervision_mask_classes() -> None:
    """Verify classification into 0=Land, 1=Open Water, 2=Ice/Snow."""
    # 3 pixels:
    # Pixel 0: Land (NDWI < 0.2, NDSI < 0.4)
    # Pixel 1: Water (NDWI > 0.2, NDSI <= 0.4)
    # Pixel 2: Ice (NDSI > 0.4)
    patch = np.zeros((5, 1, 3), dtype=np.float32)

    # Pixel 0: Land (Red & SWIR high, Green moderate, NIR moderate)
    patch[:, 0, 0] = [0.15, 0.18, 0.22, 0.24, 0.28]

    # Pixel 1: Open Water (Green moderate, NIR very low, SWIR very low)
    patch[:, 0, 1] = [0.12, 0.16, 0.06, 0.02, 0.02]

    # Pixel 2: Ice / Snow (Green very high, SWIR very low)
    patch[:, 0, 2] = [0.70, 0.80, 0.75, 0.70, 0.10]

    mask = generate_weak_supervision_mask(patch, ndwi_threshold=0.2, ndsi_threshold=0.4)

    assert mask[0, 0] == 0  # Land
    assert mask[0, 1] == 1  # Open Water
    assert mask[0, 2] == 2  # Ice/Snow


def test_open_water_fraction_calculation() -> None:
    """Verify open water fraction math."""
    # Mask with 60 water pixels, 40 ice pixels, 100 land pixels
    mask = np.zeros((20, 10), dtype=np.int64)
    mask.flat[:60] = 1   # Open water
    mask.flat[60:100] = 2 # Ice

    owf = compute_open_water_fraction(mask)
    assert owf == 0.6  # 60 / (60 + 40) = 0.60

    # 100% frozen lake
    ice_only = np.full((10, 10), 2, dtype=np.int64)
    assert compute_open_water_fraction(ice_only) == 0.0

    # 100% open water lake
    water_only = np.full((10, 10), 1, dtype=np.int64)
    assert compute_open_water_fraction(water_only) == 1.0


def test_synthetic_patch_seasonality() -> None:
    """Verify winter patch exhibits high ice fraction and summer patch exhibits high open water."""
    _, winter_mask = generate_synthetic_sentinel_patch("Tsho_Rolpa", season="winter", img_size=64)
    _, summer_mask = generate_synthetic_sentinel_patch("Tsho_Rolpa", season="summer", img_size=64)

    owf_winter = compute_open_water_fraction(winter_mask)
    owf_summer = compute_open_water_fraction(summer_mask)

    assert owf_winter < 0.10  # Almost completely frozen in winter
    assert owf_summer > 0.90  # Almost completely open water in summer


def test_export_patches_and_overlay(tmp_path: Path) -> None:
    """Verify exporting patches and saving side-by-side overlay figures."""
    patches_dir = tmp_path / "patches"
    spotlights = [{"lake_id": "TEST_L1", "name": "Test_Spotlight", "lat": 28.0, "lon": 85.0}]

    manifest = export_sentinel_patches(spotlight_lakes=spotlights, output_dir=patches_dir)
    assert len(manifest) == 2  # 1 winter + 1 summer

    for item in manifest:
        assert Path(item["patch_path"]).is_file()
        assert Path(item["mask_path"]).is_file()

    # Test overlay plotting
    patch = np.load(manifest[0]["patch_path"])
    mask = np.load(manifest[0]["mask_path"])
    out_overlay = tmp_path / "overlay.png"

    saved_path = save_segmentation_overlay(
        patch=patch,
        ground_truth_mask=mask,
        predicted_mask=mask,
        output_path=out_overlay,
        title="Test Overlay",
    )
    assert saved_path.is_file()
    assert saved_path.stat().st_size > 1000  # Non-empty PNG image
