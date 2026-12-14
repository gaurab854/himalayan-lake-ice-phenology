"""Unit tests for Step 2: U-Net Encoder-Decoder CNN, Dice+Focal Loss, and Spatial Metrics."""

from pathlib import Path
import numpy as np

from src.models.unet import (
    UNetModelAdapter,
    compute_segmentation_metrics,
    dice_focal_loss_numpy,
)
from src.segmentation.build_basin_patches import synthesize_lake_physics_patch
from src.utils.config import load_config


def test_segmentation_metrics_exact_math() -> None:
    """Verify mIoU, per-class Dice/F1, and Open Water Fraction MAE on known masks."""
    true_mask = np.zeros((10, 10), dtype=np.int64)
    true_mask[2:6, 2:6] = 1  # 16 water pixels
    true_mask[6:8, 2:6] = 2  # 8 ice pixels -> true OWF = 16 / 24 = 0.6667

    # Perfect prediction
    m_perfect = compute_segmentation_metrics(true_mask, true_mask)
    assert m_perfect["miou"] == 1.0
    assert m_perfect["dice_water"] == 1.0
    assert m_perfect["dice_ice"] == 1.0
    assert m_perfect["owf_mae"] == 0.0

    # Perturbed prediction: swap 4 water pixels to ice (12 water, 12 ice -> pred OWF = 0.5)
    pred_mask = true_mask.copy()
    pred_mask[5, 2:6] = 2
    m_partial = compute_segmentation_metrics(pred_mask, true_mask)
    assert 0.5 < m_partial["miou"] < 1.0
    assert np.isclose(m_partial["owf_mae"], abs(0.5 - (16.0 / 24.0)), atol=1e-3)


def test_dice_focal_loss_monotonicity_and_focusing() -> None:
    """Verify combined Dice+Focal loss rewards confident correct logits and penalizes errors."""
    targets = np.zeros((2, 16, 16), dtype=np.int64)
    targets[:, 4:10, 4:10] = 1
    targets[:, 10:14, 4:10] = 2

    # High-confidence correct logits
    good_logits = np.full((2, 3, 16, 16), -6.0, dtype=np.float32)
    for cls_idx in range(3):
        good_logits[:, cls_idx][targets == cls_idx] = 6.0

    # High-confidence wrong logits
    bad_logits = -good_logits

    loss_good = dice_focal_loss_numpy(good_logits, targets)
    loss_bad = dice_focal_loss_numpy(bad_logits, targets)

    assert loss_good < 0.02
    assert loss_bad > 2.0
    assert loss_good < loss_bad


def test_unet_adapter_fit_predict_5ch_and_7ch_and_save_load(tmp_path: Path) -> None:
    """Verify UNetModelAdapter trains, improves segmentation mIoU, supports 5ch/7ch, and saves/loads."""
    cfg = load_config()
    lakes = [
        {"lake_id": "K1", "basin": "Koshi", "elevation_m": 4600.0, "latitude": 27.9, "area_2022_km2": 1.6},
        {"lake_id": "K2", "basin": "Karnali", "elevation_m": 3500.0, "latitude": 29.4, "area_2022_km2": 5.0},
        {"lake_id": "G1", "basin": "Gandaki", "elevation_m": 4200.0, "latitude": 28.5, "area_2022_km2": 1.2},
    ]

    patches_7ch = []
    masks = []
    for lk in lakes:
        for s_name, doy in [("winter_frozen", 20), ("spring_breakup", 108), ("summer_open", 195)]:
            p, m, _ = synthesize_lake_physics_patch(lk, season_name=s_name, doy=doy, img_size=48)
            patches_7ch.append(p)
            masks.append(m)

    x_all = np.stack(patches_7ch, axis=0)  # (9, 7, 48, 48)
    y_all = np.stack(masks, axis=0)        # (9, 48, 48)

    # Train on Seen Basins (Koshi + Karnali: first 6 patches), test on Unseen Gandaki (last 3 patches)
    x_train, y_train = x_all[:6], y_all[:6]
    x_test, y_test = x_all[6:], y_all[6:]

    # 1. Test 7-channel Physics-Guided U-Net (compact width for fast CPU test convergence)
    cfg["models"]["segmentation"]["base_filters"] = 8
    cfg["models"]["segmentation"]["dropout"] = 0.0
    model_7ch = UNetModelAdapter(in_channels=7, num_classes=3, config=cfg)
    history = model_7ch.fit_arrays(x_train, y_train, val_patches=x_test, val_masks=y_test, epochs=28, batch_size=3, lr=4e-3)
    assert len(history) >= 1

    probs = model_7ch.predict_proba(x_test)
    preds = model_7ch.predict_mask(x_test)
    assert probs.shape == (3, 3, 48, 48)
    assert np.allclose(probs.sum(axis=1), 1.0, atol=1e-4)
    assert preds.shape == (3, 48, 48)

    test_metrics = compute_segmentation_metrics(preds, y_test)
    # Unseen Gandaki valley segmentation should strongly beat random 3-class chance (mIoU >> 0.33)
    assert test_metrics["miou"] > 0.65

    # Checkpoint round-trip in isolated tmp_path
    ckpt_file = tmp_path / "unet_7ch.ckpt"
    model_7ch.save(ckpt_file)
    assert ckpt_file.is_file()
    reloaded = UNetModelAdapter.load(ckpt_file, config=cfg)
    assert np.array_equal(preds, reloaded.predict_mask(x_test))

    # 2. Test 5-channel Optical-Only U-Net mode
    model_5ch = UNetModelAdapter(in_channels=5, num_classes=3, config=cfg)
    model_5ch.fit_arrays(x_train[:, :5], y_train, epochs=6, batch_size=3)
    preds_5ch = model_5ch.predict_mask(x_test[:, :5])
    assert preds_5ch.shape == (3, 48, 48)
