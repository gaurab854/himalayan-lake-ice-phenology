"""Unit tests for real Sentinel-2 L2A + Copernicus DEM glacial lake decoding and spatial CV."""

from pathlib import Path
import numpy as np
import pandas as pd

from src.models.eval_real_s2 import (
    compute_binary_water_metrics,
    decode_cryosentinel_chip,
    get_leave_one_region_out_splits,
    predict_ndwi_physics_baseline,
)


def test_decode_cryosentinel_chip_shapes_and_ndwi_bounds() -> None:
    """Verify byte-buffer decoding produces valid [0, 1] 7-channel tensors and binary masks."""
    h, w = 32, 32
    s2 = np.full((12, h, w), 1800, dtype=np.uint16)  # ~0.18 land reflectance
    # Inject a dark clear glacial lake patch in center (Green=0.05, NIR=0.01, SWIR=0.01)
    s2[1, 8:20, 8:20] = 300   # B02 Blue
    s2[2, 8:20, 8:20] = 500   # B03 Green
    s2[3, 8:20, 8:20] = 200   # B04 Red
    s2[7, 8:20, 8:20] = 100   # B08 NIR
    s2[10, 8:20, 8:20] = 100  # B11 SWIR1

    dem = np.full((h, w), 4600, dtype=np.int16)
    mask = np.zeros((h, w), dtype=np.uint8)
    mask[8:20, 8:20] = 1

    x7, y_bin = decode_cryosentinel_chip(
        s2_bytes=s2.tobytes(),
        dem_bytes=dem.tobytes(),
        mask_bytes=mask.tobytes(),
        s2_shape=(12, h, w),
        mask_shape=(h, w),
    )

    assert x7.shape == (7, h, w)
    assert x7.dtype == np.float32
    assert float(x7.min()) >= 0.0 and float(x7.max()) <= 1.0
    assert y_bin.shape == (h, w)
    assert set(np.unique(y_bin)) == {0, 1}

    # Physics NDWI baseline must cleanly recover the clear water patch
    pred = predict_ndwi_physics_baseline(x7[None, ...])[0]
    m = compute_binary_water_metrics(pred, y_bin)
    assert m["water_iou"] > 0.95
    assert m["water_dice"] > 0.95


def test_leave_one_region_out_zero_region_and_lake_leakage() -> None:
    """Verify strict spatial separation: zero shared regions or lakes across train/val/test."""
    rows = []
    regions = ["western_himalaya", "central_himalaya", "eastern_himalaya", "tibetan_plateau"]
    for r_i, reg in enumerate(regions):
        for l_i in range(4):
            for chip_k in range(2):
                rows.append({
                    "chip_id": f"{reg}_L{l_i}_c{chip_k}",
                    "region": reg,
                    "lake_id": f"GL_{r_i}_{l_i}",
                })
    meta_df = pd.DataFrame(rows)
    folds = get_leave_one_region_out_splits(meta_df, val_lake_frac=0.25, seed=42)
    assert len(folds) == 4

    for f in folds:
        held = f["held_out_region"]
        tr = meta_df.loc[f["train_idx"]]
        va = meta_df.loc[f["val_idx"]]
        te = meta_df.loc[f["test_idx"]]

        assert set(te["region"].unique()) == {held}
        assert held not in set(tr["region"].unique())
        assert held not in set(va["region"].unique())

        tr_lakes = set(tr["lake_id"])
        va_lakes = set(va["lake_id"])
        te_lakes = set(te["lake_id"])
        assert tr_lakes.isdisjoint(va_lakes)
        assert tr_lakes.isdisjoint(te_lakes)
        assert va_lakes.isdisjoint(te_lakes)
        assert len(tr) + len(va) + len(te) == len(meta_df)
