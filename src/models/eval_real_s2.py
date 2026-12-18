"""Real Sentinel-2 L2A + Copernicus 30m DEM Glacial Lake Segmentation Pipeline.

Decodes real 10 m ESA Sentinel-2 L2A (`12 x 224 x 224` uint16 surface reflectance) and
30 m Copernicus DEM (`1 x 224 x 224` int16 elevation in meters) chips from the open
High Mountain Asia benchmark (`CryoSentinel-GLOF v3`, Hugging Face DOI `10.57967/hf/8823`).

Supports:
    - Exact 7-channel physics feature extraction:
      `[B02 (Blue), B03 (Green), B04 (Red), B08 (NIR), B11 (SWIR1), NDWI, DEM_norm]`
    - 5-channel optical-only ablation (`[B02, B03, B04, B08, B11]`)
    - Strict Spatial Leave-One-Region-Out CV (`western_himalaya`, `central_himalaya`,
      `eastern_himalaya`, `tibetan_plateau`) with zero shared `lake_id` across splits
    - Honest imbalanced glacial-lake metrics (`water_iou`, `water_dice`, `precision`,
      `recall`) alongside the standard NDWI spectral physics baseline
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
from typing import Any

_project_root = Path(__file__).resolve().parent.parent.parent
if str(_project_root) not in sys.path:
    sys.path.insert(0, str(_project_root))

import numpy as np
import pandas as pd

try:
    import torch
    import torch.nn.functional as F
except (ImportError, OSError):
    torch = None  # type: ignore[assignment]
    F = None  # type: ignore[assignment]

from src.models.unet import TORCH_AVAILABLE, HimalayanUNet
from src.utils.logger import get_logger

logger = get_logger("lake_ice.real_s2")

# Standard ESA Sentinel-2 L2A 12-band indices matching B02, B03, B04, B08, B11
S2_OPTICAL_5_IDX: tuple[int, ...] = (1, 2, 3, 7, 10)
# Extended 7 optical bands for v2 multimodal: B02, B03, B04, B05 (Red-Edge 1), B08 (NIR), B11 (SWIR1), B12 (SWIR2)
S2_OPTICAL_7_IDX: tuple[int, ...] = (1, 2, 3, 4, 7, 10, 11)
HIMALAYAN_REGIONS: tuple[str, ...] = (
    "western_himalaya",
    "central_himalaya",
    "eastern_himalaya",
    "tibetan_plateau",
)


def decode_cryosentinel_chip(
    s2_bytes: bytes,
    dem_bytes: bytes,
    mask_bytes: bytes,
    s2_shape: tuple[int, int, int] = (12, 224, 224),
    mask_shape: tuple[int, int] = (224, 224),
) -> tuple[np.ndarray, np.ndarray]:
    """Decode raw CryoSentinel Parquet byte buffers into `(7, H, W)` float32 tensor and `(H, W)` binary mask.

    Channels returned:
        0: B02 (Blue,  490 nm)  in [0, 1]
        1: B03 (Green, 560 nm)  in [0, 1]
        2: B04 (Red,   665 nm)  in [0, 1]
        3: B08 (NIR,   842 nm)  in [0, 1]
        4: B11 (SWIR1, 1610 nm) in [0, 1]
        5: NDWI = (B03 - B08) / (B03 + B08 + 1e-6) scaled to [0, 1] via (ndwi + 1) / 2
        6: DEM_norm = clip((elev_m - 2500) / 3500, 0, 1)
    """
    s2_12 = np.frombuffer(s2_bytes, dtype=np.uint16).reshape(s2_shape).astype(np.float32) / 10000.0
    s2_5 = np.clip(s2_12[list(S2_OPTICAL_5_IDX)], 0.0, 1.0)

    green, nir = s2_5[1], s2_5[3]
    ndwi_raw = np.clip((green - nir) / (green + nir + 1e-6), -1.0, 1.0)
    ndwi_01 = ((ndwi_raw + 1.0) * 0.5).astype(np.float32)

    dem_m = np.frombuffer(dem_bytes, dtype=np.int16).reshape(mask_shape).astype(np.float32)
    dem_norm = np.clip((dem_m - 2500.0) / 3500.0, 0.0, 1.0).astype(np.float32)

    x7 = np.concatenate([s2_5, ndwi_01[None, ...], dem_norm[None, ...]], axis=0).astype(np.float32)
    y_bin = (np.frombuffer(mask_bytes, dtype=np.uint8).reshape(mask_shape) > 0).astype(np.int64)
    return x7, y_bin


def decode_multimodal_13ch_chip(
    s2_bytes: bytes,
    s1_bytes: bytes,
    dem_bytes: bytes,
    mask_bytes: bytes,
    s2_shape: tuple[int, int, int] = (12, 224, 224),
    s1_shape: tuple[int, int, int] = (2, 224, 224),
    mask_shape: tuple[int, int] = (224, 224),
) -> tuple[np.ndarray, np.ndarray]:
    """Decode v2 13-channel multimodal tensor `(13, H, W)` in float32 `[0, 1]` + binary mask.

    Channels:
        0..6  : Sentinel-2 B02, B03, B04, B05 (Red-Edge 1), B08 (NIR), B11 (SWIR1), B12 (SWIR2)
        7..8  : NDWI_01, MNDWI_01
        9..10 : Copernicus 30 m DEM_norm, DEM_slope_norm (0 deg on flat lakes vs 16-78 deg cliffs)
        11..12: Sentinel-1 SAR VV_norm, VH_norm (dB mapped [-30, +5] -> [0, 1])
    """
    s2_12 = np.frombuffer(s2_bytes, dtype=np.uint16).reshape(s2_shape).astype(np.float32) / 10000.0
    s2_7 = np.clip(s2_12[list(S2_OPTICAL_7_IDX)], 0.0, 1.0)
    green, nir, swir1 = s2_7[1], s2_7[4], s2_7[5]

    ndwi_01 = ((np.clip((green - nir) / (green + nir + 1e-6), -1.0, 1.0) + 1.0) * 0.5).astype(np.float32)
    mndwi_01 = ((np.clip((green - swir1) / (green + swir1 + 1e-6), -1.0, 1.0) + 1.0) * 0.5).astype(np.float32)

    dem_m = np.frombuffer(dem_bytes, dtype=np.int16).reshape(mask_shape).astype(np.float32)
    dem_norm = np.clip((dem_m - 2500.0) / 3500.0, 0.0, 1.0).astype(np.float32)
    gy, gx = np.gradient(dem_m, 10.0)
    slope_deg = np.degrees(np.arctan(np.hypot(gx, gy)))
    slope_norm = np.clip(slope_deg / 45.0, 0.0, 1.0).astype(np.float32)

    s1_db = np.frombuffer(s1_bytes, dtype=np.float32).reshape(s1_shape)
    s1_db = np.nan_to_num(s1_db, nan=-15.0, posinf=5.0, neginf=-30.0)
    s1_norm = np.clip((s1_db + 30.0) / 35.0, 0.0, 1.0).astype(np.float32)

    x13 = np.concatenate(
        [s2_7, ndwi_01[None, ...], mndwi_01[None, ...], dem_norm[None, ...], slope_norm[None, ...], s1_norm],
        axis=0,
    ).astype(np.float32)
    y_bin = (np.frombuffer(mask_bytes, dtype=np.uint8).reshape(mask_shape) > 0).astype(np.int64)
    return x13, y_bin


def compute_binary_water_metrics(pred_mask: np.ndarray, true_mask: np.ndarray) -> dict[str, float]:
    """Compute honest glacial-lake binary segmentation metrics (IoU, Dice, Precision, Recall)."""
    p = pred_mask.astype(bool)
    t = true_mask.astype(bool)
    tp = float(np.sum(p & t))
    fp = float(np.sum(p & ~t))
    fn = float(np.sum(~p & t))
    tn = float(np.sum(~p & ~t))

    iou = tp / (tp + fp + fn + 1e-7)
    dice = (2.0 * tp) / (2.0 * tp + fp + fn + 1e-7)
    prec = tp / (tp + fp + 1e-7)
    rec = tp / (tp + fn + 1e-7)
    acc = (tp + tn) / (tp + tn + fp + fn + 1e-7)
    return {
        "pixel_accuracy": round(acc, 4),
        "water_iou": round(iou, 4),
        "water_dice": round(dice, 4),
        "precision": round(prec, 4),
        "recall": round(rec, 4),
        "true_water_pct": round(100.0 * float(np.mean(t)), 3),
        "pred_water_pct": round(100.0 * float(np.mean(p)), 3),
    }


def predict_ndwi_physics_baseline(x7: np.ndarray, ndwi_thresh: float = 0.2) -> np.ndarray:
    """Compute textbook McFeeters NDWI water mask on decoded `(N, 7, H, W)` Sentinel-2 tensors.

    Uses `NDWI > 0.2` plus low NIR/SWIR reflectance (`B08 < 0.12`, `B11 < 0.12`) so bright
    snow/ice (`NIR > 0.40`) is excluded without discarding clear alpine water (which also has high NDSI).
    """
    green, nir, swir = x7[:, 1], x7[:, 3], x7[:, 4]
    ndwi = (green - nir) / (green + nir + 1e-6)
    return ((ndwi > ndwi_thresh) & (nir < 0.12) & (swir < 0.12)).astype(np.int64)


def get_leave_one_region_out_splits(
    meta_df: pd.DataFrame,
    region_col: str = "region",
    lake_col: str = "lake_id",
    val_lake_frac: float = 0.15,
    seed: int = 42,
) -> list[dict[str, Any]]:
    """Create strict Leave-One-Region-Out CV splits with zero `lake_id` overlap across train/val/test."""
    regions = sorted(meta_df[region_col].dropna().unique().tolist())
    folds: list[dict[str, Any]] = []

    for fold_idx, held_out in enumerate(regions):
        test_idx = meta_df.index[meta_df[region_col] == held_out].to_numpy()
        test_lakes = set(meta_df.loc[test_idx, lake_col].astype(str))

        dev_mask = (meta_df[region_col] != held_out) & (~meta_df[lake_col].astype(str).isin(test_lakes))
        dev_df = meta_df[dev_mask]

        rng = np.random.default_rng(seed + fold_idx)
        val_lakes: set[str] = set()
        for reg in sorted(dev_df[region_col].unique()):
            reg_lakes = sorted(dev_df[dev_df[region_col] == reg][lake_col].astype(str).unique())
            n_val = max(1, int(round(len(reg_lakes) * val_lake_frac))) if len(reg_lakes) > 1 else 0
            if n_val > 0:
                val_lakes.update(str(x) for x in rng.choice(reg_lakes, size=n_val, replace=False))

        val_idx = dev_df.index[dev_df[lake_col].astype(str).isin(val_lakes)].to_numpy()
        train_idx = dev_df.index[~dev_df[lake_col].astype(str).isin(val_lakes)].to_numpy()

        folds.append({
            "fold": fold_idx + 1,
            "held_out_region": held_out,
            "train_regions": sorted(meta_df.loc[train_idx, region_col].unique().tolist()),
            "train_idx": train_idx,
            "val_idx": val_idx,
            "test_idx": test_idx,
        })

    return folds


def evaluate_checkpoint_on_parquet(
    checkpoint_path: Path,
    parquet_path: Path,
    batch_size: int = 8,
    threshold: float | None = None,
    use_tta: bool = False,
) -> dict[str, Any]:
    """Evaluate a saved PyTorch v1 (5/7-ch) or v2 (13-ch multimodal) checkpoint on a real CryoSentinel shard."""
    if not TORCH_AVAILABLE:
        raise RuntimeError("PyTorch is required to evaluate `.pt` U-Net checkpoints.")

    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    in_ch = int(ckpt.get("in_channels", 7))
    num_classes = int(ckpt.get("num_classes", 2))
    arch_name = str(ckpt.get("architecture", "HimalayanUNet"))
    base_filters = int(ckpt.get("base_filters", 32))
    dropout = float(ckpt.get("dropout", 0.15))
    thr = float(threshold if threshold is not None else ckpt.get("best_threshold", 0.5))

    df = pd.read_parquet(parquet_path)
    x_list, x7_ndwi_list, y_list = [], [], []
    for _, row in df.iterrows():
        s2_sh = tuple(int(v) for v in row["s2_shape"])
        m_sh = tuple(int(v) for v in row["mask_shape"])
        x7_ref, y_bin = decode_cryosentinel_chip(row["s2_bytes"], row["dem_bytes"], row["mask_bytes"], s2_sh, m_sh)
        x7_ndwi_list.append(x7_ref)
        if in_ch == 13:
            s1_sh = tuple(int(v) for v in row["s1_shape"])
            x_in, _ = decode_multimodal_13ch_chip(
                row["s2_bytes"], row["s1_bytes"], row["dem_bytes"], row["mask_bytes"], s2_sh, s1_sh, m_sh
            )
            x_list.append(x_in)
        else:
            x_list.append(x7_ref[:in_ch])
        y_list.append(y_bin)

    x_all = np.stack(x_list, axis=0)
    x7_all = np.stack(x7_ndwi_list, axis=0)
    y_all = np.stack(y_list, axis=0)

    if arch_name == "resnet34_unetpp":
        import segmentation_models_pytorch as smp  # type: ignore

        model: Any = smp.UnetPlusPlus(
            encoder_name="resnet34", encoder_weights=None, in_channels=in_ch, classes=num_classes
        )
    else:
        model = HimalayanUNet(
            in_channels=in_ch, num_classes=num_classes, base_filters=base_filters, dropout=dropout
        )
    model.load_state_dict(ckpt["state_dict"])
    model.eval()

    preds_list: list[np.ndarray] = []
    with torch.no_grad():
        for i in range(0, len(x_all), batch_size):
            xb = torch.from_numpy(x_all[i : i + batch_size])
            probs = F.softmax(model(xb), dim=1)[:, 1]
            if use_tta:
                p_h = torch.flip(F.softmax(model(torch.flip(xb, [3])), dim=1)[:, 1], [2])
                p_v = torch.flip(F.softmax(model(torch.flip(xb, [2])), dim=1)[:, 1], [1])
                p_r = torch.rot90(F.softmax(model(torch.rot90(xb, 1, [2, 3])), dim=1)[:, 1], 3, [1, 2])
                probs = 0.25 * (probs + p_h + p_v + p_r)
            preds_list.append((probs.numpy() >= thr).astype(np.int64))

    unet_preds = np.concatenate(preds_list, axis=0)
    ndwi_preds = predict_ndwi_physics_baseline(x7_all)

    return {
        "parquet": str(parquet_path),
        "checkpoint": str(checkpoint_path),
        "architecture": arch_name,
        "n_chips": int(len(x_all)),
        "in_channels": in_ch,
        "threshold": thr,
        "unet_metrics": compute_binary_water_metrics(unet_preds, y_all),
        "ndwi_baseline": compute_binary_water_metrics(ndwi_preds, y_all),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate real-Sentinel-2/S1 U-Net checkpoint on CryoSentinel Parquet.")
    parser.add_argument("--checkpoint", type=Path, required=True, help="Path to trained PyTorch `.pt` checkpoint.")
    parser.add_argument("--parquet", type=Path, required=True, help="Path to real CryoSentinel `.parquet` shard.")
    parser.add_argument("--threshold", type=float, default=None, help="Optional probability threshold override.")
    parser.add_argument("--tta", action="store_true", help="Enable 4x geometric Test-Time Augmentation.")
    args = parser.parse_args()

    res = evaluate_checkpoint_on_parquet(args.checkpoint, args.parquet, threshold=args.threshold, use_tta=args.tta)
    print("=== REAL SENTINEL-2/S1 GLACIAL LAKE EVALUATION ===")
    print(f"Shard      : {res['parquet']} ({res['n_chips']} chips)")
    print(f"Checkpoint : {res['checkpoint']} ({res['architecture']}, {res['in_channels']} ch, thr={res['threshold']})")
    print(f"NDWI Base  : {res['ndwi_baseline']}")
    print(f"U-Net Pred : {res['unet_metrics']}")


if __name__ == "__main__":
    main()
