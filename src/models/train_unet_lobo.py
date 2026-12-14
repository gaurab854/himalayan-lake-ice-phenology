"""Step 3: Spatial Leave-One-Basin-Out Cross-Validation (LOBO-CV) Trainer for U-Net.

Rotates across all 4 Himalayan river basins (`Koshi`, `Gandaki`, `Karnali`, `Transboundary-HMA`):
    - Trains Encoder-Decoder U-Net on 3 seen basins (with lake-grouped validation early stopping)
    - Tests pixel segmentation (`mIoU`, `Water Dice`, `Ice Dice`) and lake-level
      `Open Water Fraction MAE` on the completely unseen held-out river basin
    - Evaluates generalization across unseen Himalayan elevation bands (`<4200m`, `4200-4800m`, `>4800m`)
    - Supports ablation between `physics_7` (S2 + DEM + ERA5 Temp) and `optical_5` (S2 bands only)
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
from typing import Any

_project_root = Path(__file__).resolve().parent.parent.parent
if str(_project_root) not in sys.path:
    sys.path.insert(0, str(_project_root))

import matplotlib

matplotlib.use("Agg")
from matplotlib.colors import ListedColormap
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

try:
    import torch
    from torch.utils.data import DataLoader
except (ImportError, OSError):
    torch = None  # type: ignore[assignment]
    DataLoader = None  # type: ignore[assignment]

from src.models.unet import (
    TORCH_AVAILABLE,
    MultiClassDiceFocalLoss,
    UNetModelAdapter,
    build_pytorch_unet,
    compute_segmentation_metrics,
)
from src.segmentation.build_basin_patches import (
    MultiBasinSentinelDataset,
    build_multi_basin_patches,
    get_lobo_splits,
)
from src.segmentation.sentinel_water_ice import compute_open_water_fraction
from src.utils.config import find_project_root, load_config
from src.utils.logger import get_logger

logger = get_logger("lake_ice.train_unet_lobo")


def _load_arrays_from_fold_df(
    fold_df: pd.DataFrame,
    channel_mode: str = "physics_7",
) -> tuple[np.ndarray, np.ndarray]:
    """Load stacked `(N, C, H, W)` patches and `(N, H, W)` masks for a fold split."""
    in_ch = 5 if channel_mode == "optical_5" else 7
    patches = [np.load(p).astype(np.float32)[:in_ch] for p in fold_df["patch_path"]]
    masks = [np.load(m).astype(np.int64) for m in fold_df["mask_path"]]
    return np.stack(patches, axis=0), np.stack(masks, axis=0)


def _train_pytorch_fold(
    fold_spec: dict[str, Any],
    channel_mode: str,
    config: dict[str, Any],
    epochs: int,
    batch_size: int,
    lr: float,
    patience: int,
    seed: int,
) -> tuple[Any, str, list[dict[str, float]], np.ndarray, np.ndarray]:
    """Train native PyTorch U-Net on GPU/CPU with DataLoader augmentations & CosineAnnealingLR."""
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    in_channels = 5 if channel_mode == "optical_5" else 7

    train_ds = MultiBasinSentinelDataset(fold_spec["train_df"], channel_mode=channel_mode, augment=True, seed=seed)
    val_ds = MultiBasinSentinelDataset(fold_spec["val_df"], channel_mode=channel_mode, augment=False, seed=seed)
    test_ds = MultiBasinSentinelDataset(fold_spec["test_df"], channel_mode=channel_mode, augment=False, seed=seed)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, drop_last=False)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False)

    model = build_pytorch_unet(config=config, in_channels=in_channels, num_classes=3).to(device)
    seg_cfg = config.get("models", {}).get("segmentation", {})
    loss_cfg = seg_cfg.get("loss", {}) if isinstance(seg_cfg.get("loss"), dict) else {}

    criterion = MultiClassDiceFocalLoss(
        dice_weight=float(loss_cfg.get("dice_weight", 0.6)),
        focal_weight=float(loss_cfg.get("focal_weight", 0.4)),
        focal_gamma=float(loss_cfg.get("focal_gamma", 2.0)),
        class_weights=tuple(loss_cfg.get("class_weights", [0.4, 1.3, 1.3])),
    ).to(device)

    weight_decay = float(seg_cfg.get("optimizer", {}).get("weight_decay", 1e-4))
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs), eta_min=lr * 0.05)

    best_val_miou = -1.0
    best_state: dict[str, Any] | None = None
    epochs_no_improve = 0
    history: list[dict[str, float]] = []

    for epoch in range(1, epochs + 1):
        model.train()
        batch_losses: list[float] = []
        for xb, yb, _ in train_loader:
            xb = xb.to(device)
            yb = yb.to(device)
            optimizer.zero_grad()
            logits = model(xb)
            loss = criterion(logits, yb)
            loss.backward()
            optimizer.step()
            batch_losses.append(float(loss.item()))

        scheduler.step()

        # Validation evaluation on held-out lakes within training basins
        model.eval()
        val_preds_list, val_trues_list = [], []
        with torch.no_grad():
            for xb, yb, _ in val_loader:
                preds = torch.argmax(model(xb.to(device)), dim=1).cpu().numpy()
                val_preds_list.append(preds)
                val_trues_list.append(yb.numpy())

        if val_preds_list:
            val_metrics = compute_segmentation_metrics(
                np.concatenate(val_preds_list, axis=0),
                np.concatenate(val_trues_list, axis=0),
            )
            val_miou = val_metrics["miou"]
        else:
            val_miou = 0.0

        history.append({
            "epoch": float(epoch),
            "train_loss": float(np.round(np.mean(batch_losses), 5)),
            "val_miou": val_miou,
            "lr": float(optimizer.param_groups[0]["lr"]),
        })

        if val_miou >= best_val_miou + 1e-4:
            best_val_miou = val_miou
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            epochs_no_improve = 0
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= patience:
                logger.info(
                    "Early stopping at epoch %d (best val mIoU=%.4f) for held-out %s",
                    epoch,
                    best_val_miou,
                    fold_spec["held_out_basin"],
                )
                break

    if best_state is not None:
        model.load_state_dict(best_state)

    # Inference on completely unseen held-out river basin
    model.eval()
    test_preds_list, test_trues_list = [], []
    with torch.no_grad():
        for xb, yb, _ in test_loader:
            preds = torch.argmax(model(xb.to(device)), dim=1).cpu().numpy()
            test_preds_list.append(preds)
            test_trues_list.append(yb.numpy())

    test_preds = np.concatenate(test_preds_list, axis=0)
    test_trues = np.concatenate(test_trues_list, axis=0)
    arch_name = str(seg_cfg.get("architecture", "HimalayanUNet"))
    return model, arch_name, history, test_preds, test_trues


def save_heldout_basin_gallery(
    test_df: pd.DataFrame,
    test_preds: np.ndarray,
    test_trues: np.ndarray,
    held_out_basin: str,
    out_png: Path,
) -> Path:
    """Save 4-column visual gallery of held-out valley predictions (`spring_breakup` spotlight)."""
    out_png.parent.mkdir(parents=True, exist_ok=True)
    spring_indices = np.where(test_df["season"].to_numpy() == "spring_breakup")[0]
    chosen_indices = spring_indices[:2] if len(spring_indices) >= 2 else np.arange(min(2, len(test_df)))

    n_rows = len(chosen_indices)
    cmap_seg = ListedColormap(["#4a3728", "#1f77b4", "#00ffff"])
    fig, axes = plt.subplots(n_rows, 4, figsize=(15, 3.8 * n_rows), squeeze=False)

    for row_i, idx in enumerate(chosen_indices):
        meta = test_df.iloc[idx]
        patch = np.load(meta["patch_path"]).astype(np.float32)
        rgb = np.stack([patch[2], patch[1], patch[0]], axis=-1)
        rgb = np.clip((rgb - rgb.min()) / (rgb.max() - rgb.min() + 1e-7), 0.0, 1.0)

        gt = test_trues[idx]
        pr = test_preds[idx]
        sample_m = compute_segmentation_metrics(pr, gt)
        owf_gt = compute_open_water_fraction(gt) * 100.0
        owf_pr = compute_open_water_fraction(pr) * 100.0

        axes[row_i, 0].imshow(rgb)
        axes[row_i, 0].set_title(f"{meta['name']} ({int(meta['elevation_m'])}m)\nSentinel-2 RGB")
        axes[row_i, 0].axis("off")

        if patch.shape[0] >= 7:
            axes[row_i, 1].imshow(patch[5], cmap="terrain")
            axes[row_i, 1].set_title(f"DEM + Temp ({meta['temp_2m_c']:.1f}°C)")
        else:
            axes[row_i, 1].imshow(patch[3], cmap="gray")
            axes[row_i, 1].set_title("NIR Band (B8)")
        axes[row_i, 1].axis("off")

        axes[row_i, 2].imshow(gt, cmap=cmap_seg, vmin=0, vmax=2)
        axes[row_i, 2].set_title(f"Ground Truth\n(OWF: {owf_gt:.1f}%)")
        axes[row_i, 2].axis("off")

        axes[row_i, 3].imshow(rgb)
        axes[row_i, 3].imshow(pr, cmap=cmap_seg, alpha=0.5, vmin=0, vmax=2)
        axes[row_i, 3].set_title(f"Unseen U-Net Pred\nmIoU={sample_m['miou']:.3f} | OWF={owf_pr:.1f}%")
        axes[row_i, 3].axis("off")

    plt.suptitle(
        f"Spatial LOBO-CV Held-Out Valley: {held_out_basin} (Zero Valley Patches Seen in Training)",
        fontsize=13,
        fontweight="bold",
        y=1.01,
    )
    plt.tight_layout()
    fig.savefig(out_png, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out_png


def run_unet_lobo_cv(
    config: dict[str, Any] | None = None,
    channel_modes: list[str] | None = None,
    smoke_test: bool = False,
    epochs_override: int | None = None,
    manifest_path: Path | None = None,
    models_dir: Path | None = None,
    results_dir: Path | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Run 4-Fold Spatial Leave-One-Basin-Out CV for U-Net across unseen valleys & elevations.

    Returns:
        Tuple of (`basin_metrics_df`, `elevation_metrics_df`).
    """
    if config is None:
        config = load_config()

    root = find_project_root()
    s2_cfg = config.get("earth_observation", {}).get("sentinel2", {})
    seg_cfg = config.get("models", {}).get("segmentation", {})
    train_cfg = seg_cfg.get("training", {})
    seed = int(config.get("project", {}).get("seed", 42))

    modes = channel_modes or [str(seg_cfg.get("channel_mode", "physics_7"))]
    epochs = epochs_override if epochs_override is not None else (12 if smoke_test else int(train_cfg.get("epochs", 35)))
    batch_size = 4 if smoke_test else int(train_cfg.get("batch_size", 16))
    lr = 3e-3 if smoke_test else float(seg_cfg.get("optimizer", {}).get("lr", 5e-4))
    patience = int(train_cfg.get("early_stopping_patience", 8))

    if smoke_test:
        # Compact U-Net width for fast CPU CI convergence without altering production config.yaml
        config = {
            **config,
            "models": {
                **config.get("models", {}),
                "segmentation": {**seg_cfg, "base_filters": 8, "dropout": 0.0},
            },
        }

    out_models_dir = models_dir or (root / "models/unet_lobo")
    out_results_dir = results_dir or (root / "results")
    out_models_dir.mkdir(parents=True, exist_ok=True)
    out_results_dir.mkdir(parents=True, exist_ok=True)

    m_path = manifest_path or (root / s2_cfg.get("manifest_path", "data/processed/s2_patches/patch_manifest.parquet"))
    if smoke_test or not m_path.is_file():
        manifest_df = build_multi_basin_patches(
            config=config,
            smoke_test=smoke_test,
            output_dir=m_path.parent,
            manifest_path=m_path,
        )
    else:
        manifest_df = pd.read_parquet(m_path)

    val_frac = float(s2_cfg.get("lobo_patches", {}).get("val_lake_fraction", 0.15))
    folds = get_lobo_splits(manifest_df, val_lake_fraction=val_frac, seed=seed)

    basin_rows: list[dict[str, Any]] = []
    elev_rows: list[dict[str, Any]] = []
    history_rows: list[dict[str, Any]] = []

    for mode in modes:
        in_channels = 5 if mode == "optical_5" else 7
        all_mode_preds: list[np.ndarray] = []
        all_mode_trues: list[np.ndarray] = []
        all_mode_test_dfs: list[pd.DataFrame] = []
        best_fold_miou = -1.0
        best_ckpt_path: Path | None = None

        logger.info("=== Running 4-Fold Spatial LOBO-CV | Mode: %s (%d channels) ===", mode, in_channels)

        for fold_spec in folds:
            fold_num = int(fold_spec["fold"])
            held_out = str(fold_spec["held_out_basin"])
            train_basins_str = " + ".join(fold_spec["train_basins"])
            test_df = fold_spec["test_df"]

            if TORCH_AVAILABLE:
                py_model, arch_name, hist, test_preds, test_trues = _train_pytorch_fold(
                    fold_spec=fold_spec,
                    channel_mode=mode,
                    config=config,
                    epochs=epochs,
                    batch_size=batch_size,
                    lr=lr,
                    patience=patience,
                    seed=seed + fold_num,
                )
                ckpt_file = out_models_dir / f"unet_{mode}_heldout_{held_out.lower().replace('-', '_')}.pt"
                torch.save(
                    {
                        "backend": "pytorch",
                        "architecture": arch_name,
                        "channel_mode": mode,
                        "in_channels": in_channels,
                        "num_classes": 3,
                        "held_out_basin": held_out,
                        "state_dict": py_model.state_dict(),
                    },
                    ckpt_file,
                )
            else:
                x_tr, y_tr = _load_arrays_from_fold_df(fold_spec["train_df"], channel_mode=mode)
                x_va, y_va = _load_arrays_from_fold_df(fold_spec["val_df"], channel_mode=mode)
                x_te, test_trues = _load_arrays_from_fold_df(test_df, channel_mode=mode)

                adapter = UNetModelAdapter(in_channels=in_channels, num_classes=3, config=config)
                hist = adapter.fit_arrays(x_tr, y_tr, val_patches=x_va, val_masks=y_va, epochs=epochs, batch_size=batch_size, lr=lr)
                test_preds = adapter.predict_mask(x_te, batch_size=batch_size)
                arch_name = "UNetSpatialPyramidFallback"
                ckpt_file = out_models_dir / f"unet_{mode}_heldout_{held_out.lower().replace('-', '_')}.ckpt"
                adapter.save(ckpt_file)

            for h_rec in hist:
                history_rows.append({"channel_mode": mode, "fold": fold_num, "held_out_basin": held_out, **h_rec})

            fold_metrics = compute_segmentation_metrics(test_preds, test_trues)
            logger.info(
                "[%s | Fold %d] Held-out %-18s | mIoU=%.4f | Water Dice=%.4f | Ice Dice=%.4f | OWF MAE=%.4f",
                mode,
                fold_num,
                held_out,
                fold_metrics["miou"],
                fold_metrics["dice_water"],
                fold_metrics["dice_ice"],
                fold_metrics["owf_mae"],
            )

            if fold_metrics["miou"] > best_fold_miou:
                best_fold_miou = fold_metrics["miou"]
                best_ckpt_path = ckpt_file

            if mode == modes[0]:
                gallery_path = out_results_dir / "segmentation" / f"lobo_heldout_{held_out.lower().replace('-', '_')}.png"
                save_heldout_basin_gallery(test_df, test_preds, test_trues, held_out, gallery_path)

            basin_rows.append({
                "channel_mode": mode,
                "architecture": arch_name,
                "fold": fold_num,
                "held_out_basin": held_out,
                "train_basins": train_basins_str,
                "n_test_lakes": int(test_df["lake_id"].nunique()),
                "n_test_patches": len(test_df),
                **fold_metrics,
            })

            all_mode_preds.append(test_preds)
            all_mode_trues.append(test_trues)
            all_mode_test_dfs.append(test_df)

        # Aggregate Mean & SD across the 4 Spatial LOBO folds for this channel mode
        mode_fold_df = pd.DataFrame([r for r in basin_rows if r["channel_mode"] == mode and isinstance(r["fold"], int)])
        metric_cols = [
            "pixel_accuracy", "iou_land", "dice_land", "iou_water", "dice_water",
            "iou_ice", "dice_ice", "miou", "mean_dice", "lake_water_ice_miou",
            "lake_water_ice_dice", "owf_mae",
        ]
        mean_summary = {c: float(np.round(mode_fold_df[c].mean(), 4)) for c in metric_cols}
        std_summary = {c: float(np.round(mode_fold_df[c].std(ddof=0), 4)) for c in metric_cols}

        basin_rows.append({
            "channel_mode": mode,
            "architecture": mode_fold_df["architecture"].iloc[0],
            "fold": "MEAN",
            "held_out_basin": "ALL_4_BASINS_MEAN",
            "train_basins": "Spatial LOBO-CV Rotation",
            "n_test_lakes": int(mode_fold_df["n_test_lakes"].sum()),
            "n_test_patches": int(mode_fold_df["n_test_patches"].sum()),
            **mean_summary,
        })
        basin_rows.append({
            "channel_mode": mode,
            "architecture": mode_fold_df["architecture"].iloc[0],
            "fold": "STD",
            "held_out_basin": "ALL_4_BASINS_STD",
            "train_basins": "Spatial LOBO-CV Rotation",
            "n_test_lakes": int(mode_fold_df["n_test_lakes"].sum()),
            "n_test_patches": int(mode_fold_df["n_test_patches"].sum()),
            **std_summary,
        })

        # Evaluate out-of-fold generalization grouped by Himalayan elevation zone
        oof_preds = np.concatenate(all_mode_preds, axis=0)
        oof_trues = np.concatenate(all_mode_trues, axis=0)
        oof_meta = pd.concat(all_mode_test_dfs, ignore_index=True)

        for elev_band in ["<4200m", "4200-4800m", ">4800m"]:
            e_mask = (oof_meta["elevation_band"] == elev_band).to_numpy()
            if not np.any(e_mask):
                continue
            e_metrics = compute_segmentation_metrics(oof_preds[e_mask], oof_trues[e_mask])
            elev_rows.append({
                "channel_mode": mode,
                "elevation_band": elev_band,
                "n_test_lakes": int(oof_meta.loc[e_mask, "lake_id"].nunique()),
                "n_test_patches": int(np.sum(e_mask)),
                **e_metrics,
            })

        # Copy best checkpoint to models/tuned/ for downstream inference
        if best_ckpt_path is not None and best_ckpt_path.is_file():
            tuned_dir = out_models_dir.parent / "tuned"
            tuned_dir.mkdir(parents=True, exist_ok=True)
            best_dest = tuned_dir / f"unet_best_{mode}{best_ckpt_path.suffix}"
            best_dest.write_bytes(best_ckpt_path.read_bytes())

    basin_metrics_df = pd.DataFrame(basin_rows)
    elev_metrics_df = pd.DataFrame(elev_rows)
    history_df = pd.DataFrame(history_rows)

    basin_csv = out_results_dir / "unet_lobo_metrics.csv"
    elev_csv = out_results_dir / "unet_elevation_metrics.csv"
    hist_csv = out_results_dir / "unet_training_history.csv"

    basin_metrics_df.to_csv(basin_csv, index=False)
    elev_metrics_df.to_csv(elev_csv, index=False)
    history_df.to_csv(hist_csv, index=False)

    logger.info("Saved LOBO basin metrics -> %s | elevation metrics -> %s", basin_csv, elev_csv)
    return basin_metrics_df, elev_metrics_df


def main() -> None:
    """CLI entry point for 4-Fold Spatial LOBO-CV U-Net training."""
    parser = argparse.ArgumentParser(
        description="Train U-Net (Encoder-Decoder CNN) with 4-Fold Spatial Leave-One-Basin-Out CV."
    )
    parser.add_argument(
        "--modes",
        nargs="+",
        default=["physics_7", "optical_5"],
        choices=["physics_7", "optical_5"],
        help="Channel modes to evaluate (ablation: 7-ch Physics-Guided vs. 5-ch Optical).",
    )
    parser.add_argument("--epochs", type=int, default=None, help="Optional epoch count override.")
    parser.add_argument("--smoke-test", action="store_true", help="Fast CI verification run.")
    parser.add_argument("--config", type=str, default=None, help="Path to custom config.yaml.")
    args = parser.parse_args()

    cfg = load_config(args.config)
    basin_df, elev_df = run_unet_lobo_cv(
        config=cfg,
        channel_modes=args.modes,
        smoke_test=args.smoke_test,
        epochs_override=args.epochs,
    )
    print("\n=== U-NET SPATIAL LEAVE-ONE-BASIN-OUT CV SUMMARY ===")
    print(basin_df[["channel_mode", "fold", "held_out_basin", "miou", "dice_water", "dice_ice", "owf_mae"]].to_string(index=False))
    print("\n=== ELEVATION-BAND GENERALIZATION SUMMARY ===")
    print(elev_df[["channel_mode", "elevation_band", "n_test_patches", "miou", "dice_water", "dice_ice", "owf_mae"]].to_string(index=False))


if __name__ == "__main__":
    main()
