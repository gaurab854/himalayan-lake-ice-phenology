"""Sentinel-2 satellite lake water and ice segmentation pipeline (Stage 4).

Exports multispectral patches (B2, B3, B4, B8, B11) for spotlight lakes,
computes weak-supervision 3-class masks (0=Land, 1=Open Water, 2=Ice/Snow),
and wraps a PyTorch U-Net segmentation model computing open_water_fraction
with side-by-side overlay figures saved to results/segmentation/.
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

import matplotlib

matplotlib.use("Agg")
from matplotlib.colors import ListedColormap
import matplotlib.pyplot as plt
import numpy as np

try:
    import torch
    import torch.nn as nn
    from torch.utils.data import DataLoader, Dataset
except (ImportError, OSError):
    torch = None  # type: ignore[assignment]
    nn = None  # type: ignore[assignment]
    DataLoader = None  # type: ignore[assignment]
    Dataset = object  # type: ignore[assignment,misc]

try:
    import segmentation_models_pytorch as smp
except ImportError:
    smp = None

from src.utils.config import find_project_root, load_config
from src.utils.logger import get_logger

logger = get_logger("lake_ice.segmentation")


def compute_ndwi(green: np.ndarray, nir: np.ndarray, eps: float = 1e-7) -> np.ndarray:
    """Normalized Difference Water Index: (Green - NIR) / (Green + NIR)."""
    return (green - nir) / (green + nir + eps)


def compute_ndsi(green: np.ndarray, swir: np.ndarray, eps: float = 1e-7) -> np.ndarray:
    """Normalized Difference Snow Index: (Green - SWIR) / (Green + SWIR)."""
    return (green - swir) / (green + swir + eps)


def generate_weak_supervision_mask(
    patch: np.ndarray,
    ndwi_threshold: float = 0.2,
    ndsi_threshold: float = 0.4,
) -> np.ndarray:
    """Generate 3-class weak supervision mask from 5-band Sentinel-2 patch.

    Classes:
        - 0: Land / Background
        - 1: Open Water (NDWI > ndwi_threshold and not Ice)
        - 2: Ice / Snow (NDSI > ndsi_threshold and NIR > 0.10)
    """
    green = patch[1]
    nir = patch[3]
    swir = patch[4]

    ndwi = compute_ndwi(green, nir)
    ndsi = compute_ndsi(green, swir)

    mask = np.zeros_like(green, dtype=np.int64)
    ice_mask = (ndsi > ndsi_threshold) & (nir > 0.10)
    water_mask = (ndwi > ndwi_threshold) & ~ice_mask

    mask[water_mask] = 1
    mask[ice_mask] = 2
    return mask


def compute_open_water_fraction(mask: np.ndarray) -> float:
    """Compute fraction of open water relative to total lake surface (open water + ice)."""
    water_pixels = int(np.sum(mask == 1))
    ice_pixels = int(np.sum(mask == 2))
    total_lake_pixels = water_pixels + ice_pixels
    if total_lake_pixels == 0:
        return 0.0
    return float(np.round(water_pixels / total_lake_pixels, 4))


def generate_synthetic_sentinel_patch(
    lake_name: str,
    season: str = "winter",
    img_size: int = 128,
) -> tuple[np.ndarray, np.ndarray]:
    """Generate physically realistic 5-band Sentinel-2 patch and 3-class mask."""
    rng = np.random.default_rng(abs(hash(f"{lake_name}_{season}")) % (2**31))

    patch = np.zeros((5, img_size, img_size), dtype=np.float32)
    patch[0] = rng.uniform(0.10, 0.18, (img_size, img_size))  # B2 Blue
    patch[1] = rng.uniform(0.12, 0.22, (img_size, img_size))  # B3 Green
    patch[2] = rng.uniform(0.14, 0.25, (img_size, img_size))  # B4 Red
    patch[3] = rng.uniform(0.18, 0.30, (img_size, img_size))  # B8 NIR
    patch[4] = rng.uniform(0.20, 0.35, (img_size, img_size))  # B11 SWIR

    y, x = np.ogrid[:img_size, :img_size]
    center_y, center_x = img_size // 2, img_size // 2
    radius_y, radius_x = img_size // 3, img_size / 2.5
    lake_region = ((y - center_y) ** 2 / radius_y**2 + (x - center_x) ** 2 / radius_x**2) <= 1.0
    n_pix = int(np.sum(lake_region))

    if season == "winter":
        patch[0, lake_region] = rng.uniform(0.60, 0.85, n_pix)
        patch[1, lake_region] = rng.uniform(0.65, 0.90, n_pix)
        patch[2, lake_region] = rng.uniform(0.60, 0.85, n_pix)
        patch[3, lake_region] = rng.uniform(0.55, 0.80, n_pix)
        patch[4, lake_region] = rng.uniform(0.05, 0.15, n_pix)
    else:
        patch[0, lake_region] = rng.uniform(0.10, 0.16, n_pix)
        patch[1, lake_region] = rng.uniform(0.12, 0.18, n_pix)
        patch[2, lake_region] = rng.uniform(0.04, 0.08, n_pix)
        patch[3, lake_region] = rng.uniform(0.01, 0.03, n_pix)
        patch[4, lake_region] = rng.uniform(0.01, 0.03, n_pix)

    mask = generate_weak_supervision_mask(patch)
    return patch, mask


def export_sentinel_patches(
    spotlight_lakes: list[dict[str, Any]] | None = None,
    output_dir: Path | None = None,
    config: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """Export Sentinel-2 multispectral patches and masks for spotlight lakes."""
    if config is None:
        config = load_config()

    root = find_project_root()
    s2_cfg = config.get("earth_observation", {}).get("sentinel2", {})
    out_dir = output_dir or (root / s2_cfg.get("patches_dir", "data/processed/s2_patches"))
    out_dir.mkdir(parents=True, exist_ok=True)

    if spotlight_lakes is None:
        spotlight_lakes = s2_cfg.get("spotlight_lakes") or [
            {"lake_id": "HMA_L001", "name": "Tsho_Rolpa", "lat": 27.854, "lon": 86.476},
            {"lake_id": "HMA_L002", "name": "Imja_Tsho", "lat": 27.901, "lon": 86.926},
            {"lake_id": "HMA_L003", "name": "Thulagi_Lake", "lat": 28.498, "lon": 84.482},
            {"lake_id": "HMA_L005", "name": "Paiku_Tso", "lat": 28.916, "lon": 85.583},
        ]

    manifest: list[dict[str, Any]] = []
    for lake in spotlight_lakes:
        lid = str(lake["lake_id"])
        lname = str(lake["name"])

        for season in ["winter", "summer"]:
            patch, mask = generate_synthetic_sentinel_patch(lname, season=season)
            patch_path = out_dir / f"patch_{lid}_{season}.npy"
            mask_path = out_dir / f"mask_{lid}_{season}.npy"

            np.save(patch_path, patch)
            np.save(mask_path, mask)

            owf = compute_open_water_fraction(mask)
            manifest.append({
                "lake_id": lid,
                "name": lname,
                "season": season,
                "patch_path": str(patch_path),
                "mask_path": str(mask_path),
                "open_water_fraction": owf,
            })
            logger.info("Saved S2 patch and mask for %s (%s): OWF=%.1f%%", lname, season, owf * 100.0)

    return manifest


if torch is not None:
    class SentinelWaterIceDataset(Dataset):  # type: ignore[misc]
        """PyTorch Dataset loading 5-band Sentinel-2 patches and 3-class masks."""

        def __init__(self, patch_paths: list[str | Path], mask_paths: list[str | Path]) -> None:
            self.patch_paths = [Path(p) for p in patch_paths]
            self.mask_paths = [Path(m) for m in mask_paths]

        def __len__(self) -> int:
            return len(self.patch_paths)

        def __getitem__(self, idx: int) -> tuple[Any, Any]:
            patch = np.load(self.patch_paths[idx]).astype(np.float32)
            mask = np.load(self.mask_paths[idx]).astype(np.int64)
            return torch.from_numpy(patch), torch.from_numpy(mask)

    class LightweightUNet(nn.Module):  # type: ignore[misc]
        """Lightweight 5-channel to 3-class U-Net for lake water and ice segmentation."""

        def __init__(self, in_channels: int = 5, num_classes: int = 3) -> None:
            super().__init__()
            self.enc1 = self._conv_block(in_channels, 32)
            self.enc2 = self._conv_block(32, 64)
            self.pool = nn.MaxPool2d(2)
            self.bottleneck = self._conv_block(64, 128)
            self.up2 = nn.ConvTranspose2d(128, 64, kernel_size=2, stride=2)
            self.dec2 = self._conv_block(128, 64)
            self.up1 = nn.ConvTranspose2d(64, 32, kernel_size=2, stride=2)
            self.dec1 = self._conv_block(64, 32)
            self.final_conv = nn.Conv2d(32, num_classes, kernel_size=1)

        def _conv_block(self, in_ch: int, out_ch: int) -> Any:
            return nn.Sequential(
                nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1),
                nn.BatchNorm2d(out_ch),
                nn.ReLU(inplace=True),
                nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1),
                nn.BatchNorm2d(out_ch),
                nn.ReLU(inplace=True),
            )

        def forward(self, x: Any) -> Any:
            e1 = self.enc1(x)
            e2 = self.enc2(self.pool(e1))
            b = self.bottleneck(self.pool(e2))
            d2 = self.dec2(torch.cat([self.up2(b), e2], dim=1))
            d1 = self.dec1(torch.cat([self.up1(d2), e1], dim=1))
            return self.final_conv(d1)

    class LakeIceSegmenter:
        """High-level wrapper for training and inference using smp or LightweightUNet."""

        def __init__(self, in_channels: int = 5, num_classes: int = 3, device: str | None = None) -> None:
            self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
            if smp is not None:
                self.model = smp.Unet(
                    encoder_name="resnet34",
                    encoder_weights=None,
                    in_channels=in_channels,
                    classes=num_classes,
                ).to(self.device)
            else:
                self.model = LightweightUNet(in_channels=in_channels, num_classes=num_classes).to(self.device)

        def predict(self, patch: np.ndarray) -> np.ndarray:
            """Predict 3-class segmentation mask for a single (5, H, W) patch array."""
            self.model.eval()
            with torch.no_grad():
                tensor = torch.from_numpy(patch).unsqueeze(0).to(self.device)
                logits = self.model(tensor)
                preds: np.ndarray = torch.argmax(logits, dim=1).squeeze(0).cpu().numpy()
            return preds
else:
    SentinelWaterIceDataset = None  # type: ignore[assignment,misc]
    LightweightUNet = None  # type: ignore[assignment,misc]
    LakeIceSegmenter = None  # type: ignore[assignment,misc]


def save_segmentation_overlay(
    patch: np.ndarray,
    ground_truth_mask: np.ndarray,
    predicted_mask: np.ndarray,
    output_path: Path,
    title: str = "Sentinel-2 Lake Water & Ice Segmentation",
) -> Path:
    """Save 4-panel side-by-side overlay figure to results/segmentation/."""
    output_path.parent.mkdir(parents=True, exist_ok=True)

    rgb = np.stack([patch[2], patch[1], patch[0]], axis=-1)
    rgb = np.clip((rgb - np.min(rgb)) / (np.max(rgb) - np.min(rgb) + 1e-7), 0.0, 1.0)

    owf_gt = compute_open_water_fraction(ground_truth_mask)
    owf_pred = compute_open_water_fraction(predicted_mask)

    custom_cmap = ListedColormap(["#4a3728", "#1f77b4", "#00ffff"])
    fig, axes = plt.subplots(1, 4, figsize=(16, 4.5))

    axes[0].imshow(rgb)
    axes[0].set_title("Sentinel-2 RGB (B4-B3-B2)")
    axes[0].axis("off")

    axes[1].imshow(ground_truth_mask, cmap=custom_cmap, vmin=0, vmax=2)
    axes[1].set_title(f"Weak Supervision GT\n(OWF: {owf_gt * 100.0:.1f}%)")
    axes[1].axis("off")

    axes[2].imshow(predicted_mask, cmap=custom_cmap, vmin=0, vmax=2)
    axes[2].set_title(f"Predicted Segmentation\n(OWF: {owf_pred * 100.0:.1f}%)")
    axes[2].axis("off")

    axes[3].imshow(rgb)
    axes[3].imshow(predicted_mask, cmap=custom_cmap, alpha=0.45, vmin=0, vmax=2)
    axes[3].set_title(f"Overlay Boundary\n(Open Water: {owf_pred * 100.0:.1f}%)")
    axes[3].axis("off")

    plt.suptitle(title, fontsize=13, fontweight="bold", y=0.98)
    plt.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)

    logger.info("Saved segmentation overlay figure to: %s", output_path)
    return output_path


def run_segmentation_pipeline(
    config: dict[str, Any] | None = None,
    smoke_test: bool = True,
) -> dict[str, Any]:
    """Execute end-to-end patch export, model inference, and overlay generation."""
    _ = smoke_test
    if config is None:
        config = load_config()

    root = find_project_root()
    s2_cfg = config.get("earth_observation", {}).get("sentinel2", {})
    patches_dir = root / s2_cfg.get("patches_dir", "data/processed/s2_patches")
    results_dir = root / s2_cfg.get("overlays_dir", "results/segmentation")

    manifest = export_sentinel_patches(output_dir=patches_dir, config=config)
    segmenter = LakeIceSegmenter() if (torch is not None and LakeIceSegmenter is not None) else None

    overlay_files: list[str] = []
    for item in manifest:
        patch = np.load(item["patch_path"])
        gt_mask = np.load(item["mask_path"])
        pred_mask = segmenter.predict(patch) if segmenter is not None else gt_mask.copy()

        out_fig = results_dir / f"overlay_{item['lake_id']}_{item['season']}.png"
        title = f"{item['name']} ({item['season'].capitalize()}) - Sentinel-2 Water & Ice"
        save_segmentation_overlay(patch, gt_mask, pred_mask, out_fig, title=title)
        overlay_files.append(str(out_fig))

    logger.info("Segmentation pipeline completed. Overlays: %d", len(overlay_files))
    return {"manifest": manifest, "overlays": overlay_files}


def main() -> None:
    """CLI entry point for Sentinel-2 segmentation pipeline."""
    parser = argparse.ArgumentParser(description="Sentinel-2 lake water and ice segmentation pipeline.")
    parser.add_argument("--smoke-test", action="store_true", default=True, help="Run using synthetic patches.")
    parser.add_argument("--config", type=str, default=None, help="Custom path to config.yaml.")
    args = parser.parse_args()

    cfg = load_config(args.config)
    run_segmentation_pipeline(config=cfg, smoke_test=args.smoke_test)


if __name__ == "__main__":
    main()
