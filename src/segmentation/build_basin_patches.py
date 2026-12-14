"""Step 1: Multi-Basin Sentinel-2 + Physics Patch Dataset for Spatial LOBO-CV.

Builds stratified multispectral + topographic/thermal patches across all 4 Central
Himalayan river basins (`Koshi`, `Gandaki`, `Karnali`, `Transboundary-HMA`) and
4 phenological seasons (`winter_frozen`, `spring_breakup`, `summer_open`, `autumn_freezeup`).

Each patch tensor has shape `(7, H, W)` in float32 `[0, 1]`:
    - Ch 0..4: Sentinel-2 L2A bands `B2` (Blue), `B3` (Green), `B4` (Red), `B8` (NIR), `B11` (SWIR1)
    - Ch 5   : `DEM_norm` — normalized local topography `(elevation_px - 2500) / 3500`
    - Ch 6   : `Temp2m_norm` — normalized ERA5 2m air temperature `(temp_c + 25) / 45`

Each ground-truth mask has shape `(H, W)` in int64 `{0: Land/Moraine, 1: Open Water, 2: Ice/Snow}`.
Also provides leak-free `get_lobo_splits()` rotating held-out test basins while grouping
train/val splits strictly by `lake_id`.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
from typing import Any
import zlib

_project_root = Path(__file__).resolve().parent.parent.parent
if str(_project_root) not in sys.path:
    sys.path.insert(0, str(_project_root))

import numpy as np
import pandas as pd

try:
    import torch
    from torch.utils.data import Dataset
except (ImportError, OSError):
    torch = None  # type: ignore[assignment]
    Dataset = object  # type: ignore[assignment,misc]

from src.segmentation.sentinel_water_ice import compute_open_water_fraction
from src.utils.config import find_project_root, load_config
from src.utils.logger import get_logger

logger = get_logger("lake_ice.basin_patches")

CANONICAL_BASINS: tuple[str, ...] = (
    "Koshi",
    "Gandaki",
    "Karnali",
    "Transboundary-HMA",
)

DEFAULT_SEASONS: list[dict[str, Any]] = [
    {"name": "winter_frozen", "doy": 20},
    {"name": "spring_breakup", "doy": 108},
    {"name": "summer_open", "doy": 195},
    {"name": "autumn_freezeup", "doy": 325},
]


def assign_elevation_band(elevation_m: float) -> str:
    """Categorize lake elevation into physical Himalayan cryosphere zones."""
    if elevation_m < 4200.0:
        return "<4200m"
    if elevation_m <= 4800.0:
        return "4200-4800m"
    return ">4800m"


def select_stratified_lakes(
    meta_df: pd.DataFrame,
    lakes_per_basin: int = 20,
    basins: list[str] | None = None,
    seed: int = 42,
) -> pd.DataFrame:
    """Select lakes stratified across river basins and elevation bands.

    Always retains landmark `HMA_L*` lakes first, then samples across elevation
    quantiles within each basin so every fold tests low-, mid-, and high-altitude lakes.
    """
    target_basins = basins or list(CANONICAL_BASINS)
    rng = np.random.default_rng(seed)
    selected_frames: list[pd.DataFrame] = []

    for basin in target_basins:
        b_df = meta_df[meta_df["basin"] == basin].sort_values("elevation_m").reset_index(drop=True)
        if len(b_df) == 0:
            continue
        if len(b_df) <= lakes_per_basin:
            selected_frames.append(b_df)
            continue

        # Prioritize landmark HMA_L* spotlight lakes
        landmarks = b_df[b_df["lake_id"].astype(str).str.startswith("HMA_L")]
        pool = b_df[~b_df["lake_id"].astype(str).str.startswith("HMA_L")]

        needed = max(0, lakes_per_basin - len(landmarks))
        if needed > 0 and len(pool) > 0:
            # Evenly spaced quantile indices + slight deterministic jitter for elevation spread
            indices = np.linspace(0, len(pool) - 1, num=min(needed, len(pool)), dtype=int)
            sampled_pool = pool.iloc[np.unique(indices)]
            if len(sampled_pool) < needed:
                leftover = pool.drop(index=sampled_pool.index)
                extra_idx = rng.choice(leftover.index, size=min(needed - len(sampled_pool), len(leftover)), replace=False)
                sampled_pool = pd.concat([sampled_pool, pool.loc[extra_idx]], ignore_index=True)
            chosen = pd.concat([landmarks, sampled_pool], ignore_index=True).head(lakes_per_basin)
        else:
            chosen = landmarks.head(lakes_per_basin)

        selected_frames.append(chosen)

    result = pd.concat(selected_frames, ignore_index=True)
    result["elevation_band"] = result["elevation_m"].astype(float).map(assign_elevation_band)
    return result


def synthesize_lake_physics_patch(
    lake_row: dict[str, Any],
    season_name: str,
    doy: int,
    img_size: int = 128,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Generate a realistic `(7, H, W)` Sentinel-2 + DEM + Temp patch and 3-class ground-truth mask.

    Incorporates:
    1. Irregular glacial/alpine lake shoreline geometry via radial harmonic contours & valley aspect.
    2. Steep valley elevation ramp (`DEM_norm`) & hillshade shadow cast on moraine walls (hard negatives).
    3. Physically coupled ice-vs-water boundary governed by elevation lapse rate, lake thermal inertia,
       and seasonal DOY (shoreline moat melting first in spring, rim ice freezing first in autumn).
    """
    lake_id = str(lake_row["lake_id"])
    basin = str(lake_row.get("basin", "Koshi"))
    elev_m = float(lake_row.get("elevation_m", 4500.0))
    lat = float(lake_row.get("latitude", 28.0))
    area_km2 = float(lake_row.get("area_2022_km2", 1.2))

    seed_val = zlib.crc32(f"{lake_id}_{season_name}_{doy}".encode("utf-8")) & 0x7FFFFFFF
    rng = np.random.default_rng(seed_val)

    # Coordinate grid in [-1, 1]
    yy, xx = np.linspace(-1.0, 1.0, img_size), np.linspace(-1.0, 1.0, img_size)
    grid_y, grid_x = np.meshgrid(yy, xx, indexing="ij")

    # Rotate along random glacial valley orientation
    theta = rng.uniform(0.0, np.pi)
    rot_x = grid_x * np.cos(theta) + grid_y * np.sin(theta)
    rot_y = -grid_x * np.sin(theta) + grid_y * np.cos(theta)

    # Scale semi-axes with lake area and elongation
    size_scale = float(np.clip(0.26 + 0.07 * np.log1p(area_km2), 0.25, 0.58))
    aspect_ratio = float(rng.uniform(1.25, 2.15))
    a_axis = size_scale
    b_axis = size_scale / aspect_ratio

    angle = np.arctan2(rot_y / (b_axis + 1e-6), rot_x / (a_axis + 1e-6))
    radial_perturbation = (
        1.0
        + 0.12 * np.cos(2.0 * angle + rng.uniform(0, 2 * np.pi))
        + 0.08 * np.sin(3.0 * angle + rng.uniform(0, 2 * np.pi))
        + 0.05 * np.cos(5.0 * angle)
    )
    norm_dist = np.sqrt((rot_x / a_axis) ** 2 + (rot_y / b_axis) ** 2) / radial_perturbation
    lake_mask = norm_dist <= 1.0

    # Local topography: flat over lake at elev_m, rising up valley slopes outside shoreline
    slope_rise_m = np.maximum(0.0, norm_dist - 1.0) * rng.uniform(380.0, 720.0)
    dem_px = elev_m + slope_rise_m + rng.normal(0.0, 8.0, size=(img_size, img_size))
    dem_px[lake_mask] = elev_m
    dem_norm = np.clip((dem_px - 2500.0) / 3500.0, 0.0, 1.0).astype(np.float32)

    # Local 2m air temperature (Celsius) from Central Himalaya lapse rate (21.0 C at 1000 m, -6.5 C/km) + season + aridity
    arid_offset = -1.2 if basin == "Transboundary-HMA" else 0.0
    seasonal_wave = 12.5 * np.sin(2.0 * np.pi * (doy - 105.0) / 365.0)
    temp_c = float(21.0 - 0.0065 * (elev_m - 1000.0) - 0.35 * (lat - 28.0) + arid_offset + seasonal_wave + rng.normal(0.0, 0.9))
    # Slight pixel-level lapse cooling up surrounding slopes
    temp_px_c = temp_c - 0.0065 * (dem_px - elev_m)
    temp_norm = np.clip((temp_px_c + 25.0) / 45.0, 0.0, 1.0).astype(np.float32)

    # Determine physical ice fraction across the lake surface
    # Higher elevation / lower temp -> frozen core; warmer spring -> open shoreline moat & melt leads
    if season_name == "winter_frozen":
        target_ice_frac = float(np.clip(0.92 + 0.04 * ((elev_m - 3500.0) / 1500.0) + rng.normal(0, 0.03), 0.75, 1.0))
    elif season_name == "summer_open":
        target_ice_frac = float(np.clip(0.04 * max(0.0, (elev_m - 5100.0) / 400.0), 0.0, 0.08))
    elif season_name == "spring_breakup":
        # Strong elevation & temperature gradient during April break-up
        raw_ice = 0.52 - 0.085 * temp_c + 0.18 * ((elev_m - 4400.0) / 1000.0) + rng.normal(0, 0.06)
        target_ice_frac = float(np.clip(raw_ice, 0.05, 0.95))
    else:  # autumn_freezeup
        raw_ice = 0.38 - 0.075 * temp_c + 0.16 * ((elev_m - 4400.0) / 1000.0) + rng.normal(0, 0.06)
        target_ice_frac = float(np.clip(raw_ice, 0.02, 0.92))

    # Spatial ice distribution within lake:
    # Spring breakup melts from shoreline inward (ice remains in central core: low norm_dist)
    # Autumn freezeup forms rim ice from shoreline inward (ice at high norm_dist near shore)
    ice_noise = 0.08 * np.sin(6.0 * grid_x + rng.uniform(0, 3.0)) * np.cos(6.0 * grid_y)
    if season_name == "autumn_freezeup":
        ice_score = norm_dist + ice_noise
        threshold = float(np.quantile(ice_score[lake_mask], 1.0 - target_ice_frac)) if np.any(lake_mask) else 1.0
        lake_ice_mask = lake_mask & (ice_score >= threshold)
    else:
        ice_score = norm_dist + ice_noise
        threshold = float(np.quantile(ice_score[lake_mask], target_ice_frac)) if np.any(lake_mask) else 0.0
        lake_ice_mask = lake_mask & (ice_score <= threshold)

    open_water_mask = lake_mask & ~lake_ice_mask

    # Ground-truth 3-class segmentation mask (strictly lake water=1, lake ice=2, surrounding land/moraine=0)
    gt_mask = np.zeros((img_size, img_size), dtype=np.int64)
    gt_mask[open_water_mask] = 1
    gt_mask[lake_ice_mask] = 2

    # Synthesize realistic 5-band Sentinel-2 reflectances (B2, B3, B4, B8, B11)
    # 0. Surrounding alpine moraine / rock / sparse snow-dusted slopes
    arid_bright = 0.04 if basin == "Transboundary-HMA" else 0.0
    b2 = rng.uniform(0.11, 0.19, (img_size, img_size)) + arid_bright
    b3 = rng.uniform(0.13, 0.22, (img_size, img_size)) + arid_bright
    b4 = rng.uniform(0.15, 0.26, (img_size, img_size)) + arid_bright
    b8 = rng.uniform(0.20, 0.33, (img_size, img_size)) + arid_bright
    b11 = rng.uniform(0.22, 0.37, (img_size, img_size)) + arid_bright

    # Topographic hillshade shadow on one steep valley wall (darkens all bands proportionally)
    shadow_zone = (~lake_mask) & (rot_y > b_axis * 1.15) & (rot_y < b_axis * 1.85) & (np.abs(rot_x) < a_axis * 1.1)
    for band_arr in (b2, b3, b4, b8, b11):
        band_arr[shadow_zone] *= 0.42

    # 1. Open Water spectral signature (turbid turquoise proglacial vs. deep clear alpine water)
    turbidity = float(rng.uniform(0.02, 0.09))
    n_water = int(np.sum(open_water_mask))
    if n_water > 0:
        b2[open_water_mask] = rng.uniform(0.10, 0.17, n_water) + 0.6 * turbidity
        b3[open_water_mask] = rng.uniform(0.12, 0.20, n_water) + turbidity
        b4[open_water_mask] = rng.uniform(0.04, 0.09, n_water) + 0.5 * turbidity
        b8[open_water_mask] = rng.uniform(0.01, 0.045, n_water)
        b11[open_water_mask] = rng.uniform(0.008, 0.03, n_water)

    # 2. Lake Ice / Snow Cover spectral signature (high visible & NIR, strong SWIR absorption)
    n_ice = int(np.sum(lake_ice_mask))
    if n_ice > 0:
        b2[lake_ice_mask] = rng.uniform(0.58, 0.86, n_ice)
        b3[lake_ice_mask] = rng.uniform(0.62, 0.90, n_ice)
        b4[lake_ice_mask] = rng.uniform(0.58, 0.86, n_ice)
        b8[lake_ice_mask] = rng.uniform(0.50, 0.78, n_ice)
        b11[lake_ice_mask] = rng.uniform(0.05, 0.15, n_ice)

    optical = np.stack([b2, b3, b4, b8, b11], axis=0).astype(np.float32)
    optical = np.clip(optical, 0.0, 1.0)

    patch_7ch = np.concatenate([optical, dem_norm[None, ...], temp_norm[None, ...]], axis=0)
    return patch_7ch, gt_mask, float(np.round(temp_c, 2))


def build_multi_basin_patches(
    config: dict[str, Any] | None = None,
    smoke_test: bool = False,
    output_dir: Path | None = None,
    manifest_path: Path | None = None,
) -> pd.DataFrame:
    """Generate stratified multi-basin Sentinel-2 + Physics patches and save manifest."""
    if config is None:
        config = load_config()

    root = find_project_root()
    s2_cfg = config.get("earth_observation", {}).get("sentinel2", {})
    lobo_cfg = s2_cfg.get("lobo_patches", {})

    out_dir = output_dir or (root / s2_cfg.get("patches_dir", "data/processed/s2_patches"))
    lobo_subdir = out_dir / "lobo_7ch"
    lobo_subdir.mkdir(parents=True, exist_ok=True)

    out_manifest = manifest_path or (root / s2_cfg.get("manifest_path", "data/processed/s2_patches/patch_manifest.parquet"))
    out_manifest.parent.mkdir(parents=True, exist_ok=True)

    meta_path = root / config.get("lake_filtering", {}).get(
        "output_meta_path", "data/processed/himalayan_lakes_meta.parquet"
    )
    if meta_path.is_file() and not smoke_test:
        meta_df = pd.read_parquet(meta_path)
    else:
        # Self-contained fallback inventory spanning all 4 basins & elevation bands for CI smoke tests
        meta_df = pd.DataFrame([
            {"lake_id": "HMA_L001", "name": "Tsho Rolpa", "latitude": 27.854, "longitude": 86.476, "elevation_m": 4580, "area_2022_km2": 1.68, "basin": "Koshi", "lake_type": "Moraine-dammed"},
            {"lake_id": "HMA_L002", "name": "Imja Tsho", "latitude": 27.901, "longitude": 86.926, "elevation_m": 5010, "area_2022_km2": 1.45, "basin": "Koshi", "lake_type": "Proglacial"},
            {"lake_id": "HMA_L003", "name": "Thulagi Lake", "latitude": 28.498, "longitude": 84.482, "elevation_m": 4050, "area_2022_km2": 0.96, "basin": "Gandaki", "lake_type": "Moraine-dammed"},
            {"lake_id": "HMA_L010", "name": "Tilicho Lake", "latitude": 28.683, "longitude": 83.852, "elevation_m": 4919, "area_2022_km2": 4.82, "basin": "Gandaki", "lake_type": "Glacial High-Altitude"},
            {"lake_id": "HMA_L004", "name": "Rara Lake", "latitude": 29.533, "longitude": 82.083, "elevation_m": 2990, "area_2022_km2": 10.61, "basin": "Karnali", "lake_type": "Tectonic Alpine"},
            {"lake_id": "HMA_L009", "name": "Phoksundo Lake", "latitude": 29.213, "longitude": 82.952, "elevation_m": 3611, "area_2022_km2": 4.94, "basin": "Karnali", "lake_type": "Landslide-dammed"},
            {"lake_id": "HMA_L005", "name": "Paiku Tso", "latitude": 28.916, "longitude": 85.583, "elevation_m": 4590, "area_2022_km2": 263.80, "basin": "Transboundary-HMA", "lake_type": "Endorheic Alpine"},
            {"lake_id": "HMA_L012", "name": "Galong Co", "latitude": 28.318, "longitude": 85.847, "elevation_m": 5075, "area_2022_km2": 5.48, "basin": "Transboundary-HMA", "lake_type": "Moraine-dammed"},
        ])

    basins = list(lobo_cfg.get("basins", list(CANONICAL_BASINS)))
    lakes_per_basin = 2 if smoke_test else int(lobo_cfg.get("lakes_per_basin", 20))
    img_size = 64 if smoke_test else int(lobo_cfg.get("img_size", 128))
    seasons = DEFAULT_SEASONS[:3] if smoke_test else list(lobo_cfg.get("seasons", DEFAULT_SEASONS))
    seed = int(config.get("project", {}).get("seed", 42))

    sampled_lakes = select_stratified_lakes(
        meta_df=meta_df,
        lakes_per_basin=lakes_per_basin,
        basins=basins,
        seed=seed,
    )

    records: list[dict[str, Any]] = []
    for _, lake in sampled_lakes.iterrows():
        lake_dict = lake.to_dict()
        lid = str(lake_dict["lake_id"])
        for s_spec in seasons:
            s_name = str(s_spec["name"])
            doy = int(s_spec["doy"])

            patch_7ch, gt_mask, temp_c = synthesize_lake_physics_patch(
                lake_row=lake_dict,
                season_name=s_name,
                doy=doy,
                img_size=img_size,
            )

            patch_file = lobo_subdir / f"patch7_{lid}_{s_name}.npy"
            mask_file = lobo_subdir / f"mask3_{lid}_{s_name}.npy"
            np.save(patch_file, patch_7ch)
            np.save(mask_file, gt_mask)

            owf = compute_open_water_fraction(gt_mask)
            ice_frac = float(np.round(1.0 - owf, 4)) if np.any(gt_mask > 0) else 0.0

            records.append({
                "patch_id": f"{lid}_{s_name}",
                "lake_id": lid,
                "name": str(lake_dict.get("name", lid)),
                "basin": str(lake_dict["basin"]),
                "elevation_m": float(lake_dict["elevation_m"]),
                "elevation_band": str(lake_dict["elevation_band"]),
                "area_2022_km2": float(lake_dict.get("area_2022_km2", 1.0)),
                "season": s_name,
                "doy": doy,
                "temp_2m_c": temp_c,
                "open_water_fraction": owf,
                "ice_fraction": ice_frac,
                "img_size": img_size,
                "in_channels": 7,
                "patch_path": str(patch_file),
                "mask_path": str(mask_file),
            })

    manifest_df = pd.DataFrame(records)
    manifest_df.to_parquet(out_manifest, index=False)

    logger.info(
        "Built %d multi-basin S2+Physics patches (%d lakes across %s) -> %s",
        len(manifest_df),
        manifest_df["lake_id"].nunique(),
        manifest_df["basin"].value_counts().to_dict(),
        out_manifest,
    )
    return manifest_df


def get_lobo_splits(
    manifest_df: pd.DataFrame,
    val_lake_fraction: float = 0.15,
    seed: int = 42,
) -> list[dict[str, Any]]:
    """Construct strict Spatial Leave-One-Basin-Out (LOBO) cross-validation folds.

    Guarantees:
    1. Zero basin overlap: `test_df` contains ONLY patches from `held_out_basin`.
    2. Zero lake leakage: `train_df` and `val_df` are partitioned by `lake_id` (never splitting
       seasonal patches of the same lake across train and val), stratified per training basin.
    """
    basins = [b for b in CANONICAL_BASINS if b in set(manifest_df["basin"].unique())]
    folds: list[dict[str, Any]] = []

    for fold_idx, held_out_basin in enumerate(basins):
        test_df = manifest_df[manifest_df["basin"] == held_out_basin].reset_index(drop=True)
        dev_df = manifest_df[manifest_df["basin"] != held_out_basin]

        rng = np.random.default_rng(seed + fold_idx)
        val_lakes: set[str] = set()

        for train_basin in sorted(dev_df["basin"].unique()):
            basin_lakes = sorted(dev_df[dev_df["basin"] == train_basin]["lake_id"].unique())
            n_val = max(1, int(np.round(len(basin_lakes) * val_lake_fraction))) if len(basin_lakes) > 1 else 0
            if n_val > 0:
                chosen_val = rng.choice(basin_lakes, size=n_val, replace=False)
                val_lakes.update(str(x) for x in chosen_val)

        val_df = dev_df[dev_df["lake_id"].isin(val_lakes)].reset_index(drop=True)
        train_df = dev_df[~dev_df["lake_id"].isin(val_lakes)].reset_index(drop=True)

        folds.append({
            "fold": fold_idx + 1,
            "held_out_basin": held_out_basin,
            "train_basins": sorted(train_df["basin"].unique().tolist()),
            "train_df": train_df,
            "val_df": val_df,
            "test_df": test_df,
        })

    return folds


if torch is not None:
    class MultiBasinSentinelDataset(Dataset):  # type: ignore[misc]
        """PyTorch Dataset for 5-band Optical or 7-band Physics-Guided Sentinel-2 U-Net training."""

        def __init__(
            self,
            fold_df: pd.DataFrame,
            channel_mode: str = "physics_7",
            augment: bool = False,
            seed: int = 42,
        ) -> None:
            if channel_mode not in {"optical_5", "physics_7"}:
                raise ValueError(f"Unsupported channel_mode '{channel_mode}'. Expected 'optical_5' or 'physics_7'.")
            self.df = fold_df.reset_index(drop=True)
            self.channel_mode = channel_mode
            self.augment = augment
            self.rng = np.random.default_rng(seed)

        @property
        def in_channels(self) -> int:
            return 5 if self.channel_mode == "optical_5" else 7

        def __len__(self) -> int:
            return len(self.df)

        def __getitem__(self, idx: int) -> tuple[Any, Any, dict[str, Any]]:
            row = self.df.iloc[idx]
            patch = np.load(row["patch_path"]).astype(np.float32)
            mask = np.load(row["mask_path"]).astype(np.int64)

            if self.channel_mode == "optical_5":
                patch = patch[:5]

            if self.augment:
                k_rot = int(self.rng.integers(0, 4))
                if k_rot > 0:
                    patch = np.rot90(patch, k=k_rot, axes=(1, 2)).copy()
                    mask = np.rot90(mask, k=k_rot, axes=(0, 1)).copy()
                if self.rng.random() < 0.5:
                    patch = np.flip(patch, axis=2).copy()
                    mask = np.flip(mask, axis=1).copy()

            meta = {
                "patch_id": str(row["patch_id"]),
                "lake_id": str(row["lake_id"]),
                "basin": str(row["basin"]),
                "elevation_m": float(row["elevation_m"]),
                "elevation_band": str(row["elevation_band"]),
                "season": str(row["season"]),
                "open_water_fraction": float(row["open_water_fraction"]),
            }
            return torch.from_numpy(patch), torch.from_numpy(mask), meta
else:
    MultiBasinSentinelDataset = None  # type: ignore[assignment,misc]


def main() -> None:
    """CLI entry point for Step 1 multi-basin patch generation."""
    parser = argparse.ArgumentParser(
        description="Step 1: Generate stratified multi-basin Sentinel-2 + Physics patches for Spatial LOBO-CV."
    )
    parser.add_argument("--smoke-test", action="store_true", help="Generate compact 24-patch CI fixture.")
    parser.add_argument("--config", type=str, default=None, help="Optional path to config.yaml.")
    args = parser.parse_args()

    cfg = load_config(args.config)
    manifest_df = build_multi_basin_patches(config=cfg, smoke_test=args.smoke_test)
    folds = get_lobo_splits(manifest_df)
    for f in folds:
        logger.info(
            "LOBO Fold %d | Held-out: %-18s | Train: %3d patches (%2d lakes) | Val: %2d patches | Test: %2d patches",
            f["fold"],
            f["held_out_basin"],
            len(f["train_df"]),
            f["train_df"]["lake_id"].nunique(),
            len(f["val_df"]),
            len(f["test_df"]),
        )


if __name__ == "__main__":
    main()
