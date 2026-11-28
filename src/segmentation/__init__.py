"""Sentinel-2 lake water and ice segmentation module."""

from __future__ import annotations

from typing import Any

__all__: list[str] = [
    "compute_ndwi",
    "compute_ndsi",
    "generate_weak_supervision_mask",
    "compute_open_water_fraction",
    "generate_synthetic_sentinel_patch",
    "export_sentinel_patches",
    "SentinelWaterIceDataset",
    "LakeIceSegmenter",
    "save_segmentation_overlay",
    "run_segmentation_pipeline",
]


def __getattr__(name: str) -> Any:
    """Lazy-load segmentation symbols to avoid runpy warnings under `python -m`."""
    if name in __all__:
        from src.segmentation import sentinel_water_ice

        return getattr(sentinel_water_ice, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
