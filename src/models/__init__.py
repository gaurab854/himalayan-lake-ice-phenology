"""Lake ice segmentation (U-Net Encoder-Decoder CNN) and phenology model definitions."""

from __future__ import annotations

from typing import Any

__all__: list[str] = [
    "TORCH_AVAILABLE",
    "HimalayanUNet",
    "MultiClassDiceFocalLoss",
    "UNetModelAdapter",
    "build_pytorch_unet",
    "compute_segmentation_metrics",
    "dice_focal_loss_numpy",
    "run_unet_lobo_cv",
    "run_tabular_training",
    "decode_cryosentinel_chip",
    "decode_multimodal_13ch_chip",
    "compute_binary_water_metrics",
    "get_leave_one_region_out_splits",
    "evaluate_checkpoint_on_parquet",
]


def __getattr__(name: str) -> Any:
    """Lazy-load model symbols to avoid runpy warnings under `python -m`."""
    if name == "run_unet_lobo_cv":
        from src.models.train_unet_lobo import run_unet_lobo_cv

        return run_unet_lobo_cv
    if name == "run_tabular_training":
        from src.models.train_tabular import run_tabular_training

        return run_tabular_training
    if name in {
        "decode_cryosentinel_chip",
        "decode_multimodal_13ch_chip",
        "compute_binary_water_metrics",
        "get_leave_one_region_out_splits",
        "evaluate_checkpoint_on_parquet",
    }:
        from src.models import eval_real_s2

        return getattr(eval_real_s2, name)
    if name in __all__:
        from src.models import unet

        return getattr(unet, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
