"""Cryosphere feature engineering and panel construction."""

from __future__ import annotations

from typing import Any

__all__: list[str] = [
    "compute_degree_days",
    "compute_lagged_rolling_features",
    "compute_seasonal_anomalies",
    "build_feature_panels",
]


def __getattr__(name: str) -> Any:
    """Lazy-load feature builder functions to avoid runpy warnings under `python -m`."""
    if name in __all__:
        from src.features import build_features

        return getattr(build_features, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
