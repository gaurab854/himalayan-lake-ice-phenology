"""Inference, counterfactual climate scenarios, and forecasting pipelines."""

from __future__ import annotations

from typing import Any

__all__ = [
    "doy_to_calendar_str",
    "build_perturbed_features",
    "predict_lake_scenario",
    "format_prediction_report",
]


def __getattr__(name: str) -> Any:
    if name in __all__:
        from src.inference import predict

        return getattr(predict, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
