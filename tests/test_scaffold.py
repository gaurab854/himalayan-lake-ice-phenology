"""Test module imports, logger configuration, and config.yaml validation."""

import importlib
import logging
from pathlib import Path

from src.utils.config import (
    get_bounding_box,
    get_river_basins,
    get_temporal_splits,
    load_config,
)
from src.utils.logger import setup_logger


def test_package_imports() -> None:
    """Verify that all core project modules can be cleanly imported."""
    modules = [
        "src",
        "src.pipeline",
        "src.data",
        "src.segmentation",
        "src.features",
        "src.models",
        "src.inference",
        "src.utils",
        "src.utils.logger",
        "src.utils.config",
    ]
    for module_name in modules:
        mod = importlib.import_module(module_name)
        assert mod is not None, f"Failed to import {module_name}"


def test_config_file_exists() -> None:
    """Ensure configs/config.yaml exists in the repository."""
    repo_root = Path(__file__).resolve().parent.parent
    config_path = repo_root / "configs" / "config.yaml"
    assert config_path.is_file(), f"Config file not found at {config_path}"


def test_config_spatial_bounding_box() -> None:
    """Verify Central Himalaya bounding box configuration."""
    config = load_config()
    bbox = get_bounding_box(config)

    assert "lat" in bbox and "lon" in bbox
    assert bbox["lat"] == [26.5, 31.5]
    assert bbox["lon"] == [80.0, 89.0]


def test_config_river_basins() -> None:
    """Verify river basins list includes Koshi, Gandaki, Karnali."""
    config = load_config()
    basins = get_river_basins(config)

    expected_basins = ["Koshi", "Gandaki", "Karnali"]
    for basin in expected_basins:
        assert basin in basins, f"Expected basin '{basin}' not in config"


def test_config_temporal_splits() -> None:
    """Verify temporal train, validation, and test splits."""
    config = load_config()
    splits = get_temporal_splits(config)

    assert "train" in splits
    assert splits["train"]["start_year"] == 2002
    assert splits["train"]["end_year"] == 2018

    assert "val" in splits
    assert splits["val"]["start_year"] == 2019
    assert splits["val"]["end_year"] == 2020

    assert "test" in splits
    assert splits["test"]["start_year"] == 2021
    assert splits["test"]["end_year"] == 2024


def test_config_era5_variables() -> None:
    """Verify ERA5-Land variables are defined."""
    config = load_config()
    assert "era5_land" in config
    assert "variables" in config["era5_land"]
    variables = config["era5_land"]["variables"]
    assert len(variables) > 0

    var_names = [v["name"] for v in variables]
    assert "2m_temperature" in var_names
    assert "total_precipitation" in var_names
    assert "snow_depth" in var_names


def test_config_models_hyperparameters() -> None:
    """Verify model hyperparameters are defined for segmentation and phenology."""
    config = load_config()
    models = config.get("models", {})

    assert "segmentation" in models
    assert "architecture" in models["segmentation"]
    assert "optimizer" in models["segmentation"]

    assert "phenology" in models
    assert "lightgbm" in models["phenology"]
    assert "xgboost" in models["phenology"]
    assert "catboost" in models["phenology"]


def test_logger_functionality(tmp_path: Path) -> None:
    """Verify structured logger creation, level handling, and file logging."""
    log_file = tmp_path / "test.log"
    logger = setup_logger(
        name="test_logger",
        log_file=log_file,
        level=logging.DEBUG,
        json_format=False,
    )

    assert logger.name == "test_logger"
    assert logger.level == logging.DEBUG
    assert len(logger.handlers) >= 2  # StreamHandler and FileHandler

    logger.info("Scaffold initialization test message")
    assert log_file.exists()
    content = log_file.read_text(encoding="utf-8")
    assert "Scaffold initialization test message" in content
