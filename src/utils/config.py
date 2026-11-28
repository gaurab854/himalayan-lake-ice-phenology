"""Config loading and validation helper functions."""

from pathlib import Path
from typing import Any
import yaml


def find_project_root() -> Path:
    """Find the root directory of the repository."""
    current = Path(__file__).resolve().parent
    for parent in [current] + list(current.parents):
        if (parent / "configs" / "config.yaml").is_file():
            return parent
    return Path.cwd()


def load_config(config_path: Path | str | None = None) -> dict[str, Any]:
    """Load and parse the project YAML configuration.

    Args:
        config_path: Path to config.yaml. If None, defaults to configs/config.yaml.

    Returns:
        Dictionary containing configuration parameters.

    Raises:
        FileNotFoundError: If the config file does not exist.
        ValueError: If configuration fails validation checks.
    """
    if config_path is None:
        root = find_project_root()
        path = root / "configs" / "config.yaml"
    else:
        path = Path(config_path)

    if not path.is_file():
        raise FileNotFoundError(f"Configuration file not found: {path}")

    with open(path, "r", encoding="utf-8") as f:
        config: dict[str, Any] = yaml.safe_load(f)

    validate_config(config)
    return config


def validate_config(config: dict[str, Any]) -> bool:
    """Validate presence and structure of required configuration fields.

    Args:
        config: Loaded configuration dictionary.

    Returns:
        True if configuration is valid.

    Raises:
        ValueError: If any required section or field is missing or invalid.
    """
    required_sections = [
        "spatial",
        "temporal_splits",
        "era5_land",
        "models",
        "paths",
    ]
    for section in required_sections:
        if section not in config:
            raise ValueError(f"Missing required configuration section: '{section}'")

    # Validate spatial section
    spatial = config["spatial"]
    if "bounding_box" not in spatial:
        raise ValueError("Missing 'bounding_box' under 'spatial'")
    bbox = spatial["bounding_box"]
    if "lat" not in bbox or "lon" not in bbox:
        raise ValueError("'bounding_box' must contain 'lat' and 'lon' ranges")
    if len(bbox["lat"]) != 2 or len(bbox["lon"]) != 2:
        raise ValueError("'lat' and 'lon' bounding box coordinates must each contain 2 values [min, max]")

    if "river_basins" not in spatial or not isinstance(spatial["river_basins"], list):
        raise ValueError("'spatial' must contain a 'river_basins' list")

    # Validate temporal splits
    splits = config["temporal_splits"]
    for split in ["train", "val", "test"]:
        if split not in splits:
            raise ValueError(f"Missing '{split}' split in 'temporal_splits'")
        if "start_year" not in splits[split] or "end_year" not in splits[split]:
            raise ValueError(f"Split '{split}' must define 'start_year' and 'end_year'")

    # Validate ERA5-Land variables
    era5 = config["era5_land"]
    if "variables" not in era5 or not isinstance(era5["variables"], list):
        raise ValueError("'era5_land' must define a list of 'variables'")

    return True


def get_bounding_box(config: dict[str, Any]) -> dict[str, list[float]]:
    """Extract spatial bounding box."""
    return config["spatial"]["bounding_box"]


def get_river_basins(config: dict[str, Any]) -> list[str]:
    """Extract list of river basins."""
    return config["spatial"]["river_basins"]


def get_temporal_splits(config: dict[str, Any]) -> dict[str, dict[str, int]]:
    """Extract train, validation, and test temporal split ranges."""
    return config["temporal_splits"]


def get_datasets_config(config: dict[str, Any]) -> dict[str, Any]:
    """Extract external datasets configuration."""
    return config.get("datasets", {})
