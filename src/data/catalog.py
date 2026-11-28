"""Dataset catalog and licensing verification module.

Ensures only unencumbered open datasets (e.g. CC-BY 4.0, Copernicus Open Licence)
are ingested into the automated training pipelines without copyright or access barriers.
"""

from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Any
from src.utils.config import load_config


class LicenseType(str, Enum):
    """Supported dataset license categories."""

    CC_BY_4_0 = "CC-BY-4.0"
    COPERNICUS_OPEN = "Copernicus Open Licence"
    PUBLIC_DOMAIN = "Public Domain"
    RESTRICTED = "Restricted (Requires Author Request)"
    UNKNOWN = "Unknown"


class AccessType(str, Enum):
    """Access availability for dataset ingestion."""

    OPEN = "open"
    RESTRICTED = "restricted"
    REQUIRES_AUTH = "requires_auth"


@dataclass(frozen=True)
class DatasetSpec:
    """Specification and licensing metadata for an external dataset."""

    name: str
    title: str
    source: str
    url: str
    license_type: LicenseType
    is_open: bool
    access: AccessType
    format: str
    spatial_coverage: str
    target_path: Path
    processed_path: Path
    doi_or_id: str | None = None


def parse_license(license_str: str) -> LicenseType:
    """Parse license string into a structured LicenseType enum."""
    val = license_str.strip().lower()
    if "cc-by" in val or "cc by" in val:
        return LicenseType.CC_BY_4_0
    if "copernicus" in val:
        return LicenseType.COPERNICUS_OPEN
    if "public domain" in val or "cc0" in val:
        return LicenseType.PUBLIC_DOMAIN
    if "restricted" in val or "request" in val:
        return LicenseType.RESTRICTED
    return LicenseType.UNKNOWN


def get_dataset_catalog(config: dict[str, Any] | None = None) -> dict[str, DatasetSpec]:
    """Build a typed dataset catalog from configuration.

    Args:
        config: Loaded config dictionary, or None to load default.

    Returns:
        Mapping of dataset identifier to DatasetSpec.
    """
    if config is None:
        config = load_config()

    raw_datasets: dict[str, Any] = config.get("datasets", {})
    catalog: dict[str, DatasetSpec] = {}

    for name, meta in raw_datasets.items():
        lic_type = parse_license(str(meta.get("license", "")))
        access = AccessType(meta.get("access", "open"))
        doi_or_id = meta.get("doi") or meta.get("dataset_id") or meta.get("gee_asset")

        spec = DatasetSpec(
            name=name,
            title=str(meta.get("title", name)),
            source=str(meta.get("source", "")),
            url=str(meta.get("url", "")),
            license_type=lic_type,
            is_open=bool(meta.get("is_open", False)),
            access=access,
            format=str(meta.get("format", "")),
            spatial_coverage=str(meta.get("spatial_coverage", "")),
            target_path=Path(meta.get("target_path", f"data/raw/{name}")),
            processed_path=Path(meta.get("processed_path", f"data/processed/{name}")),
            doi_or_id=doi_or_id,
        )
        catalog[name] = spec

    return catalog


def get_open_datasets(config: dict[str, Any] | None = None) -> list[DatasetSpec]:
    """Retrieve only datasets with verified open licenses and no access restrictions."""
    catalog = get_dataset_catalog(config)
    return [spec for spec in catalog.values() if spec.is_open and spec.access == AccessType.OPEN]


def get_restricted_datasets(config: dict[str, Any] | None = None) -> list[DatasetSpec]:
    """Retrieve datasets that are restricted or require special access requests."""
    catalog = get_dataset_catalog(config)
    return [spec for spec in catalog.values() if not spec.is_open or spec.access != AccessType.OPEN]


def verify_open_license(dataset_name: str, config: dict[str, Any] | None = None) -> bool:
    """Verify if a specific dataset is cleared for automated ingestion.

    Args:
        dataset_name: Key of the dataset in catalog.
        config: Loaded config dictionary.

    Returns:
        True if the dataset has an open license, False otherwise.
    """
    catalog = get_dataset_catalog(config)
    spec = catalog.get(dataset_name)
    if spec is None:
        return False
    return spec.is_open and spec.access == AccessType.OPEN
