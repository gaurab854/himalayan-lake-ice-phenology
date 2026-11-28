"""Ordered end-to-end pipeline orchestrator for Himalayan Lake Ice Phenology.

Canonical Execution Order:
    Stage 1 (curate)       : src.data.download_and_curate  -> data/raw/{liccr,inventories}/
    Stage 2 (filter)       : src.data.filter_lakes         -> data/processed/{himalayan_lakes_meta,liccr_filtered_daily}.parquet
    Stage 3 (era5)         : src.data.extract_era5_gee     -> data/processed/era5_daily.parquet
    Stage 4 (segmentation) : src.segmentation.sentinel_water_ice -> data/processed/s2_patches/ & results/segmentation/
    Stage 5 (features)     : src.features.build_features   -> data/processed/{daily_panel,annual_panel}.parquet
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

_project_root = Path(__file__).resolve().parent.parent
if str(_project_root) not in sys.path:
    sys.path.insert(0, str(_project_root))

from src.data.download_and_curate import main as run_curate_stage
from src.data.extract_era5_gee import run_era5_extraction_pipeline
from src.data.filter_lakes import filter_and_process_lakes
from src.features.build_features import build_feature_panels
from src.segmentation.sentinel_water_ice import run_segmentation_pipeline
from src.utils.config import load_config
from src.utils.logger import get_logger

logger = get_logger("lake_ice.pipeline")

VALID_STAGES = ("curate", "filter", "era5", "segmentation", "features", "all")


def run_pipeline(stage: str = "all", smoke_test: bool = False, config_path: str | None = None) -> None:
    """Execute one or all completed pipeline stages in strict dependency order."""
    cfg = load_config(config_path)

    if stage in ("curate", "all") and not smoke_test:
        logger.info("=== [Stage 1/5] Raw Open-Data Curation ===")
        run_curate_stage()

    if stage in ("filter", "all"):
        logger.info("=== [Stage 2/5] Spatial Filtering & Multi-Epoch Expansion ===")
        filter_and_process_lakes(config=cfg, smoke_test=smoke_test)

    if stage in ("era5", "all"):
        logger.info("=== [Stage 3/5] ERA5-Land Daily Reanalysis Extraction (2002-2024) ===")
        run_era5_extraction_pipeline(config=cfg, smoke_test=smoke_test)

    if stage in ("segmentation", "all"):
        logger.info("=== [Stage 4/5] Sentinel-2 Water/Ice Segmentation ===")
        run_segmentation_pipeline(config=cfg, smoke_test=True)

    if stage in ("features", "all"):
        logger.info("=== [Stage 5/5] Leak-Free Cryosphere Feature Engineering ===")
        build_feature_panels(config=cfg)

    logger.info("Pipeline execution ('%s') completed successfully.", stage)


def main() -> None:
    """CLI entry point for ordered pipeline execution."""
    parser = argparse.ArgumentParser(description="Run Himalayan Lake Ice Phenology pipeline stages in order.")
    parser.add_argument("--stage", choices=VALID_STAGES, default="all", help="Pipeline stage to execute.")
    parser.add_argument("--smoke-test", action="store_true", help="Run fast CI smoke-test mode.")
    parser.add_argument("--config", type=str, default=None, help="Optional path to config.yaml.")
    args = parser.parse_args()

    run_pipeline(stage=args.stage, smoke_test=args.smoke_test, config_path=args.config)


if __name__ == "__main__":
    main()
