"""Climate Warming & Snowfall Scenario Inference Engine (Step 5).

Projects Himalayan lake ice break-up date shifts (`BUE_doy`), spring open-water
season gain, and pre-monsoon meltwater runoff anomalies (`mm`) under counterfactual
warming (`--temp-delta`, °C) and winter snowfall (`--snow-delta`, %) scenarios.

Combines:
    1. Trained cryosphere tabular regressors (`models/tuned/best_BUE_doy.pkl`,
       `models/tuned/best_premonsoon_runoff_anomaly.pkl`)
    2. Kaggle GPU PyTorch U-Net Spatial LOBO-CV basin accuracy (`results/unet_lobo_metrics.csv`
       and `models/unet_lobo/*.pt`)
    3. Multi-epoch glacial lake expansion metadata (`data/processed/himalayan_lakes_meta.parquet`)
"""

from __future__ import annotations

import argparse
from datetime import date, timedelta
import json
from pathlib import Path
import pickle
import sys
from typing import Any

_project_root = Path(__file__).resolve().parent.parent.parent
if str(_project_root) not in sys.path:
    sys.path.insert(0, str(_project_root))

import numpy as np
import pandas as pd

from src.models.train_tabular import FEATURE_COLUMNS
from src.utils.config import find_project_root, load_config
from src.utils.logger import get_logger

logger = get_logger("lake_ice.inference")

SPOTLIGHT_LAKE_IDS: tuple[str, ...] = (
    "HMA_L001",  # Tsho Rolpa (Koshi)
    "HMA_L002",  # Imja Tsho (Koshi)
    "HMA_L003",  # Thulagi Lake (Gandaki)
    "HMA_L004",  # Rara Lake (Karnali)
    "HMA_L005",  # Paiku Tso (Transboundary-HMA)
)


def doy_to_calendar_str(doy: float, ref_year: int = 2023) -> str:
    """Convert fractional day-of-year (1..365) into human-readable calendar date (e.g. 'Apr 24')."""
    clamped = int(np.clip(round(float(doy)), 1, 365))
    dt = date(ref_year, 1, 1) + timedelta(days=clamped - 1)
    return dt.strftime("%b %d")


def load_tabular_bundle(model_path: Path) -> dict[str, Any]:
    """Load a pickled tabular model bundle produced by `src.models.train_tabular`."""
    if not model_path.is_file():
        raise FileNotFoundError(
            f"Trained model artifact not found at '{model_path}'. "
            "Run 'python -m src.models.train_tabular' first."
        )
    with open(model_path, "rb") as f:
        bundle = pickle.load(f)
    return bundle


def resolve_lake_record(
    annual_df: pd.DataFrame,
    meta_df: pd.DataFrame | None = None,
    lake_id: str | None = None,
    lake_name: str | None = None,
) -> tuple[str, pd.DataFrame, dict[str, Any]]:
    """Locate a lake by exact `lake_id` or case-insensitive `name` substring."""
    df = annual_df.copy()
    df["lake_id"] = df["lake_id"].astype(str)

    if lake_id is not None:
        sub = df[df["lake_id"].str.upper() == lake_id.strip().upper()]
        if sub.empty:
            raise ValueError(
                f"Lake ID '{lake_id}' not found in annual panel "
                f"(available count: {df['lake_id'].nunique()})."
            )
        resolved_id = str(sub["lake_id"].iloc[0])
    elif lake_name is not None:
        mask = df["name"].astype(str).str.contains(lake_name.strip(), case=False, na=False)
        sub = df[mask]
        if sub.empty:
            raise ValueError(f"No lake matching name '{lake_name}' found in annual panel.")
        resolved_id = str(sub["lake_id"].iloc[0])
        sub = df[df["lake_id"] == resolved_id]
    else:
        raise ValueError("Specify either `lake_id` or `lake_name`.")

    sub = sub.sort_values("year").reset_index(drop=True)
    meta_row: dict[str, Any] = {}
    if meta_df is not None and not meta_df.empty:
        m_sub = meta_df[meta_df["lake_id"].astype(str) == resolved_id]
        if not m_sub.empty:
            meta_row = m_sub.iloc[0].to_dict()
    if not meta_row:
        meta_row = sub.iloc[-1].to_dict()

    return resolved_id, sub, meta_row


def build_perturbed_features(
    base_features: dict[str, float],
    temp_delta_c: float,
    snow_delta_pct: float,
    baseline_djf_snowfall: float = 0.25,
) -> dict[str, float]:
    """Physically perturb pre-breakup cryosphere predictors for a warming/snowfall scenario.

    Couples:
    - Direct air temperature shift (`pre_breakup_temp_mean`, `mam_temp_anomaly`)
    - Nonlinear degree-day response (`spring_tdd` increases, `winter_fdd` decreases)
    - Winter snowpack shift (`djf_snowfall_anomaly` in m w.e.)
    - Pre-monsoon snowmelt and ice-albedo absorption feedback
    """
    feat = dict(base_features)

    # Smooth warm-day / cold-day sensitivity over the 151-day Jan-May pre-breakup window
    base_temp = float(feat.get("pre_breakup_temp_mean", -2.0))
    warm_frac = float(1.0 / (1.0 + np.exp(-0.28 * (base_temp + 3.5))))
    warm_days = 151.0 * np.clip(warm_frac, 0.12, 0.88)
    cold_days = 151.0 - warm_days

    feat["pre_breakup_temp_mean"] = base_temp + temp_delta_c
    feat["mam_temp_anomaly"] = float(feat.get("mam_temp_anomaly", 0.0)) + temp_delta_c
    feat["spring_tdd"] = float(max(0.0, feat.get("spring_tdd", 0.0) + temp_delta_c * warm_days))
    feat["winter_fdd"] = float(max(0.0, feat.get("winter_fdd", 0.0) - temp_delta_c * cold_days))

    snow_frac = snow_delta_pct / 100.0
    djf_base = max(0.05, float(baseline_djf_snowfall))
    feat["djf_snowfall_anomaly"] = float(feat.get("djf_snowfall_anomaly", 0.0)) + djf_base * snow_frac

    # Snowmelt scales positively with warming and available winter snowpack
    base_melt = float(feat.get("pre_breakup_snowmelt_sum", 0.0))
    melt_temp_mult = max(0.25, 1.0 + 0.16 * temp_delta_c)
    melt_snow_mult = max(0.30, 1.0 + 0.55 * snow_frac)
    feat["pre_breakup_snowmelt_sum"] = float(max(0.0, base_melt * melt_temp_mult * melt_snow_mult))

    # Warmer / lower-snow springs lower albedo -> higher absorbed solar radiation
    base_albedo = float(feat.get("spring_albedo_absorbed", 0.0))
    albedo_mult = max(0.50, 1.0 + 0.035 * temp_delta_c - 0.08 * snow_frac)
    feat["spring_albedo_absorbed"] = float(max(0.0, base_albedo * albedo_mult))

    return feat


def _vectorize_features(
    feature_dict: dict[str, float],
    feature_names: list[str],
    medians: dict[str, float],
) -> np.ndarray:
    """Order and impute a feature dict into a `(1, F)` model input array."""
    vals = [
        float(feature_dict.get(col, medians.get(col, 0.0)))
        if pd.notna(feature_dict.get(col, np.nan))
        else float(medians.get(col, 0.0))
        for col in feature_names
    ]
    return np.asarray([vals], dtype=np.float64)


def lookup_unet_basin_context(
    basin: str,
    root: Path,
    channel_mode: str = "physics_7",
) -> dict[str, Any]:
    """Retrieve verified Kaggle GPU U-Net Spatial LOBO-CV accuracy and checkpoint path for a basin."""
    metrics_csv = root / "results" / "unet_lobo_metrics.csv"
    slug = basin.lower().replace("-", "_")
    fold_pt = root / "models" / "unet_lobo" / f"unet_{channel_mode}_heldout_{slug}.pt"
    best_pt = root / "models" / "tuned" / f"unet_best_{channel_mode}.pt"

    info: dict[str, Any] = {
        "channel_mode": channel_mode,
        "heldout_checkpoint_exists": fold_pt.is_file(),
        "best_checkpoint_exists": best_pt.is_file(),
        "heldout_checkpoint_path": str(fold_pt) if fold_pt.is_file() else None,
        "heldout_miou": None,
        "heldout_dice_water": None,
        "heldout_dice_ice": None,
        "heldout_owf_mae": None,
    }

    if metrics_csv.is_file():
        df_m = pd.read_csv(metrics_csv)
        sub = df_m[(df_m["channel_mode"] == channel_mode) & (df_m["held_out_basin"] == basin)]
        if not sub.empty:
            r = sub.iloc[0]
            info["heldout_miou"] = float(r["miou"])
            info["heldout_dice_water"] = float(r["dice_water"])
            info["heldout_dice_ice"] = float(r["dice_ice"])
            info["heldout_owf_mae"] = float(r["owf_mae"])

    return info


def assess_cryosphere_risk(
    lake_type: str,
    expansion_rate_pct: float,
    ice_off_shift_days: float,
    runoff_delta_mm: float,
) -> str:
    """Classify qualitative GLOF / cryosphere hazard signal from expansion & warming shifts."""
    score = 0
    if any(k in lake_type.lower() for k in ("moraine", "glacial", "proglacial")):
        score += 2
    if expansion_rate_pct >= 8.0:
        score += 2
    elif expansion_rate_pct >= 3.0:
        score += 1
    if ice_off_shift_days <= -6.0:
        score += 1
    if runoff_delta_mm >= 10.0:
        score += 1

    if score >= 4:
        return "High (Rapidly Expanding Glacial Lake under Warming)"
    if score >= 2:
        return "Moderate (Active Cryosphere Shift)"
    return "Low (Stable Alpine / Endorheic Regime)"


def predict_lake_scenario(
    lake_id: str | None = None,
    lake_name: str | None = None,
    temp_delta_c: float = 0.0,
    snow_delta_pct: float = 0.0,
    config: dict[str, Any] | None = None,
    annual_panel_path: Path | None = None,
    meta_path: Path | None = None,
    models_tuned_dir: Path | None = None,
    equilibrium_steps: int = 3,
) -> dict[str, Any]:
    """Run counterfactual warming/snowfall scenario inference for a Central Himalayan lake."""
    if config is None:
        config = load_config()
    root = find_project_root()

    panel_p = annual_panel_path or (
        root / config.get("features", {}).get("annual_panel_path", "data/processed/annual_panel.parquet")
    )
    meta_p = meta_path or (
        root / config.get("lake_filtering", {}).get("output_meta_path", "data/processed/himalayan_lakes_meta.parquet")
    )
    tuned_dir = models_tuned_dir or (root / config.get("paths", {}).get("models_tuned", "models/tuned"))

    annual_df = pd.read_parquet(panel_p)
    meta_df = pd.read_parquet(meta_p) if meta_p.is_file() else None

    resolved_id, lake_hist, meta_row = resolve_lake_record(
        annual_df=annual_df,
        meta_df=meta_df,
        lake_id=lake_id,
        lake_name=lake_name,
    )

    bue_bundle = load_tabular_bundle(tuned_dir / "best_BUE_doy.pkl")
    runoff_bundle = load_tabular_bundle(tuned_dir / "best_premonsoon_runoff_anomaly.pkl")

    # Use recent 5-year climatology (2020-2024 or last 5 available years) as stable baseline state
    recent = lake_hist.tail(min(5, len(lake_hist)))
    avail_cols = [c for c in FEATURE_COLUMNS if c in recent.columns]
    base_features = {col: float(pd.to_numeric(recent[col], errors="coerce").mean()) for col in avail_cols}
    baseline_djf_snowfall = (
        float(pd.to_numeric(recent["baseline_djf_snowfall"], errors="coerce").mean())
        if "baseline_djf_snowfall" in recent.columns
        else 0.25
    )
    baseline_premonsoon_runoff_m = (
        float(pd.to_numeric(recent["baseline_premonsoon_runoff"], errors="coerce").mean())
        if "baseline_premonsoon_runoff" in recent.columns
        else 0.05
    )

    # Historical observed phenology trend (early 2002-2006 vs recent 2020-2024)
    early_bue = float(lake_hist.head(min(5, len(lake_hist)))["BUE_doy"].mean())
    recent_bue = float(recent["BUE_doy"].mean())
    hist_shift_days = round(recent_bue - early_bue, 2)

    # Baseline predictions (ΔT = 0, ΔSnow = 0)
    x_base_bue = _vectorize_features(base_features, bue_bundle["features"], bue_bundle["medians"])
    x_base_run = _vectorize_features(base_features, runoff_bundle["features"], runoff_bundle["medians"])
    base_bue_pred = float(bue_bundle["model"].predict(x_base_bue)[0])
    base_runoff_anom_m = float(runoff_bundle["model"].predict(x_base_run)[0])

    # Perturbed scenario features
    scen_features = build_perturbed_features(
        base_features=base_features,
        temp_delta_c=temp_delta_c,
        snow_delta_pct=snow_delta_pct,
        baseline_djf_snowfall=baseline_djf_snowfall,
    )

    # Run steady-state equilibrium pass for autoregressive BUE_lag1 under sustained climate forcing
    cur_features = dict(scen_features)
    transient_bue_pred = base_bue_pred
    scen_bue_pred = base_bue_pred
    for step_idx in range(max(1, equilibrium_steps)):
        x_s_bue = _vectorize_features(cur_features, bue_bundle["features"], bue_bundle["medians"])
        pred_bue = float(bue_bundle["model"].predict(x_s_bue)[0])
        if step_idx == 0:
            transient_bue_pred = pred_bue
        scen_bue_pred = pred_bue
        if "BUE_lag1" in cur_features and (temp_delta_c != 0.0 or snow_delta_pct != 0.0):
            cur_features["BUE_lag1"] = pred_bue

    x_s_run = _vectorize_features(cur_features, runoff_bundle["features"], runoff_bundle["medians"])
    scen_runoff_anom_m = float(runoff_bundle["model"].predict(x_s_run)[0])

    ice_off_shift_days = round(scen_bue_pred - base_bue_pred, 2)
    transient_shift_days = round(transient_bue_pred - base_bue_pred, 2)
    spring_open_water_gain_days = round(-ice_off_shift_days, 2)

    base_runoff_anom_mm = round(base_runoff_anom_m * 1000.0, 2)
    scen_runoff_anom_mm = round(scen_runoff_anom_m * 1000.0, 2)
    runoff_delta_mm = round(scen_runoff_anom_mm - base_runoff_anom_mm, 2)
    baseline_runoff_mm = max(1.0, baseline_premonsoon_runoff_m * 1000.0)
    runoff_delta_pct = round((runoff_delta_mm / baseline_runoff_mm) * 100.0, 2)

    basin = str(meta_row.get("basin", "Unknown"))
    lake_type = str(meta_row.get("lake_type", "Alpine"))
    expansion_pct = float(meta_row.get("expansion_rate_pct", 0.0))

    unet_ctx = lookup_unet_basin_context(basin=basin, root=root, channel_mode="physics_7")
    risk_level = assess_cryosphere_risk(
        lake_type=lake_type,
        expansion_rate_pct=expansion_pct,
        ice_off_shift_days=ice_off_shift_days,
        runoff_delta_mm=runoff_delta_mm,
    )

    return {
        "lake_id": resolved_id,
        "name": str(meta_row.get("name", resolved_id)),
        "basin": basin,
        "lake_type": lake_type,
        "elevation_m": float(meta_row.get("elevation_m", np.nan)),
        "latitude": float(meta_row.get("latitude", np.nan)),
        "longitude": float(meta_row.get("longitude", np.nan)),
        "area_2022_km2": float(meta_row.get("area_2022_km2", np.nan)),
        "expansion_rate_pct": round(expansion_pct, 2),
        "scenario": {
            "temp_delta_c": float(temp_delta_c),
            "snow_delta_pct": float(snow_delta_pct),
        },
        "historical_trend_2002_2024": {
            "early_2002_2006_bue_doy": round(early_bue, 1),
            "recent_2020_2024_bue_doy": round(recent_bue, 1),
            "observed_shift_days": hist_shift_days,
        },
        "phenology_forecast": {
            "model": str(bue_bundle["model_name"]),
            "baseline_bue_doy": round(base_bue_pred, 2),
            "baseline_ice_off_date": doy_to_calendar_str(base_bue_pred),
            "projected_bue_doy": round(scen_bue_pred, 2),
            "projected_ice_off_date": doy_to_calendar_str(scen_bue_pred),
            "transient_shift_days": transient_shift_days,
            "ice_off_shift_days": ice_off_shift_days,
            "spring_open_water_gain_days": spring_open_water_gain_days,
        },
        "runoff_forecast": {
            "model": str(runoff_bundle["model_name"]),
            "baseline_premonsoon_runoff_mm": round(baseline_runoff_mm, 2),
            "baseline_anomaly_mm": base_runoff_anom_mm,
            "projected_anomaly_mm": scen_runoff_anom_mm,
            "runoff_delta_mm": runoff_delta_mm,
            "runoff_delta_pct": runoff_delta_pct,
        },
        "unet_lobo_validation": unet_ctx,
        "cryosphere_risk_signal": risk_level,
    }


def format_prediction_report(res: dict[str, Any]) -> str:
    """Format a prediction result dict into a concise terminal report."""
    sc = res["scenario"]
    ph = res["phenology_forecast"]
    rn = res["runoff_forecast"]
    tr = res["historical_trend_2002_2024"]
    un = res["unet_lobo_validation"]

    unet_str = (
        f"mIoU={un['heldout_miou']:.4f}, Water Dice={un['heldout_dice_water']:.4f}, "
        f"Ice Dice={un['heldout_dice_ice']:.4f}, OWF MAE={un['heldout_owf_mae']:.4f}"
        if un["heldout_miou"] is not None
        else "Run Kaggle/LOBO U-Net notebook to populate metrics"
    )

    lines = [
        f"=== Himalayan Lake Ice Scenario Forecast: {res['name']} ({res['lake_id']}) ===",
        f"Basin / Elevation  : {res['basin']} | {res['elevation_m']:.0f} m | {res['lake_type']}",
        f"Area / Expansion   : {res['area_2022_km2']:.2f} km2 ({res['expansion_rate_pct']:+.2f}% from 2016->2022)",
        f"Scenario Forcing   : Temp {sc['temp_delta_c']:+.1f} C | Winter (DJF) Snowfall {sc['snow_delta_pct']:+.1f}%",
        f"Observed 2002-2024 : DOY {tr['early_2002_2006_bue_doy']} -> {tr['recent_2020_2024_bue_doy']} ({tr['observed_shift_days']:+.1f} days)",
        f"Ice Break-Up (BUE) : {ph['baseline_ice_off_date']} (DOY {ph['baseline_bue_doy']:.1f}) -> "
        f"{ph['projected_ice_off_date']} (DOY {ph['projected_bue_doy']:.1f}) [{ph['ice_off_shift_days']:+.2f} days]",
        f"Open-Water Gain    : {ph['spring_open_water_gain_days']:+.2f} days earlier spring ice-free lake surface",
        f"Pre-Monsoon Runoff : {rn['baseline_anomaly_mm']:+.2f} mm -> {rn['projected_anomaly_mm']:+.2f} mm "
        f"(Delta: {rn['runoff_delta_mm']:+.2f} mm / {rn['runoff_delta_pct']:+.2f}%)",
        f"Unseen-Basin U-Net : {unet_str}",
        f"Risk Assessment    : {res['cryosphere_risk_signal']}",
    ]
    return "\n".join(lines)


def main() -> None:
    """CLI entry point for counterfactual Himalayan lake climate inference."""
    parser = argparse.ArgumentParser(
        description="Forecast Himalayan lake ice-off shift and pre-monsoon runoff under warming/snowfall scenarios."
    )
    parser.add_argument("--lake-id", type=str, default=None, help="Target lake ID (e.g. HMA_L001).")
    parser.add_argument("--lake-name", type=str, default=None, help="Case-insensitive lake name query (e.g. 'Tsho Rolpa').")
    parser.add_argument("--temp-delta", type=float, default=2.0, help="Air temperature shift in deg C (e.g. +2.0).")
    parser.add_argument("--snow-delta", type=float, default=-15.0, help="Winter DJF snowfall change in percent (e.g. -15).")
    parser.add_argument("--batch-spotlight", action="store_true", help="Run scenario across all 5 iconic Central Himalaya lakes.")
    parser.add_argument("--json", action="store_true", dest="as_json", help="Emit structured JSON output.")
    parser.add_argument("--config", type=str, default=None, help="Optional path to config.yaml.")
    args = parser.parse_args()

    cfg = load_config(args.config)

    if args.batch_spotlight or (args.lake_id is None and args.lake_name is None):
        results = [
            predict_lake_scenario(
                lake_id=lid,
                temp_delta_c=args.temp_delta,
                snow_delta_pct=args.snow_delta,
                config=cfg,
            )
            for lid in SPOTLIGHT_LAKE_IDS
        ]
        if args.as_json:
            print(json.dumps(results, indent=2))
        else:
            for r in results:
                print(format_prediction_report(r))
                print()
        return

    res = predict_lake_scenario(
        lake_id=args.lake_id,
        lake_name=args.lake_name,
        temp_delta_c=args.temp_delta,
        snow_delta_pct=args.snow_delta,
        config=cfg,
    )
    if args.as_json:
        print(json.dumps(res, indent=2))
    else:
        print(format_prediction_report(res))


if __name__ == "__main__":
    main()
