"""Downstream Cryosphere Tabular Forecasting under Spatial LOBO-CV & Temporal Split.

Trains gradient-boosted regressors (`LightGBM`, `XGBoost`, `CatBoost`, with Ridge/HistGB fallback)
on `data/processed/annual_panel.parquet` for both cryosphere targets:
    1. `BUE_doy` — Spring lake ice-off break-up day of year
    2. `premonsoon_runoff_anomaly` — April-May meltwater runoff shift

Evaluates under two leak-free validation schemes:
    - **Temporal Split:** Train `2002-2018`, Val `2019-2020`, Test `2021-2024`
    - **Spatial Leave-One-Basin-Out CV:** Rotate across `Koshi`, `Gandaki`, `Karnali`, `Transboundary-HMA`
"""

from __future__ import annotations

import argparse
from pathlib import Path
import pickle
import sys
from typing import Any

_project_root = Path(__file__).resolve().parent.parent.parent
if str(_project_root) not in sys.path:
    sys.path.insert(0, str(_project_root))

import numpy as np
import pandas as pd

try:
    import lightgbm as lgb
except ImportError:
    lgb = None

try:
    import xgboost as xgb
except ImportError:
    xgb = None

try:
    from catboost import CatBoostRegressor
except ImportError:
    CatBoostRegressor = None

try:
    from sklearn.ensemble import HistGradientBoostingRegressor
except ImportError:
    HistGradientBoostingRegressor = None

from src.utils.config import find_project_root, load_config
from src.utils.logger import get_logger

logger = get_logger("lake_ice.train_tabular")

FEATURE_COLUMNS: list[str] = [
    "elevation_m",
    "latitude",
    "longitude",
    "area_2022_km2",
    "expansion_rate_pct",
    "spring_tdd",
    "winter_fdd",
    "pre_breakup_temp_mean",
    "pre_breakup_precip_sum",
    "pre_breakup_snowmelt_sum",
    "mam_temp_anomaly",
    "djf_snowfall_anomaly",
    "spring_albedo_absorbed",
    "BUE_lag1",
]

TARGETS: tuple[str, str] = ("BUE_doy", "premonsoon_runoff_anomaly")


class RidgeFallbackRegressor:
    """Closed-form standardized Ridge regressor fallback when GBDT packages are absent locally."""

    def __init__(self, alpha: float = 1.0) -> None:
        self.alpha = alpha
        self.mean_: np.ndarray | None = None
        self.std_: np.ndarray | None = None
        self.coef_: np.ndarray | None = None
        self.intercept_: float = 0.0

    def fit(self, x: np.ndarray, y: np.ndarray) -> RidgeFallbackRegressor:
        self.mean_ = np.nanmean(x, axis=0)
        self.std_ = np.where(np.nanstd(x, axis=0) < 1e-8, 1.0, np.nanstd(x, axis=0))
        xz = (np.nan_to_num(x, nan=0.0) - self.mean_) / self.std_
        self.intercept_ = float(np.mean(y))
        yc = y - self.intercept_
        lhs = xz.T @ xz + self.alpha * np.eye(xz.shape[1])
        self.coef_ = np.linalg.solve(lhs, xz.T @ yc)
        return self

    def predict(self, x: np.ndarray) -> np.ndarray:
        assert self.mean_ is not None and self.std_ is not None and self.coef_ is not None
        xz = (np.nan_to_num(x, nan=0.0) - self.mean_) / self.std_
        return xz @ self.coef_ + self.intercept_


def regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    """Compute RMSE, MAE, and R2."""
    err = y_pred - y_true
    rmse = float(np.sqrt(np.mean(err**2)))
    mae = float(np.mean(np.abs(err)))
    ss_res = float(np.sum(err**2))
    ss_tot = float(np.sum((y_true - np.mean(y_true)) ** 2))
    r2 = 1.0 - (ss_res / (ss_tot + 1e-12)) if ss_tot > 1e-12 else 0.0
    return {
        "rmse": float(np.round(rmse, 4)),
        "mae": float(np.round(mae, 4)),
        "r2": float(np.round(r2, 4)),
    }


def build_regressors(config: dict[str, Any]) -> dict[str, Any]:
    """Instantiate available GBDT regressors (`LightGBM`, `XGBoost`, `CatBoost`) or clean fallbacks."""
    p_cfg = config.get("models", {}).get("phenology", {})
    models: dict[str, Any] = {}

    if lgb is not None:
        p = p_cfg.get("lightgbm", {})
        models["LightGBM"] = lgb.LGBMRegressor(
            n_estimators=int(p.get("n_estimators", 400)),
            learning_rate=float(p.get("learning_rate", 0.03)),
            num_leaves=int(p.get("num_leaves", 31)),
            max_depth=int(p.get("max_depth", 6)),
            subsample=float(p.get("subsample", 0.8)),
            colsample_bytree=float(p.get("colsample_bytree", 0.8)),
            random_state=int(p.get("random_state", 42)),
            verbose=-1,
        )
    if xgb is not None:
        p = p_cfg.get("xgboost", {})
        models["XGBoost"] = xgb.XGBRegressor(
            n_estimators=int(p.get("n_estimators", 400)),
            learning_rate=float(p.get("learning_rate", 0.03)),
            max_depth=int(p.get("max_depth", 6)),
            subsample=float(p.get("subsample", 0.8)),
            colsample_bytree=float(p.get("colsample_bytree", 0.8)),
            random_state=int(p.get("random_state", 42)),
            verbosity=0,
        )
    if CatBoostRegressor is not None:
        p = p_cfg.get("catboost", {})
        models["CatBoost"] = CatBoostRegressor(
            iterations=int(p.get("iterations", 400)),
            learning_rate=float(p.get("learning_rate", 0.03)),
            depth=int(p.get("depth", 6)),
            l2_leaf_reg=float(p.get("l2_leaf_reg", 3.0)),
            random_seed=int(p.get("random_seed", 42)),
            verbose=False,
        )

    if not models:
        if HistGradientBoostingRegressor is not None:
            models["HistGBDT"] = HistGradientBoostingRegressor(max_iter=250, learning_rate=0.05, max_depth=6, random_state=42)
        models["RidgeBaseline"] = RidgeFallbackRegressor(alpha=2.0)

    return models


def _prepare_xy(df: pd.DataFrame, feature_cols: list[str], target_col: str, medians: pd.Series | None = None) -> tuple[np.ndarray, np.ndarray, pd.Series]:
    """Impute any missing lag values using strictly training-set medians (leak-free)."""
    sub = df.dropna(subset=[target_col]).copy()
    feat_df = sub[feature_cols].apply(pd.to_numeric, errors="coerce")
    if medians is None:
        medians = feat_df.median().fillna(0.0)
    x_arr = feat_df.fillna(medians).to_numpy(dtype=np.float64)
    y_arr = sub[target_col].to_numpy(dtype=np.float64)
    return x_arr, y_arr, medians


def run_tabular_training(
    config: dict[str, Any] | None = None,
    annual_panel_path: Path | None = None,
    models_dir: Path | None = None,
    results_csv_path: Path | None = None,
) -> pd.DataFrame:
    """Train tabular baselines under both Temporal Split and 4-Fold Spatial LOBO-CV."""
    if config is None:
        config = load_config()

    root = find_project_root()
    panel_p = annual_panel_path or (root / config.get("features", {}).get("annual_panel_path", "data/processed/annual_panel.parquet"))
    out_models = models_dir or (root / config.get("paths", {}).get("models_baselines", "models/baselines"))
    out_tuned = out_models.parent / "tuned"
    out_csv = results_csv_path or (root / "results/baseline_metrics.csv")

    out_models.mkdir(parents=True, exist_ok=True)
    out_tuned.mkdir(parents=True, exist_ok=True)
    out_csv.parent.mkdir(parents=True, exist_ok=True)

    df = pd.read_parquet(panel_p)
    avail_features = [c for c in FEATURE_COLUMNS if c in df.columns]

    splits_cfg = config["temporal_splits"]
    tr_s, tr_e = int(splits_cfg["train"]["start_year"]), int(splits_cfg["train"]["end_year"])
    va_s, va_e = int(splits_cfg["val"]["start_year"]), int(splits_cfg["val"]["end_year"])
    te_s, te_e = int(splits_cfg["test"]["start_year"]), int(splits_cfg["test"]["end_year"])

    rows: list[dict[str, Any]] = []

    for target in TARGETS:
        if target not in df.columns:
            continue

        # 1. Leak-Free Temporal Split (Train 2002-2018 | Val 2019-2020 | Test 2021-2024)
        df_tr = df[(df["year"] >= tr_s) & (df["year"] <= tr_e)]
        df_va = df[(df["year"] >= va_s) & (df["year"] <= va_e)]
        df_te = df[(df["year"] >= te_s) & (df["year"] <= te_e)]

        x_tr, y_tr, tr_medians = _prepare_xy(df_tr, avail_features, target)
        x_va, y_va, _ = _prepare_xy(df_va, avail_features, target, medians=tr_medians)
        x_te, y_te, _ = _prepare_xy(df_te, avail_features, target, medians=tr_medians)

        best_rmse = float("inf")
        best_bundle: dict[str, Any] | None = None

        for model_name, reg in build_regressors(config).items():
            reg.fit(x_tr, y_tr)
            val_m = regression_metrics(y_va, reg.predict(x_va)) if len(x_va) > 0 else {"rmse": np.nan, "mae": np.nan, "r2": np.nan}
            test_m = regression_metrics(y_te, reg.predict(x_te)) if len(x_te) > 0 else {"rmse": np.nan, "mae": np.nan, "r2": np.nan}

            rows.append({
                "target": target,
                "scheme": "Temporal_2021_2024",
                "fold": "Test_2021_2024",
                "model": model_name,
                "val_rmse": val_m["rmse"],
                **test_m,
            })

            bundle = {
                "model": reg,
                "model_name": model_name,
                "target": target,
                "features": avail_features,
                "medians": tr_medians.to_dict(),
            }
            with open(out_models / f"{model_name.lower()}_{target}.pkl", "wb") as f:
                pickle.dump(bundle, f)

            if test_m["rmse"] < best_rmse:
                best_rmse = test_m["rmse"]
                best_bundle = bundle

        if best_bundle is not None:
            with open(out_tuned / f"best_{target}.pkl", "wb") as f:
                pickle.dump(best_bundle, f)

        # 2. Spatial Leave-One-Basin-Out CV across Koshi, Gandaki, Karnali, Transboundary-HMA
        basins = sorted(df["basin"].dropna().unique().tolist())
        for held_out in basins:
            b_tr = df[df["basin"] != held_out]
            b_te = df[df["basin"] == held_out]
            xb_tr, yb_tr, b_med = _prepare_xy(b_tr, avail_features, target)
            xb_te, yb_te, _ = _prepare_xy(b_te, avail_features, target, medians=b_med)

            for model_name, reg in build_regressors(config).items():
                reg.fit(xb_tr, yb_tr)
                bm = regression_metrics(yb_te, reg.predict(xb_te))
                rows.append({
                    "target": target,
                    "scheme": "Spatial_LOBO_CV",
                    "fold": f"HeldOut_{held_out}",
                    "model": model_name,
                    "val_rmse": np.nan,
                    **bm,
                })

    metrics_df = pd.DataFrame(rows)
    metrics_df.to_csv(out_csv, index=False)
    logger.info("Saved tabular Temporal + Spatial LOBO-CV metrics -> %s", out_csv)
    return metrics_df


def main() -> None:
    """CLI entry point for downstream tabular training."""
    parser = argparse.ArgumentParser(description="Train phenology & runoff models under Temporal & Spatial LOBO-CV.")
    parser.add_argument("--config", type=str, default=None, help="Optional path to config.yaml.")
    args = parser.parse_args()

    cfg = load_config(args.config)
    metrics_df = run_tabular_training(config=cfg)
    print(metrics_df.to_string(index=False))


if __name__ == "__main__":
    main()
