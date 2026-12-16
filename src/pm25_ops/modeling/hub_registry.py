"""Model registry on the Hugging Face Hub: train a champion, export it without pickle, serve it.

This is the distribution layer between training and the hourly job. It complements
``pm25_ops.modeling.registry`` (MLflow Champion/Challenger aliases on the training machine):
MLflow tracks experiments locally, the Hub ships the chosen model to wherever scoring runs.

Why not pickle: a pickle runs arbitrary code when it is loaded, so a model downloaded from a
public hub must not be one. Each champion is stored as plain files instead:

``{city}/h{horizon}/model.json``
    Metadata: champion name, model kind, feature columns, cross-validation metrics of every
    candidate, split-conformal interval widths, training window and library versions. Ridge
    coefficients (imputer medians, scaler, weights) are stored here too.
``{city}/h{horizon}/model.lgb.txt``
    LightGBM booster in LightGBM's own text format (only for LightGBM champions).
``registry.json`` / ``README.md``
    Index of all models and an auto-generated model card.

The champion is the candidate with the lowest out-of-fold MAE among every model the hourly
job can serve: persistence, seasonal naive, raw CAMS, ridge and both LightGBM modes. A
zero-ML floor wins when it is genuinely better; that is reported, not hidden.

CLI::

    python -m pm25_ops.modeling.hub_registry train --cities bangkok chiang_mai
    python -m pm25_ops.modeling.hub_registry push --repo-id <user>/thailand-pm25-models
    python -m pm25_ops.modeling.hub_registry pull --repo-id <user>/thailand-pm25-models
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import os
import subprocess
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from pm25_ops.features.fire import FIRE_FEATURE_COLUMNS
from pm25_ops.features.pipeline import (
    CAMS_COMPOSITION_SOURCES,
    build_features,
    describe_target_source,
    get_feature_columns,
    select_trainable_rows,
)
from pm25_ops.features.regional import REGIONAL_FEATURE_COLUMNS, add_causal_regional_features
from pm25_ops.modeling.baselines import RidgeBaseline, compute_metrics
from pm25_ops.modeling.conformal import (
    AdaptiveConformalInterval,
    SplitConformalInterval,
    compute_interval_coverage,
)
from pm25_ops.modeling.hybrid import RidgeLGBMHybridForecaster
from pm25_ops.modeling.train import (
    CAMS_COL,
    TARGET_COL,
    LightGBMForecaster,
    TimeSeriesFold,
    build_model_factories,
    cross_validate_models,
    expanding_window_splits,
)

logger = logging.getLogger(__name__)

SCHEMA_VERSION = 1
DEFAULT_MODEL_DIR = Path("artifacts/models")
DEFAULT_DATA_DIR = Path("data/processed")
REVISION_FILE = ".registry_revision"
ACI_CAL_RESIDUAL_WINDOW = 168

# Columns whose absence at serving time is tolerated (the model sees NaN): they come from
# optional upstream feeds (FIRMS, CAMS composition, cross-city regional aggregates) that
# can be briefly unavailable.
OPTIONAL_FEATURE_COLUMNS: frozenset[str] = frozenset(
    {*FIRE_FEATURE_COLUMNS, *CAMS_COMPOSITION_SOURCES, *REGIONAL_FEATURE_COLUMNS}
)

# Zero-ML candidates served by reading one feature column (first present wins).
COLUMN_MODELS: dict[str, tuple[str, ...]] = {
    "persistence": ("pm2_5_current",),
    "seasonal_naive_24h": ("pm2_5_seasonal_naive_24h", "pm2_5_lag_24h"),
    "raw_cams": (CAMS_COL,),
}

POOLED_CANDIDATES: frozenset[str] = frozenset(
    {"pooled_ridge_plus_regional", "pooled_ridge_lgbm_hybrid"}
)

DISPLAY_NAMES: dict[str, str] = {
    "persistence": "Persistence (latest value)",
    "seasonal_naive_24h": "Seasonal naive (same hour yesterday)",
    "raw_cams": "Raw CAMS",
    "ridge": "Ridge regression",
    "lgbm_direct": "LightGBM (direct)",
    "lgbm_cams_residual": "LightGBM (CAMS residual)",
    "pooled_ridge_plus_regional": "Pooled Ridge (+ regional)",
    "pooled_ridge_lgbm_hybrid": "Pooled Ridge + LightGBM hybrid",
}


def _json_safe(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    if isinstance(value, (np.floating, float)):
        f = float(value)
        return f if math.isfinite(f) else None
    if isinstance(value, np.integer):
        return int(value)
    return value


def _git_commit() -> str | None:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, timeout=5, check=True
        )
        return out.stdout.strip() or None
    except (OSError, subprocess.SubprocessError):
        return None


def _is_optional_or_auto_column(col: str) -> bool:
    return col in OPTIONAL_FEATURE_COLUMNS or col.startswith("city_is_")


def _finite_feature_cols(df: pd.DataFrame, cols: list[str]) -> list[str]:
    """Return columns in ``cols`` with at least one finite observation in ``df``."""
    kept: list[str] = []
    for col in cols:
        if col not in df.columns:
            continue
        vals = pd.to_numeric(df[col], errors="coerce").to_numpy(dtype=float)
        if np.isfinite(vals).any():
            kept.append(col)
    if not kept:
        raise ValueError("All feature columns are empty/NaN in training data.")
    return kept


def _extract_ts_col(df: pd.DataFrame) -> str:
    if "timestamp_utc" in df.columns:
        return "timestamp_utc"
    if "forecast_issue_time_utc" in df.columns:
        return "forecast_issue_time_utc"
    raise KeyError("DataFrame must contain 'timestamp_utc' or 'forecast_issue_time_utc'.")


def _build_pooled_feature_frame(
    raw_df: pd.DataFrame,
    pooled_raw_df: pd.DataFrame,
    *,
    city_id: str,
    horizon_h: int,
    target_feat_cols: list[str],
) -> tuple[pd.DataFrame, list[str], list[str]]:
    """Build strictly causal multi-city pooled features aligned to ``raw_df`` for ``city_id``."""
    target_city = str(city_id).strip().lower()
    if "city_id" not in pooled_raw_df.columns:
        return pd.DataFrame(), [], []

    pooled_cids = pooled_raw_df["city_id"].astype(str).str.strip().str.lower()
    if int(pooled_cids.nunique()) < 2:
        return pd.DataFrame(), [], []

    # Keep target_city's authoritative raw_df schema untouched and pair with all other cities.
    city_raws: dict[str, pd.DataFrame] = {}
    for cid in sorted(pooled_cids.unique().tolist()):
        if cid == target_city:
            continue
        grp = pooled_raw_df.loc[pooled_cids == cid].copy().reset_index(drop=True)
        if not grp.empty and "pm2_5" in grp.columns:
            grp["city_id"] = cid
            city_raws[cid] = grp

    target_raw = raw_df.copy().reset_index(drop=True)
    target_raw["city_id"] = target_city
    city_raws[target_city] = target_raw

    if len(city_raws) < 2:
        return pd.DataFrame(), [], []

    # Compute strictly causal regional features on the slim (city_id, timestamp_utc, pm2_5)
    # panel so cities with differing optional schemas never cross-contaminate one another.
    slim_parts: list[pd.DataFrame] = []
    city_order = sorted(city_raws.keys())
    for cid in city_order:
        df_c = city_raws[cid]
        ts_col = _extract_ts_col(df_c)
        slim_parts.append(
            pd.DataFrame(
                {
                    "city_id": cid,
                    "timestamp_utc": pd.to_datetime(df_c[ts_col], utc=True),
                    "pm2_5": pd.to_numeric(df_c["pm2_5"], errors="coerce").astype(float),
                    "_row_pos": np.arange(len(df_c), dtype=int),
                }
            )
        )
    slim_panel = pd.concat(slim_parts, ignore_index=True)
    reg_panel = add_causal_regional_features(slim_panel)

    per_city_feats: list[pd.DataFrame] = []
    for cid in city_order:
        df_c = city_raws[cid].drop(
            columns=[c for c in REGIONAL_FEATURE_COLUMNS if c in city_raws[cid].columns],
            errors="ignore",
        ).copy()
        reg_c = reg_panel.loc[reg_panel["city_id"] == cid].sort_values("_row_pos")
        for col in REGIONAL_FEATURE_COLUMNS:
            df_c[col] = reg_c[col].to_numpy(dtype=float)
        built = select_trainable_rows(
            build_features(df_c, horizon_h=horizon_h, include_target=True)
        )
        if not built.empty:
            built["city_id"] = cid
            per_city_feats.append(built)

    if not per_city_feats:
        return pd.DataFrame(), [], []

    pooled_feat_df = pd.concat(per_city_feats, ignore_index=True)
    pooled_feat_df["forecast_issue_time_utc"] = pd.to_datetime(
        pooled_feat_df["forecast_issue_time_utc"], utc=True
    )
    pooled_feat_df["target_time_utc"] = pd.to_datetime(
        pooled_feat_df["target_time_utc"], utc=True
    )
    pooled_feat_df = pooled_feat_df.sort_values(
        ["forecast_issue_time_utc", "city_id"], kind="mergesort"
    ).reset_index(drop=True)

    pooled_cities = sorted(pooled_feat_df["city_id"].unique().tolist())
    if len(pooled_cities) < 2 or target_city not in pooled_cities:
        return pd.DataFrame(), [], []

    city_indicator_cols: list[str] = []
    for cid in pooled_cities:
        col = f"city_is_{cid}"
        pooled_feat_df[col] = (pooled_feat_df["city_id"] == cid).astype(float)
        city_indicator_cols.append(col)

    target_col_set = set(target_feat_cols)
    base_cols = [
        c
        for c in get_feature_columns(pooled_feat_df, include_cams=True)
        if c in target_col_set or c in OPTIONAL_FEATURE_COLUMNS
    ]
    pooled_feature_cols = list(base_cols)
    for col in (*REGIONAL_FEATURE_COLUMNS, *city_indicator_cols):
        if col in pooled_feat_df.columns and col not in pooled_feature_cols:
            pooled_feature_cols.append(col)

    return pooled_feat_df, pooled_feature_cols, pooled_cities


def _cross_validate_pooled_candidates(
    feat_df: pd.DataFrame,
    folds: list[TimeSeriesFold],
    pooled_feat_df: pd.DataFrame,
    pooled_feature_cols: list[str],
    *,
    city_id: str,
    has_cams: bool,
    lgbm_params: dict[str, Any] | None = None,
) -> dict[str, dict[str, Any]]:
    """Evaluate pooled Ridge (+ regional) and pooled Ridge+LGBM hybrid on target-city folds."""
    target_city = str(city_id).strip().lower()
    pooled_ts = pd.to_datetime(pooled_feat_df["forecast_issue_time_utc"], utc=True)
    pooled_target_ts = pd.to_datetime(pooled_feat_df["target_time_utc"], utc=True)
    feat_ts = pd.to_datetime(feat_df["forecast_issue_time_utc"], utc=True)

    target_pooled = (
        pooled_feat_df.loc[pooled_feat_df["city_id"] == target_city]
        .drop_duplicates(subset=["forecast_issue_time_utc"], keep="last")
        .set_index("forecast_issue_time_utc")
    )

    fold_slices: list[tuple[pd.DataFrame, pd.DataFrame, np.ndarray, np.ndarray | None]] = []
    for fold in folds:
        fold_train_end_utc = feat_ts.iloc[fold.train_idx].max()
        val_target_df = feat_df.iloc[fold.val_idx]
        val_ts = feat_ts.iloc[fold.val_idx]
        val_start_utc = val_ts.min()

        train_mask = (pooled_ts <= fold_train_end_utc) & (pooled_target_ts < val_start_utc)
        train_pooled = pooled_feat_df.loc[train_mask]
        val_pooled = target_pooled.reindex(val_ts).reset_index()

        if train_pooled.empty or val_pooled[TARGET_COL].isna().any():
            logger.warning(
                "Skipping pooled CV candidates for %s: fold %d lacks aligned rows.",
                city_id,
                fold.fold_id,
            )
            return {}

        y_true = val_target_df[TARGET_COL].to_numpy(dtype=float)
        y_cams = val_target_df[CAMS_COL].to_numpy(dtype=float) if has_cams else None
        fold_slices.append((train_pooled, val_pooled, y_true, y_cams))

    results: dict[str, dict[str, Any]] = {}
    for cand_name in ("pooled_ridge_plus_regional", "pooled_ridge_lgbm_hybrid"):
        oof_true: list[np.ndarray] = []
        oof_pred: list[np.ndarray] = []
        oof_cams: list[np.ndarray] = []
        for train_pooled, val_pooled, y_true, y_cams in fold_slices:
            if cand_name == "pooled_ridge_plus_regional":
                fold_cols = _finite_feature_cols(train_pooled, pooled_feature_cols)
                mdl: Any = RidgeBaseline(alpha=10.0, feature_cols=fold_cols)
            else:
                mdl = RidgeLGBMHybridForecaster(
                    ridge_alpha=10.0,
                    lgbm_params=lgbm_params,
                    feature_cols=pooled_feature_cols,
                )
            mdl.fit(train_pooled, train_pooled[TARGET_COL])
            oof_true.append(y_true)
            oof_pred.append(np.asarray(mdl.predict(val_pooled), dtype=float))
            if has_cams and y_cams is not None:
                oof_cams.append(y_cams)
        y_true_all = np.concatenate(oof_true)
        y_pred_all = np.concatenate(oof_pred)
        y_cams_all = np.concatenate(oof_cams) if has_cams else None
        results[cand_name] = {
            "metrics": compute_metrics(y_true_all, y_pred_all, y_cams=y_cams_all),
            "oof_true": y_true_all,
            "oof_pred": y_pred_all,
        }
    return results


def _calibrate_conformal_and_aci(
    oof_true: np.ndarray,
    oof_pred: np.ndarray,
    fold_sizes: list[int],
    *,
    aci_gamma: float = 0.05,
) -> dict[str, Any]:
    """Compute both SplitConformal and leak-free OOF AdaptiveConformal (ACI) intervals."""
    yt_all = np.asarray(oof_true, dtype=float)
    yp_all = np.asarray(oof_pred, dtype=float)
    split = SplitConformalInterval(alphas=(0.20, 0.10)).fit(yt_all, yp_all)
    split_q80 = float(split.quantiles_[0.20])
    split_q90 = max(split_q80, float(split.quantiles_[0.10]))

    # Slice OOF predictions into chronological fold segments for leak-free Split vs ACI eval.
    segments: list[tuple[np.ndarray, np.ndarray]] = []
    offset = 0
    for sz in fold_sizes:
        seg_t = yt_all[offset : offset + sz]
        seg_p = yp_all[offset : offset + sz]
        offset += sz
        mask = np.isfinite(seg_t) & np.isfinite(seg_p)
        if np.any(mask):
            segments.append((seg_t[mask], seg_p[mask]))

    aci_80 = AdaptiveConformalInterval(alpha=0.20, gamma=float(aci_gamma))
    aci_90 = AdaptiveConformalInterval(alpha=0.10, gamma=float(aci_gamma))

    oof_split_cov90 = float("nan")
    oof_aci_cov90 = float("nan")

    if len(segments) >= 2:
        seed_t, seed_p = segments[0]
        aci_80.fit(seed_t, seed_p)
        aci_90.fit(seed_t, seed_p)
        seen_t: list[np.ndarray] = [seed_t]
        seen_p: list[np.ndarray] = [seed_p]
        eval_t_parts: list[np.ndarray] = []
        split_lo90_parts: list[np.ndarray] = []
        split_hi90_parts: list[np.ndarray] = []
        aci_lo90_parts: list[np.ndarray] = []
        aci_hi90_parts: list[np.ndarray] = []

        for seg_t, seg_p in segments[1:]:
            s_cal = SplitConformalInterval(alphas=(0.20, 0.10)).fit(
                np.concatenate(seen_t), np.concatenate(seen_p)
            )
            s_iv = s_cal.predict(seg_p)
            split_lo90_parts.append(s_iv["pred_lower_90"].to_numpy(dtype=float))
            split_hi90_parts.append(s_iv["pred_upper_90"].to_numpy(dtype=float))

            aci_80.predict_and_update_batch(seg_t, seg_p)
            a90_df = aci_90.predict_and_update_batch(seg_t, seg_p)
            aci_lo90_parts.append(a90_df["pred_lower"].to_numpy(dtype=float))
            aci_hi90_parts.append(a90_df["pred_upper"].to_numpy(dtype=float))

            eval_t_parts.append(seg_t)
            seen_t.append(seg_t)
            seen_p.append(seg_p)

        eval_t = np.concatenate(eval_t_parts)
        oof_split_cov90 = float(
            compute_interval_coverage(
                eval_t, np.concatenate(split_lo90_parts), np.concatenate(split_hi90_parts)
            )["empirical_coverage"]
        )
        oof_aci_cov90 = float(
            compute_interval_coverage(
                eval_t, np.concatenate(aci_lo90_parts), np.concatenate(aci_hi90_parts)
            )["empirical_coverage"]
        )
    else:
        finite = np.isfinite(yt_all) & np.isfinite(yp_all)
        yt_f = yt_all[finite]
        yp_f = yp_all[finite]
        if len(yt_f) >= 4:
            mid = len(yt_f) // 2
            aci_80.fit(yt_f[:mid], yp_f[:mid])
            aci_90.fit(yt_f[:mid], yp_f[:mid])
            s_cal = SplitConformalInterval(alphas=(0.20, 0.10)).fit(yt_f[:mid], yp_f[:mid])
            s_iv = s_cal.predict(yp_f[mid:])
            aci_80.predict_and_update_batch(yt_f[mid:], yp_f[mid:])
            a90_df = aci_90.predict_and_update_batch(yt_f[mid:], yp_f[mid:])
            oof_split_cov90 = float(
                compute_interval_coverage(
                    yt_f[mid:],
                    s_iv["pred_lower_90"].to_numpy(dtype=float),
                    s_iv["pred_upper_90"].to_numpy(dtype=float),
                )["empirical_coverage"]
            )
            oof_aci_cov90 = float(
                compute_interval_coverage(
                    yt_f[mid:],
                    a90_df["pred_lower"].to_numpy(dtype=float),
                    a90_df["pred_upper"].to_numpy(dtype=float),
                )["empirical_coverage"]
            )
        else:
            aci_80.fit(yt_f, yp_f)
            aci_90.fit(yt_f, yp_f)
            s_iv = split.predict(yp_f)
            cov = float(
                compute_interval_coverage(
                    yt_f,
                    s_iv["pred_lower_90"].to_numpy(dtype=float),
                    s_iv["pred_upper_90"].to_numpy(dtype=float),
                )["empirical_coverage"]
            )
            oof_split_cov90 = cov
            oof_aci_cov90 = cov

    aci_q80 = float(aci_80.current_radius())
    aci_q90 = max(aci_q80, float(aci_90.current_radius()))

    use_aci = (
        math.isfinite(oof_aci_cov90)
        and math.isfinite(oof_split_cov90)
        and abs(oof_aci_cov90 - 0.90) < abs(oof_split_cov90 - 0.90)
        and aci_q80 > 0.0
        and aci_q90 > 0.0
    )
    q80 = aci_q80 if use_aci else split_q80
    q90 = max(q80, aci_q90 if use_aci else split_q90)

    finite_mask = np.isfinite(yt_all) & np.isfinite(yp_all)
    abs_residuals = np.abs(yt_all[finite_mask] - yp_all[finite_mask])
    cal_residuals = [float(r) for r in abs_residuals[-ACI_CAL_RESIDUAL_WINDOW:]]

    return {
        "q80": float(q80),
        "q90": float(q90),
        "n_calib": int(split.n_calib_),
        "split_q80": float(split_q80),
        "split_q90": float(split_q90),
        "method": "aci" if use_aci else "split",
        "aci": {
            "enabled": True,
            "gamma": float(aci_gamma),
            "alpha_t_80": float(aci_80.alpha_t),
            "alpha_t_90": float(aci_90.alpha_t),
            "q80": float(aci_q80),
            "q90": float(aci_q90),
            "oof_split_coverage_90": float(oof_split_cov90),
            "oof_aci_coverage_90": float(oof_aci_cov90),
            "cal_residuals": cal_residuals,
        },
    }


def _serialize_ridge(model: RidgeBaseline) -> dict[str, Any]:
    """Extract pickle-free median-imputer + standard-scaler + Ridge parameters."""
    pipe = model.pipeline
    imputer = pipe.named_steps["imputer"]
    scaler = pipe.named_steps["scaler"]
    ridge = pipe.named_steps["ridge"]
    stats = np.asarray(imputer.statistics_, dtype=float)
    kept = [c for c, s in zip(model.feature_cols or [], stats, strict=True) if np.isfinite(s)]
    return {
        "columns": kept,
        "medians": stats[np.isfinite(stats)].tolist(),
        "mean": np.asarray(scaler.mean_, dtype=float).tolist(),
        "scale": np.asarray(scaler.scale_, dtype=float).tolist(),
        "coef": np.asarray(ridge.coef_, dtype=float).tolist(),
        "intercept": float(ridge.intercept_),
    }


# --------------------------------------------------------------------------- training


@dataclass
class ChampionResult:
    """A refitted champion plus everything needed to export and explain it."""

    city_id: str
    horizon_h: int
    champion: str
    model: Any
    feature_columns: list[str]
    metadata: dict[str, Any] = field(default_factory=dict)


def train_champion(
    raw_df: pd.DataFrame,
    *,
    city_id: str,
    horizon_h: int,
    n_splits: int = 3,
    lgbm_params: dict[str, Any] | None = None,
    pooled_raw_df: pd.DataFrame | None = None,
    aci_gamma: float = 0.05,
) -> ChampionResult:
    """Cross-validate every servable candidate, refit the best on all data, calibrate intervals."""
    feat_df = select_trainable_rows(build_features(raw_df, horizon_h=horizon_h, include_target=True))
    if feat_df.empty:
        raise RuntimeError(f"No trainable rows for {city_id} +{horizon_h}h.")
    feature_cols = get_feature_columns(feat_df, include_cams=True)
    has_cams = CAMS_COL in feat_df.columns and feat_df[CAMS_COL].notna().all()
    folds = list(expanding_window_splits(feat_df, n_splits=n_splits, gap_hours=horizon_h))
    if not folds:
        raise RuntimeError(f"No CV folds for {city_id} +{horizon_h}h.")

    factories = build_model_factories(feature_cols, has_cams=has_cams, lgbm_params=lgbm_params)
    cv = cross_validate_models(feat_df, folds, factories, has_cams=has_cams)

    pooled_feat_df = pd.DataFrame()
    pooled_feature_cols: list[str] = []
    pooled_cities: list[str] = []
    if (
        pooled_raw_df is not None
        and not pooled_raw_df.empty
        and "city_id" in pooled_raw_df.columns
        and int(pooled_raw_df["city_id"].astype(str).str.strip().str.lower().nunique()) >= 2
    ):
        pooled_feat_df, pooled_feature_cols, pooled_cities = _build_pooled_feature_frame(
            raw_df,
            pooled_raw_df,
            city_id=city_id,
            horizon_h=horizon_h,
            target_feat_cols=feature_cols,
        )
        if not pooled_feat_df.empty:
            pooled_cv = _cross_validate_pooled_candidates(
                feat_df,
                folds,
                pooled_feat_df,
                pooled_feature_cols,
                city_id=city_id,
                has_cams=has_cams,
                lgbm_params=lgbm_params,
            )
            cv.update(pooled_cv)

    ranked = sorted(
        (name for name in cv if math.isfinite(float(cv[name]["metrics"]["mae"]))),
        key=lambda n: float(cv[n]["metrics"]["mae"]),
    )
    champion = ranked[0]

    is_pooled_winner = champion in POOLED_CANDIDATES
    if champion == "pooled_ridge_plus_regional":
        full_pooled_cols = _finite_feature_cols(pooled_feat_df, pooled_feature_cols)
        model: Any = RidgeBaseline(alpha=10.0, feature_cols=full_pooled_cols)
        model.fit(pooled_feat_df, pooled_feat_df[TARGET_COL])
        final_feature_cols = list(full_pooled_cols)
        fit_df = pooled_feat_df
    elif champion == "pooled_ridge_lgbm_hybrid":
        model = RidgeLGBMHybridForecaster(
            ridge_alpha=10.0,
            lgbm_params=lgbm_params,
            feature_cols=pooled_feature_cols,
        )
        model.fit(pooled_feat_df, pooled_feat_df[TARGET_COL])
        final_feature_cols = list(model.kept_feature_cols_)
        fit_df = pooled_feat_df
    else:
        model = factories[champion]()
        model.fit(feat_df, feat_df[TARGET_COL])
        final_feature_cols = list(feature_cols)
        fit_df = feat_df

    fold_sizes = [int(len(f.val_idx)) for f in folds]
    conformal_meta = _calibrate_conformal_and_aci(
        cv[champion]["oof_true"],
        cv[champion]["oof_pred"],
        fold_sizes,
        aci_gamma=aci_gamma,
    )

    ts = pd.to_datetime(fit_df["forecast_issue_time_utc"], utc=True)
    metadata: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "city_id": city_id,
        "horizon_h": int(horizon_h),
        "champion": champion,
        "display_name": DISPLAY_NAMES.get(champion, champion),
        "training_regime": "multicity_pooled" if is_pooled_winner else "single_city",
        "ranking": ranked,
        "cv": {name: cv[name]["metrics"] for name in cv},
        "cv_n_folds": len(folds),
        "conformal": conformal_meta,
        "n_train_rows": int(len(fit_df)),
        "train_start_utc": ts.min().isoformat(),
        "train_end_utc": ts.max().isoformat(),
        "target_source": describe_target_source(raw_df),
        "trained_at_utc": datetime.now(UTC).replace(microsecond=0).isoformat(),
        "git_commit": _git_commit(),
    }
    if is_pooled_winner:
        metadata["pooled_cities"] = sorted(pooled_cities)

    logger.info(
        "%s +%dh champion=%s MAE=%.2f (ranking: %s)",
        city_id,
        horizon_h,
        champion,
        cv[champion]["metrics"]["mae"],
        ", ".join(f"{n}={cv[n]['metrics']['mae']:.2f}" for n in ranked),
    )
    return ChampionResult(city_id, int(horizon_h), champion, model, final_feature_cols, metadata)


# --------------------------------------------------------------------------- export / load


def _model_subdir(root: Path, city_id: str, horizon_h: int) -> Path:
    return Path(root) / city_id / f"h{int(horizon_h)}"


def export_champion(result: ChampionResult, model_root: str | Path) -> Path:
    """Write ``model.json`` (+ ``model.lgb.txt``) for one champion; returns its folder."""
    import lightgbm

    out = _model_subdir(Path(model_root), result.city_id, result.horizon_h)
    out.mkdir(parents=True, exist_ok=True)
    for stale in out.glob("model.*"):
        stale.unlink()

    meta = dict(result.metadata)
    meta["feature_columns"] = list(result.feature_columns)
    meta["library_versions"] = {"lightgbm": lightgbm.__version__, "pandas": pd.__version__}

    model = result.model
    if isinstance(model, LightGBMForecaster):
        meta["model_kind"] = "lightgbm"
        meta["target_mode"] = model.mode
        meta["feature_columns"] = list(model.feature_cols)
        meta["required_columns"] = [
            c for c in meta["feature_columns"] if not _is_optional_or_auto_column(c)
        ]
        model.model.booster_.save_model(str(out / "model.lgb.txt"))
    elif isinstance(model, RidgeLGBMHybridForecaster):
        if model.ridge_model_ is None or not model.kept_feature_cols_:
            raise ValueError("Cannot export an unfitted RidgeLGBMHybridForecaster.")
        has_booster = bool(
            model.residual_model_ is not None and float(model.shrinkage_weight_) > 0.0
        )
        kept_cols = list(model.kept_feature_cols_)
        meta["model_kind"] = "ridge_lgbm_hybrid"
        meta["feature_columns"] = kept_cols
        meta["required_columns"] = [
            c for c in kept_cols if not _is_optional_or_auto_column(c)
        ]
        meta["ridge"] = _serialize_ridge(model.ridge_model_)
        meta["hybrid"] = {
            "shrinkage_weight": float(model.shrinkage_weight_),
            "has_residual_booster": has_booster,
            "lgbm_columns": kept_cols,
        }
        if has_booster:
            model.residual_model_.booster_.save_model(str(out / "model.lgb.txt"))
    elif result.champion in {"ridge", "pooled_ridge_plus_regional"} or isinstance(
        model, RidgeBaseline
    ):
        meta["model_kind"] = "ridge"
        meta["feature_columns"] = list(model.feature_cols)
        meta["required_columns"] = [
            c for c in meta["feature_columns"] if not _is_optional_or_auto_column(c)
        ]
        meta["ridge"] = _serialize_ridge(model)
    elif result.champion in COLUMN_MODELS:
        meta["model_kind"] = "column"
        meta["source_columns"] = list(COLUMN_MODELS[result.champion])
        meta["feature_columns"] = list(COLUMN_MODELS[result.champion])
        meta["required_columns"] = list(COLUMN_MODELS[result.champion][:1])
    else:  # pragma: no cover - every factory is covered above
        raise ValueError(f"Cannot export champion {result.champion!r}.")

    (out / "model.json").write_text(json.dumps(_json_safe(meta), indent=2) + "\n", encoding="utf-8")
    return out


class RegistryModel:
    """A champion loaded from ``model.json`` (+ LightGBM text); no pickle involved."""

    def __init__(self, metadata: dict[str, Any], booster: Any | None = None, revision: str | None = None):
        self.metadata = metadata
        self.booster = booster
        self.revision = revision

    @classmethod
    def load(cls, folder: str | Path, revision: str | None = None) -> RegistryModel:
        folder = Path(folder)
        meta = json.loads((folder / "model.json").read_text(encoding="utf-8"))
        if int(meta.get("schema_version", 0)) != SCHEMA_VERSION:
            raise ValueError(f"Unsupported registry schema {meta.get('schema_version')!r} in {folder}.")
        booster = None
        lgb_path = folder / "model.lgb.txt"
        kind = meta["model_kind"]
        if kind == "lightgbm" or (kind == "ridge_lgbm_hybrid" and lgb_path.exists()):
            import lightgbm as lgb

            booster = lgb.Booster(model_file=str(lgb_path))
        return cls(meta, booster=booster, revision=revision)

    @property
    def name(self) -> str:
        """Short identifier stored with each prediction, e.g. ``lgbm_cams_residual@2026-12-15``."""
        trained = str(self.metadata.get("trained_at_utc", ""))[:10]
        tag = f"{self.metadata['champion']}@{trained}"
        return f"{tag}+{self.revision[:7]}" if self.revision else tag

    def _prepare_frame(self, df: pd.DataFrame) -> pd.DataFrame:
        """Auto-fill missing ``city_is_<cid>`` indicators using ``city_id``."""
        feats = self.metadata.get("feature_columns", [])
        missing_city_cols = [c for c in feats if c.startswith("city_is_") and c not in df.columns]
        if not missing_city_cols:
            return df
        out = df.copy()
        target_city = str(self.metadata.get("city_id", "")).strip().lower()
        if "city_id" in out.columns and out["city_id"].notna().all():
            row_cities = out["city_id"].astype(str).str.strip().str.lower()
            for col in missing_city_cols:
                suffix = col[len("city_is_") :].strip().lower()
                out[col] = (row_cities == suffix).astype(float)
        else:
            for col in missing_city_cols:
                suffix = col[len("city_is_") :].strip().lower()
                out[col] = 1.0 if (target_city and suffix == target_city) else 0.0
        return out

    def missing_required(self, df: pd.DataFrame) -> list[str]:
        return [c for c in self.metadata.get("required_columns", []) if c not in df.columns]

    def _predict_ridge_raw(self, x: pd.DataFrame) -> np.ndarray:
        r = self.metadata["ridge"]
        xm = x.reindex(columns=r["columns"]).to_numpy(dtype=float, copy=True)
        xm[~np.isfinite(xm)] = np.nan
        medians = np.asarray(r["medians"], dtype=float)
        xm = np.where(np.isnan(xm), medians, xm)
        z = (xm - np.asarray(r["mean"], dtype=float)) / np.asarray(r["scale"], dtype=float)
        return np.asarray(z @ np.asarray(r["coef"], dtype=float) + float(r["intercept"]), dtype=float)

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        """Point forecasts (µg/m³, clipped at 0). Missing optional columns are passed as NaN."""
        missing = self.missing_required(df)
        if missing:
            raise KeyError(f"Missing required feature columns: {missing}")
        kind = self.metadata["model_kind"]
        if kind == "column":
            for col in self.metadata["source_columns"]:
                if col in df.columns:
                    return np.clip(df[col].to_numpy(dtype=float), 0.0, None)
            raise KeyError(f"None of {self.metadata['source_columns']} present.")
        work = self._prepare_frame(df)
        x = work.reindex(columns=self.metadata["feature_columns"]).astype(float)
        if kind == "lightgbm":
            raw = np.asarray(self.booster.predict(x), dtype=float)
            if self.metadata.get("target_mode") == "cams_residual":
                raw = work[CAMS_COL].to_numpy(dtype=float) + raw
            return np.clip(raw, 0.0, None)
        if kind == "ridge":
            return np.clip(self._predict_ridge_raw(x), 0.0, None)
        if kind == "ridge_lgbm_hybrid":
            raw = self._predict_ridge_raw(x)
            hybrid = self.metadata.get("hybrid") or {}
            w = float(hybrid.get("shrinkage_weight", 0.0))
            has_booster = bool(hybrid.get("has_residual_booster", False))
            if has_booster and w > 0.0 and self.booster is not None:
                lgb_cols = list(hybrid.get("lgbm_columns") or self.metadata["feature_columns"])
                x_lgb = work.reindex(columns=lgb_cols).astype(float)
                x_lgb = x_lgb.replace([np.inf, -np.inf], np.nan)
                lgb_pred = np.asarray(self.booster.predict(x_lgb), dtype=float).reshape(-1)
                raw = raw + w * lgb_pred
            return np.clip(raw, 0.0, None)
        raise ValueError(f"Unknown model_kind {kind!r}.")

    def conformal_halfwidths(self) -> tuple[float, float]:
        """Static calibrated ``(q80, q90)`` half-widths stored in ``model.json``."""
        conf = self.metadata["conformal"]
        q80 = float(conf["q80"])
        q90 = max(q80, float(conf["q90"]))
        return q80, q90

    def effective_interval_halfwidths(
        self,
        recent_true: Sequence[float] | None = None,
        recent_pred: Sequence[float] | None = None,
    ) -> tuple[float, float]:
        """Return ``(q80, q90)`` half-widths, adapting online with ACI when reconciled pairs exist."""
        static_q80, static_q90 = self.conformal_halfwidths()
        if recent_true is None or recent_pred is None:
            return static_q80, static_q90
        aci_meta = self.metadata.get("conformal", {}).get("aci")
        if not isinstance(aci_meta, dict) or not aci_meta.get("enabled", True):
            return static_q80, static_q90
        cal_residuals = aci_meta.get("cal_residuals")
        if not cal_residuals:
            return static_q80, static_q90

        yt = np.asarray(recent_true, dtype=float).reshape(-1)
        yp = np.asarray(recent_pred, dtype=float).reshape(-1)
        if yt.shape != yp.shape:
            raise ValueError(
                f"recent_true and recent_pred must have equal length, got {yt.shape} and {yp.shape}."
            )
        mask = np.isfinite(yt) & np.isfinite(yp)
        if not np.any(mask):
            return static_q80, static_q90

        seed_res = [
            float(r) for r in cal_residuals if math.isfinite(float(r)) and float(r) >= 0.0
        ]
        if not seed_res:
            return static_q80, static_q90

        gamma = float(aci_meta.get("gamma", 0.05))
        aci_80 = AdaptiveConformalInterval(alpha=0.20, gamma=gamma)
        aci_90 = AdaptiveConformalInterval(alpha=0.10, gamma=gamma)
        for r in seed_res[-aci_80.window :]:
            aci_80.residuals_.append(r)
            aci_90.residuals_.append(r)

        aci_80.predict_and_update_batch(yt[mask], yp[mask])
        aci_90.predict_and_update_batch(yt[mask], yp[mask])
        q80 = float(aci_80.current_radius())
        q90 = max(q80, float(aci_90.current_radius()))
        return q80, q90

    def intervals(
        self,
        y_pred: np.ndarray,
        *,
        recent_true: Sequence[float] | None = None,
        recent_pred: Sequence[float] | None = None,
    ) -> pd.DataFrame:
        """Conformal 80% / 90% bands from OOF residuals (optionally online-adapted via ACI)."""
        q80, q90 = self.effective_interval_halfwidths(
            recent_true=recent_true, recent_pred=recent_pred
        )
        y = np.clip(np.asarray(y_pred, dtype=float), 0.0, None)
        return pd.DataFrame(
            {
                "pred_lower_80": np.clip(y - q80, 0.0, None),
                "pred_upper_80": y + q80,
                "pred_lower_90": np.clip(y - q90, 0.0, None),
                "pred_upper_90": y + q90,
            }
        )


def load_registry_index(model_root: str | Path) -> dict[str, Any] | None:
    """Load ``registry.json`` from ``model_root`` if present."""
    path = Path(model_root) / "registry.json"
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def load_registry_model(model_root: str | Path | None, city_id: str, horizon_h: int) -> RegistryModel | None:
    """Load the champion for ``(city_id, horizon_h)`` if the registry folder has one."""
    if model_root is None:
        return None
    root = Path(model_root)
    folder = _model_subdir(root, city_id, horizon_h)
    if not (folder / "model.json").exists():
        return None
    rev_file = root / REVISION_FILE
    revision = rev_file.read_text(encoding="utf-8").strip() if rev_file.exists() else None
    return RegistryModel.load(folder, revision=revision)


def write_registry_index(model_root: str | Path) -> dict[str, Any]:
    """Write ``registry.json`` and a model card ``README.md`` describing every exported model."""
    root = Path(model_root)
    entries: dict[str, dict[str, Any]] = {}
    for meta_path in sorted(root.glob("*/h*/model.json")):
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        cv = meta.get("cv", {})
        entries.setdefault(meta["city_id"], {})[str(meta["horizon_h"])] = {
            "path": meta_path.parent.relative_to(root).as_posix(),
            "champion": meta["champion"],
            "model_kind": meta["model_kind"],
            "cv_mae": cv.get(meta["champion"], {}).get("mae"),
            "raw_cams_cv_mae": cv.get("raw_cams", {}).get("mae"),
            "persistence_cv_mae": cv.get("persistence", {}).get("mae"),
            "interval_80_halfwidth": meta.get("conformal", {}).get("q80"),
            "n_train_rows": meta.get("n_train_rows"),
            "train_start_utc": meta.get("train_start_utc"),
            "train_end_utc": meta.get("train_end_utc"),
            "trained_at_utc": meta.get("trained_at_utc"),
            "target_source": meta.get("target_source"),
        }
    index = {"schema_version": SCHEMA_VERSION, "updated_at_utc": datetime.now(UTC).replace(microsecond=0).isoformat(), "models": entries}
    (root / "registry.json").write_text(json.dumps(_json_safe(index), indent=2) + "\n", encoding="utf-8")
    (root / "README.md").write_text(_model_card(index), encoding="utf-8")
    return index


def _fmt(v: Any) -> str:
    return "–" if v is None else f"{float(v):.2f}"


def _model_card(index: dict[str, Any]) -> str:
    rows = []
    for city, by_h in index["models"].items():
        for h, e in sorted(by_h.items(), key=lambda kv: int(kv[0])):
            rows.append(
                f"| {city} | +{h}h | {DISPLAY_NAMES.get(e['champion'], e['champion'])} | {_fmt(e['cv_mae'])} "
                f"| {_fmt(e['raw_cams_cv_mae'])} | {_fmt(e['persistence_cv_mae'])} | ±{_fmt(e['interval_80_halfwidth'])} "
                f"| {e['n_train_rows']} | {str(e['train_start_utc'])[:10]} → {str(e['train_end_utc'])[:10]} |"
            )
    table = "\n".join(rows) or "| – | – | – | – | – | – | – | – | – |"
    kinds = {e["model_kind"] for by_h in index["models"].values() for e in by_h.values()}
    extra_tags = "".join(
        f"- {k}\n" for k in sorted(kinds & {"lightgbm", "ridge", "ridge_lgbm_hybrid"})
    )
    return f"""---
license: mit
tags:
- air-quality
- pm2.5
- time-series-forecasting
- thailand
{extra_tags}---

# Thailand hourly PM2.5 forecast models

Champion models for forecasting the hourly PM2.5 measured by Thai Pollution Control
Department ground stations (city median) 6 and 24 hours ahead. Served every hour by the
GitHub Actions job in the source repository.

Each city/horizon folder holds `model.json` (features, cross-validation results,
calibrated interval widths, training window) and, for LightGBM, `model.lgb.txt` in
LightGBM's text format. **No pickle files**: nothing here executes code when loaded.

The champion is the lowest out-of-fold MAE among persistence, seasonal naive, raw CAMS,
ridge and two LightGBM variants (expanding-window CV with a gap equal to the horizon).

| City | Horizon | Champion | CV MAE (µg/m³) | Raw CAMS MAE | Persistence MAE | 80% band | Train rows | Training window |
|---|---|---|---|---|---|---|---|---|
{table}

Updated {index['updated_at_utc']}. Limits: short training history (weeks, not years); no
burning-season data unless stated by the training window; forecasts are a city-wide median,
not a street-level value; not an official advisory.
"""


# --------------------------------------------------------------------------- hub


def push_registry(
    model_root: str | Path,
    repo_id: str,
    *,
    token: str | None = None,
    private: bool = False,
    commit_message: str = "Update PM2.5 champion models",
) -> str:
    """Create the model repo if needed and upload the registry folder. Returns the commit URL."""
    root = Path(model_root)
    if not any(root.glob("*/h*/model.json")):
        # Pushing an empty folder would publish an index that lists no models.
        raise FileNotFoundError(f"No exported models under {root}; nothing to publish.")
    if not (root / "registry.json").exists():
        write_registry_index(root)
    from huggingface_hub import HfApi

    api = HfApi(token=token or os.getenv("HF_TOKEN"))
    api.create_repo(repo_id=repo_id, repo_type="model", private=private, exist_ok=True)
    info = api.upload_folder(
        folder_path=str(root),
        repo_id=repo_id,
        repo_type="model",
        commit_message=commit_message,
        allow_patterns=["registry.json", "README.md", "*/h*/model.json", "*/h*/model.lgb.txt"],
        ignore_patterns=[REVISION_FILE],
    )
    return str(getattr(info, "commit_url", info))


def pull_registry(
    repo_id: str,
    model_root: str | Path,
    *,
    revision: str | None = None,
    token: str | None = None,
) -> str:
    """Download the registry into ``model_root``; returns the commit sha that was fetched."""
    from huggingface_hub import HfApi, snapshot_download

    root = Path(model_root)
    root.mkdir(parents=True, exist_ok=True)
    tok = token or os.getenv("HF_TOKEN") or None
    sha = HfApi(token=tok).model_info(repo_id, revision=revision).sha
    snapshot_download(
        repo_id=repo_id,
        repo_type="model",
        revision=sha,
        local_dir=str(root),
        token=tok,
        allow_patterns=["registry.json", "README.md", "*/h*/model.json", "*/h*/model.lgb.txt"],
    )
    (root / REVISION_FILE).write_text(f"{sha}\n", encoding="utf-8")
    return str(sha)


# --------------------------------------------------------------------------- CLI


def _load_pooled_raw_df(data_dir: Path) -> pd.DataFrame | None:
    """Load all available city parquets in ``data_dir`` for multi-city pooled training."""
    if not data_dir.exists():
        return None
    frames: list[pd.DataFrame] = []
    for path in sorted(data_dir.glob("*.parquet")):
        df = pd.read_parquet(path)
        if df.empty or "pm2_5" not in df.columns:
            continue
        if "city_id" not in df.columns:
            df = df.copy()
            df["city_id"] = path.stem
        frames.append(df)
    if not frames:
        return None
    pooled = pd.concat(frames, ignore_index=True)
    if int(pooled["city_id"].astype(str).str.strip().str.lower().nunique()) < 2:
        return None
    return pooled


def _cmd_train(args: argparse.Namespace) -> int:
    from pm25_ops.config import active_city_ids

    data_dir = Path(args.data_dir)
    pooled_raw_df = None if getattr(args, "no_pooled", False) else _load_pooled_raw_df(data_dir)

    for city in args.cities or active_city_ids():
        path = data_dir / f"{city}.parquet"
        if not path.exists() and args.skip_missing:
            # A newly added city with no history yet keeps serving the fallback.
            print(f"{city}: no dataset at {path}; skipped")
            continue
        if not path.exists():
            raise FileNotFoundError(
                f"{path} not found. Build it with `python -m pm25_ops.ingestion.stations build-dataset --city {city}`."
            )
        raw = pd.read_parquet(path)
        n_target = int(raw["pm2_5"].notna().sum()) if "pm2_5" in raw.columns else 0
        if n_target < args.min_target_hours:
            # Keep whatever model is already published for this city rather than train on too little.
            print(f"{city}: only {n_target} target hours (< {args.min_target_hours}); skipped")
            continue
        for h in args.horizons:
            result = train_champion(
                raw,
                city_id=city,
                horizon_h=int(h),
                n_splits=args.n_splits,
                pooled_raw_df=pooled_raw_df,
            )
            folder = export_champion(result, args.model_dir)
            print(f"{city} +{h}h -> {result.champion} ({folder})")
    if not any(Path(args.model_dir).glob("*/h*/model.json")):
        print("No model trained or present; registry index not written.")
        return 0
    index = write_registry_index(args.model_dir)
    print(json.dumps(index["models"], indent=2))
    return 0


def _cmd_push(args: argparse.Namespace) -> int:
    write_registry_index(args.model_dir)
    print(push_registry(args.model_dir, args.repo_id, private=args.private))
    return 0


def _cmd_pull(args: argparse.Namespace) -> int:
    print(pull_registry(args.repo_id, args.model_dir, revision=args.revision))
    return 0


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="PM2.5 champion model registry (Hugging Face Hub).")
    sub = parser.add_subparsers(dest="command", required=True)

    train = sub.add_parser("train", help="Train and export champions from processed datasets.")
    train.add_argument(
        "--cities", nargs="+", default=None, help="Default: every city marked active in configs/cities.yaml."
    )
    train.add_argument("--horizons", nargs="+", type=int, default=[6, 24])
    train.add_argument("--data-dir", default=str(DEFAULT_DATA_DIR))
    train.add_argument("--model-dir", default=str(DEFAULT_MODEL_DIR))
    train.add_argument("--n-splits", type=int, default=3)
    train.add_argument(
        "--min-target-hours",
        type=int,
        default=24 * 21,
        help="Skip a city with fewer hours of ground truth (default: 504 = 3 weeks).",
    )
    train.add_argument(
        "--skip-missing",
        action="store_true",
        help="Skip a city without a processed dataset instead of failing.",
    )
    train.add_argument(
        "--no-pooled",
        action="store_true",
        help="Disable multi-city pooled candidates and evaluate single-city models only.",
    )
    train.set_defaults(func=_cmd_train)

    push = sub.add_parser("push", help="Upload the registry folder to a Hugging Face model repo.")
    push.add_argument("--repo-id", required=True)
    push.add_argument("--model-dir", default=str(DEFAULT_MODEL_DIR))
    push.add_argument("--private", action="store_true")
    push.set_defaults(func=_cmd_push)

    pull = sub.add_parser("pull", help="Download the registry from a Hugging Face model repo.")
    pull.add_argument("--repo-id", required=True)
    pull.add_argument("--model-dir", default=str(DEFAULT_MODEL_DIR))
    pull.add_argument("--revision", default=None)
    pull.set_defaults(func=_cmd_pull)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    try:
        from huggingface_hub.utils import disable_progress_bars

        disable_progress_bars()  # one line per file per hourly run would flood the CI log
    except ImportError:
        pass
    args = parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = [
    "ChampionResult",
    "RegistryModel",
    "export_champion",
    "load_registry_index",
    "load_registry_model",
    "pull_registry",
    "push_registry",
    "train_champion",
    "write_registry_index",
]
