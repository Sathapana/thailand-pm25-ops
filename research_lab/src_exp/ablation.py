"""7-city causal ablation study and online Adaptive Conformal Inference (ACI) validation.

Provides:
  - ``LightGBMDeltaForecaster``: always-available LightGBM persistence-delta regressor
    with Huber objective (``alpha=5.0``) and chronological in-fold early stopping.
  - ``compute_oof_aci_coverage_90``: strictly causal out-of-fold comparison between
    static ``SplitConformalInterval`` and online ``AdaptiveConformalInterval`` (ACI).
  - ``run_7city_ablation``: multi-city causal ablation harness isolating multi-city
    pooling, causal regional features, Ridge+LGBM residual hybrid, persistence-delta
    GBDTs, and optional GPU XGBoost/CatBoost arms against exact single-city production
    champions on identical expanding-window folds.
"""

from __future__ import annotations

import importlib.util
import logging
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd

from pm25_ops.features.pipeline import CAMS_COL, TARGET_COL, get_feature_columns
from pm25_ops.modeling.baselines import RidgeBaseline, compute_metrics
from pm25_ops.modeling.conformal import (
    AdaptiveConformalInterval,
    SplitConformalInterval,
    compute_interval_coverage,
)
from pm25_ops.modeling.train import build_model_factories, expanding_window_splits

from .drive_sync import WorkspacePaths, sync_results_to_drive
from .eval_harness import (
    THAI_PCD_RED_LIMIT,
    _binary_f1_at,
    _evaluate_candidate_on_folds,
    _prepare_estimator,
    _trainable_row_mask,
)
from .gpu_models import (
    REGIONAL_FEATURE_COLUMNS,
    CatBoostForecaster,
    RidgeResidualHybridForecaster,
    XGBoostForecaster,
    _build_per_city_features,
    _chronological_tail_split,
    _compute_target_array,
    _reconstruct_predictions,
    _resolve_effective_mode,
    _resolve_feature_columns,
    build_multicity_pooled_dataset,
    detect_gpu,
)

logger = logging.getLogger(__name__)

ABLATION_DETAIL_COLUMNS: tuple[str, ...] = (
    "experiment_group",
    "city_id",
    "horizon_h",
    "arm_name",
    "uses_regional_features",
    "prod_champ_name",
    "prod_champ_mae",
    "prod_champ_f1_37_5",
    "cv_mae",
    "delta_vs_prod_mae",
    "beats_prod_mae",
    "cv_rmse",
    "exceedance_f1_37_5",
    "delta_vs_prod_f1_37_5",
    "exceedance_f1_75_1",
    "split_coverage_90",
    "split_mean_width_90",
    "aci_coverage_90",
    "aci_mean_width_90",
)

ABLATION_SUMMARY_COLUMNS: tuple[str, ...] = (
    "horizon_h",
    "arm_name",
    "uses_regional_features",
    "n_cities",
    "n_cities_beat_prod",
    "win_rate_mae",
    "mean_prod_mae",
    "mean_cv_mae",
    "mean_delta_mae",
    "median_delta_mae",
    "mean_f1_37_5",
    "mean_delta_f1_37_5",
    "mean_split_cov_90",
    "mean_aci_cov_90",
    "mean_split_width_90",
    "mean_aci_width_90",
    "promotion_ready",
)


@dataclass(frozen=True)
class _AblationArm:
    """Internal specification for one ablation arm."""

    name: str
    uses_regional_features: bool
    model_factory: Callable[[], Any]


class LightGBMDeltaForecaster:
    """Always-available LightGBM regressor predicting ``y - pm2_5_current``.

    Uses Huber loss (``alpha=5.0``), regularized shallow trees, and leak-free
    chronological 85/15 in-fold early stopping. Falls back gracefully to direct
    PM2.5 regression when ``pm2_5_current`` is missing or all-NaN.
    """

    def __init__(
        self,
        params: dict[str, Any] | None = None,
        val_fraction: float = 0.15,
        feature_cols: list[str] | None = None,
    ) -> None:
        self.mode = "persistence_delta"
        self._effective_mode = "persistence_delta"
        self.name = "lgbm_persistence_delta"
        self.val_fraction = float(val_fraction)
        self.feature_cols = list(feature_cols) if feature_cols is not None else None

        self.params: dict[str, Any] = {
            "objective": "huber",
            "alpha": 5.0,
            "n_estimators": 600,
            "learning_rate": 0.03,
            "num_leaves": 15,
            "max_depth": 4,
            "min_child_samples": 20,
            "reg_alpha": 1.0,
            "reg_lambda": 10.0,
            "subsample": 0.8,
            "colsample_bytree": 0.8,
            "random_state": 42,
            "n_jobs": -1,
            "verbose": -1,
            "early_stopping_rounds": 30,
        }
        if params:
            self.params.update(params)

        es_val = self.params.get("early_stopping_rounds")
        self.early_stopping_rounds: int | None = int(es_val) if es_val is not None else None
        self.model: lgb.LGBMRegressor | None = None
        self.best_iteration_: int | None = None

    def fit(self, X: pd.DataFrame, y: pd.Series | np.ndarray) -> LightGBMDeltaForecaster:
        if self.feature_cols is None:
            self.feature_cols = _resolve_feature_columns(X)

        self._effective_mode = _resolve_effective_mode(X, self.mode)
        target = _compute_target_array(X, y, self._effective_mode)
        valid_mask = np.isfinite(target)
        if not np.any(valid_mask):
            raise ValueError("No finite target values available to fit LightGBMDeltaForecaster.")

        X_valid = X.iloc[valid_mask]
        X_mat = X_valid[self.feature_cols].astype(float)
        target_valid = target[valid_mask]

        tr_idx, va_idx = _chronological_tail_split(
            X_valid, val_fraction=self.val_fraction, min_rows=60
        )

        fit_params = dict(self.params)
        es_raw = fit_params.pop("early_stopping_rounds", None)
        es_rounds = int(es_raw) if es_raw is not None else None
        use_es = bool(va_idx.size > 0 and es_rounds is not None and es_rounds > 0)

        mdl = lgb.LGBMRegressor(**fit_params)
        if use_es:
            X_tr, y_tr = X_mat.iloc[tr_idx], target_valid[tr_idx]
            X_va, y_va = X_mat.iloc[va_idx], target_valid[va_idx]
            mdl.fit(
                X_tr,
                y_tr,
                eval_set=[(X_va, y_va)],
                callbacks=[lgb.early_stopping(es_rounds, verbose=False)],
            )
            raw_best = getattr(mdl, "best_iteration_", None)
            self.best_iteration_ = (
                int(raw_best)
                if raw_best is not None and int(raw_best) > 0
                else int(fit_params["n_estimators"])
            )
        else:
            mdl.fit(X_mat, target_valid)
            self.best_iteration_ = int(fit_params["n_estimators"])

        self.model = mdl
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        if self.model is None or self.feature_cols is None:
            raise RuntimeError("LightGBMDeltaForecaster must be fitted before calling predict().")
        X_mat = X[self.feature_cols].astype(float)
        raw_pred = np.asarray(self.model.predict(X_mat), dtype=float)
        return _reconstruct_predictions(X, raw_pred, self._effective_mode)


def _score_conformal_pair(
    cal_y: np.ndarray,
    cal_p: np.ndarray,
    eval_y: np.ndarray,
    eval_p: np.ndarray,
    *,
    alpha: float,
    gamma: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None:
    """Calibrate Split and ACI intervals on ``(cal_y, cal_p)`` and issue causal bounds on eval."""
    mask_cal = np.isfinite(cal_y) & np.isfinite(cal_p)
    if not np.any(mask_cal) or eval_y.size == 0:
        return None

    cal_y_clean = cal_y[mask_cal]
    cal_p_clean = cal_p[mask_cal]

    pct = int(round((1.0 - alpha) * 100))
    split_ci = SplitConformalInterval(alphas=(alpha,)).fit(cal_y_clean, cal_p_clean)
    split_df = split_ci.predict(eval_p)
    split_lo = split_df[f"pred_lower_{pct}"].to_numpy(dtype=float)
    split_hi = split_df[f"pred_upper_{pct}"].to_numpy(dtype=float)

    aci = AdaptiveConformalInterval(alpha=alpha, gamma=gamma).fit(cal_y_clean, cal_p_clean)
    aci_lo = np.full(eval_y.shape, np.nan, dtype=float)
    aci_hi = np.full(eval_y.shape, np.nan, dtype=float)
    for idx, (y_t, p_t) in enumerate(zip(eval_y, eval_p, strict=True)):
        if not (np.isfinite(y_t) and np.isfinite(p_t)):
            continue
        # Strictly causal: issue interval BEFORE revealing y_t to update()
        lo_t, hi_t = aci.predict_one(float(p_t))
        aci_lo[idx] = lo_t
        aci_hi[idx] = hi_t
        aci.update(float(y_t), float(p_t))

    return split_lo, split_hi, aci_lo, aci_hi


def compute_oof_aci_coverage_90(
    fold_true: list[np.ndarray],
    fold_pred: list[np.ndarray],
    alpha: float = 0.10,
    gamma: float = 0.05,
) -> dict[str, float]:
    """Compare leak-free ``SplitConformalInterval`` vs online ``AdaptiveConformalInterval``.

    Across expanding-window folds ``i = 1..K-1``, calibrates on strictly earlier folds
    ``0..i-1`` and steps sequentially through fold ``i`` issuing ``[lower_t, upper_t]``
    before calling ``update(y_t, y_pred_t)``. For a single fold, splits chronologically
    50/50 into calibration and sequential evaluation halves.
    """
    if len(fold_true) != len(fold_pred):
        raise ValueError(
            f"fold_true and fold_pred must have equal length, got {len(fold_true)} and {len(fold_pred)}."
        )

    nan_result = {
        "split_coverage_90": float("nan"),
        "split_mean_width_90": float("nan"),
        "aci_coverage_90": float("nan"),
        "aci_mean_width_90": float("nan"),
    }
    if not fold_true:
        return nan_result

    eval_true_parts: list[np.ndarray] = []
    split_lo_parts: list[np.ndarray] = []
    split_hi_parts: list[np.ndarray] = []
    aci_lo_parts: list[np.ndarray] = []
    aci_hi_parts: list[np.ndarray] = []

    if len(fold_true) >= 2:
        for i in range(1, len(fold_true)):
            cal_y = np.concatenate([np.asarray(a, dtype=float) for a in fold_true[:i]])
            cal_p = np.concatenate([np.asarray(a, dtype=float) for a in fold_pred[:i]])
            eval_y = np.asarray(fold_true[i], dtype=float)
            eval_p = np.asarray(fold_pred[i], dtype=float)
            scored = _score_conformal_pair(
                cal_y, cal_p, eval_y, eval_p, alpha=alpha, gamma=gamma
            )
            if scored is None:
                continue
            s_lo, s_hi, a_lo, a_hi = scored
            eval_true_parts.append(eval_y)
            split_lo_parts.append(s_lo)
            split_hi_parts.append(s_hi)
            aci_lo_parts.append(a_lo)
            aci_hi_parts.append(a_hi)
    else:
        yt = np.asarray(fold_true[0], dtype=float)
        yp = np.asarray(fold_pred[0], dtype=float)
        split = len(yt) // 2
        if split >= 1 and len(yt) - split >= 1:
            scored = _score_conformal_pair(
                yt[:split], yp[:split], yt[split:], yp[split:], alpha=alpha, gamma=gamma
            )
            if scored is not None:
                s_lo, s_hi, a_lo, a_hi = scored
                eval_true_parts.append(yt[split:])
                split_lo_parts.append(s_lo)
                split_hi_parts.append(s_hi)
                aci_lo_parts.append(a_lo)
                aci_hi_parts.append(a_hi)

    if not eval_true_parts:
        return nan_result

    y_eval_all = np.concatenate(eval_true_parts)
    split_cov = compute_interval_coverage(
        y_eval_all,
        np.concatenate(split_lo_parts),
        np.concatenate(split_hi_parts),
    )
    aci_cov = compute_interval_coverage(
        y_eval_all,
        np.concatenate(aci_lo_parts),
        np.concatenate(aci_hi_parts),
    )
    return {
        "split_coverage_90": float(split_cov["empirical_coverage"]),
        "split_mean_width_90": float(split_cov["mean_width"]),
        "aci_coverage_90": float(aci_cov["empirical_coverage"]),
        "aci_mean_width_90": float(aci_cov["mean_width"]),
    }


def _build_ablation_arms(
    *,
    use_gpu: bool,
    include_gpu_delta: bool,
) -> list[_AblationArm]:
    """Construct the ordered ablation arms (4 core arms + optional GPU delta arms)."""
    arms: list[_AblationArm] = [
        _AblationArm(
            name="arm1_pooled_ridge_no_regional",
            uses_regional_features=False,
            model_factory=lambda: RidgeBaseline(alpha=10.0),
        ),
        _AblationArm(
            name="arm2_pooled_ridge_plus_regional",
            uses_regional_features=True,
            model_factory=lambda: RidgeBaseline(alpha=10.0),
        ),
        _AblationArm(
            name="arm3_pooled_ridge_lgbm_hybrid",
            uses_regional_features=True,
            model_factory=lambda: RidgeResidualHybridForecaster(
                backend="lightgbm", use_gpu=False
            ),
        ),
        _AblationArm(
            name="arm4_pooled_lgbm_delta",
            uses_regional_features=True,
            model_factory=lambda: LightGBMDeltaForecaster(),
        ),
    ]

    if include_gpu_delta:
        if importlib.util.find_spec("xgboost") is not None:
            arms.append(
                _AblationArm(
                    name="arm5_pooled_xgb_delta_gpu",
                    uses_regional_features=True,
                    model_factory=lambda g=use_gpu: XGBoostForecaster(
                        mode="persistence_delta", use_gpu=g
                    ),
                )
            )
        if importlib.util.find_spec("catboost") is not None:
            arms.append(
                _AblationArm(
                    name="arm6_pooled_catboost_delta_gpu",
                    uses_regional_features=True,
                    model_factory=lambda g=use_gpu: CatBoostForecaster(
                        mode="persistence_delta", use_gpu=g
                    ),
                )
            )

    return arms


def _safe_nanmean(series: pd.Series) -> float:
    vals = pd.to_numeric(series, errors="coerce").to_numpy(dtype=float)
    finite = vals[np.isfinite(vals)]
    return float(np.mean(finite)) if finite.size > 0 else float("nan")


def _safe_nanmedian(series: pd.Series) -> float:
    vals = pd.to_numeric(series, errors="coerce").to_numpy(dtype=float)
    finite = vals[np.isfinite(vals)]
    return float(np.median(finite)) if finite.size > 0 else float("nan")


def _summarize_ablation_detail(detail_df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate per-city ablation rows by ``(horizon_h, arm_name, uses_regional_features)``."""
    if detail_df.empty:
        return pd.DataFrame(columns=list(ABLATION_SUMMARY_COLUMNS))

    summary_rows: list[dict[str, Any]] = []
    grouped = detail_df.groupby(
        ["horizon_h", "arm_name", "uses_regional_features"], sort=True
    )
    for (horizon_h, arm_name, uses_regional), grp in grouped:
        n_cities = int(len(grp))
        n_beat = int(grp["beats_prod_mae"].astype(bool).sum())
        win_rate = float(n_beat / n_cities) if n_cities > 0 else float("nan")
        mean_delta_mae = _safe_nanmean(grp["delta_vs_prod_mae"])
        promotion_ready = bool(
            np.isfinite(win_rate)
            and np.isfinite(mean_delta_mae)
            and (win_rate >= 0.70)
            and (mean_delta_mae < 0.0)
        )
        summary_rows.append(
            {
                "horizon_h": int(horizon_h),
                "arm_name": str(arm_name),
                "uses_regional_features": bool(uses_regional),
                "n_cities": n_cities,
                "n_cities_beat_prod": n_beat,
                "win_rate_mae": win_rate,
                "mean_prod_mae": _safe_nanmean(grp["prod_champ_mae"]),
                "mean_cv_mae": _safe_nanmean(grp["cv_mae"]),
                "mean_delta_mae": mean_delta_mae,
                "median_delta_mae": _safe_nanmedian(grp["delta_vs_prod_mae"]),
                "mean_f1_37_5": _safe_nanmean(grp["exceedance_f1_37_5"]),
                "mean_delta_f1_37_5": _safe_nanmean(grp["delta_vs_prod_f1_37_5"]),
                "mean_split_cov_90": _safe_nanmean(grp["split_coverage_90"]),
                "mean_aci_cov_90": _safe_nanmean(grp["aci_coverage_90"]),
                "mean_split_width_90": _safe_nanmean(grp["split_mean_width_90"]),
                "mean_aci_width_90": _safe_nanmean(grp["aci_mean_width_90"]),
                "promotion_ready": promotion_ready,
            }
        )

    return (
        pd.DataFrame(summary_rows)[list(ABLATION_SUMMARY_COLUMNS)]
        .sort_values(["horizon_h", "arm_name"], kind="mergesort")
        .reset_index(drop=True)
    )


def run_7city_ablation(
    processed_dir: str | Path,
    cities: Sequence[str] | None = None,
    horizons: Sequence[int] = (6, 24),
    use_gpu: bool | None = None,
    include_gpu_delta: bool = True,
    aci_gamma: float = 0.05,
    paths: WorkspacePaths | None = None,
    experiment_group: str = "7city_ablation",
    n_splits: int = 3,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Run the 7-city strictly causal ablation study with Split vs ACI 90% coverage.

    Isolates the incremental value of:
      1. Pure multi-city pooling (``arm1_pooled_ridge_no_regional``)
      2. Causal leave-one-city-out regional features (``arm2_pooled_ridge_plus_regional``)
      3. Nonlinear Ridge+LightGBM residual hybrid (``arm3_pooled_ridge_lgbm_hybrid``)
      4. Persistence-delta LightGBM (``arm4_pooled_lgbm_delta``)
      5. Optional GPU XGBoost / CatBoost persistence-delta arms when installed and enabled.

    Every arm trains strictly causally across all cities
    (``timestamp_utc <= fold_train_end_utc`` and ``target_time_utc < val_start_utc``)
    and is scored strictly on ``target_city``'s expanding-window folds against the exact
    single-city production champion on those same folds.
    """
    gpu_enabled = bool(detect_gpu()["has_cuda"]) if use_gpu is None else bool(use_gpu)
    arms = _build_ablation_arms(use_gpu=gpu_enabled, include_gpu_delta=include_gpu_delta)

    pooled_no_reg = build_multicity_pooled_dataset(
        processed_dir,
        cities=cities,
        add_city_onehot=True,
        add_regional_features=False,
    )
    pooled_with_reg = build_multicity_pooled_dataset(
        processed_dir,
        cities=cities,
        add_city_onehot=True,
        add_regional_features=True,
    )

    available_cities = sorted(pooled_no_reg["city_id"].astype(str).unique())
    detail_rows: list[dict[str, Any]] = []

    for horizon_h in horizons:
        horizon_int = int(horizon_h)
        raw_feat_no_reg = _build_per_city_features(pooled_no_reg, horizon_h=horizon_int)
        raw_feat_with_reg = _build_per_city_features(pooled_with_reg, horizon_h=horizon_int)
        if raw_feat_no_reg.empty or raw_feat_with_reg.empty:
            logger.warning(
                "Skipping horizon +%dh: pooled feature table is empty.", horizon_int
            )
            continue

        feat_no_reg = raw_feat_no_reg.loc[_trainable_row_mask(raw_feat_no_reg)].reset_index(
            drop=True
        )
        feat_with_reg = raw_feat_with_reg.loc[
            _trainable_row_mask(raw_feat_with_reg)
        ].reset_index(drop=True)

        ts_no_reg = pd.to_datetime(feat_no_reg["timestamp_utc"], utc=True)
        target_ts_no_reg = pd.to_datetime(feat_no_reg["target_time_utc"], utc=True)
        ts_with_reg = pd.to_datetime(feat_with_reg["timestamp_utc"], utc=True)
        target_ts_with_reg = pd.to_datetime(feat_with_reg["target_time_utc"], utc=True)

        city_indicator_cols = [
            c
            for c in feat_no_reg.columns
            if c.startswith("city_is_") and pd.api.types.is_numeric_dtype(feat_no_reg[c])
        ]
        regional_feature_cols = [
            c
            for c in REGIONAL_FEATURE_COLUMNS
            if c in feat_with_reg.columns
            and c not in city_indicator_cols
            and pd.api.types.is_numeric_dtype(feat_with_reg[c])
        ]

        for target_city in available_cities:
            target_no_reg = (
                feat_no_reg.loc[feat_no_reg["city_id"] == target_city]
                .sort_values("forecast_issue_time_utc", kind="mergesort")
                .reset_index(drop=True)
            )
            target_with_reg = (
                feat_with_reg.loc[feat_with_reg["city_id"] == target_city]
                .sort_values("forecast_issue_time_utc", kind="mergesort")
                .reset_index(drop=True)
            )
            if target_no_reg.empty or len(target_no_reg) != len(target_with_reg):
                logger.warning(
                    "Skipping city '%s' at +%dh: insufficient or misaligned trainable rows (%d).",
                    target_city,
                    horizon_int,
                    len(target_no_reg),
                )
                continue

            try:
                folds = list(
                    expanding_window_splits(
                        target_no_reg, n_splits=n_splits, gap_hours=horizon_int
                    )
                )
            except ValueError as exc:
                logger.warning(
                    "Skipping city '%s' at +%dh due to insufficient rows for CV: %s",
                    target_city,
                    horizon_int,
                    exc,
                )
                continue

            if not folds:
                logger.warning(
                    "Skipping city '%s' at +%dh: no valid expanding-window CV folds produced.",
                    target_city,
                    horizon_int,
                )
                continue

            # Exact single-city production champion on target_city's identical folds
            prod_feature_cols = get_feature_columns(target_no_reg, include_cams=True)
            has_cams = CAMS_COL in target_no_reg.columns and bool(
                target_no_reg[CAMS_COL].notna().all()
            )
            prod_factories = build_model_factories(prod_feature_cols, has_cams=has_cams)

            prod_champ_name = ""
            prod_champ_mae = float("inf")
            prod_champ_f1_37_5 = float("nan")
            for prod_name, prod_factory in prod_factories.items():
                prod_scores = _evaluate_candidate_on_folds(
                    target_no_reg,
                    folds,
                    prod_factory,
                    prod_feature_cols,
                    has_cams=has_cams,
                    include_conformal=False,
                )
                cand_mae = float(prod_scores["cv_mae"])
                if np.isfinite(cand_mae) and cand_mae < prod_champ_mae:
                    prod_champ_mae = cand_mae
                    prod_champ_name = prod_name
                    prod_champ_f1_37_5 = float(prod_scores["exceedance_f1_37_5"])

            if not np.isfinite(prod_champ_mae):
                prod_champ_mae = float("nan")

            cols_no_reg = [
                *prod_feature_cols,
                *[c for c in city_indicator_cols if c not in prod_feature_cols],
            ]
            cols_with_reg = [
                *cols_no_reg,
                *[c for c in regional_feature_cols if c not in cols_no_reg],
            ]

            for arm in arms:
                if arm.uses_regional_features:
                    pooled_feat = feat_with_reg
                    pooled_ts = ts_with_reg
                    pooled_target_ts = target_ts_with_reg
                    target_df = target_with_reg
                    arm_feature_cols = cols_with_reg
                else:
                    pooled_feat = feat_no_reg
                    pooled_ts = ts_no_reg
                    pooled_target_ts = target_ts_no_reg
                    target_df = target_no_reg
                    arm_feature_cols = cols_no_reg

                fold_true: list[np.ndarray] = []
                fold_pred: list[np.ndarray] = []
                fold_cams: list[np.ndarray] = []

                for fold in folds:
                    target_train_slice = target_df.iloc[fold.train_idx]
                    target_val_slice = target_df.iloc[fold.val_idx]

                    fold_train_end_utc = pd.to_datetime(
                        target_train_slice["forecast_issue_time_utc"], utc=True
                    ).max()
                    val_start_utc = pd.to_datetime(
                        target_val_slice["forecast_issue_time_utc"], utc=True
                    ).min()

                    causal_mask = (pooled_ts <= fold_train_end_utc) & (
                        pooled_target_ts < val_start_utc
                    )
                    pooled_train_df = pooled_feat.loc[causal_mask].sort_values(
                        ["timestamp_utc", "city_id"], kind="mergesort"
                    )

                    model = _prepare_estimator(arm.model_factory(), arm_feature_cols)
                    model.fit(pooled_train_df, pooled_train_df[TARGET_COL])

                    fold_true.append(target_val_slice[TARGET_COL].to_numpy(dtype=float))
                    fold_pred.append(np.asarray(model.predict(target_val_slice), dtype=float))
                    if has_cams:
                        fold_cams.append(target_val_slice[CAMS_COL].to_numpy(dtype=float))

                y_true_all = np.concatenate(fold_true)
                y_pred_all = np.concatenate(fold_pred)
                y_cams_all = np.concatenate(fold_cams) if has_cams else None

                metrics = compute_metrics(y_true_all, y_pred_all, y_cams=y_cams_all)
                cv_mae = float(metrics["mae"])
                cv_rmse = float(metrics["rmse"])
                f1_37_5 = float(metrics["exceedance_f1_37_5"])
                f1_75_1 = float(_binary_f1_at(y_true_all, y_pred_all, THAI_PCD_RED_LIMIT))
                conformal_stats = compute_oof_aci_coverage_90(
                    fold_true, fold_pred, alpha=0.10, gamma=aci_gamma
                )

                delta_mae = cv_mae - prod_champ_mae
                beats_prod = bool(
                    np.isfinite(cv_mae)
                    and np.isfinite(prod_champ_mae)
                    and (cv_mae < prod_champ_mae)
                )
                delta_f1_37_5 = f1_37_5 - prod_champ_f1_37_5

                detail_rows.append(
                    {
                        "experiment_group": experiment_group,
                        "city_id": target_city,
                        "horizon_h": horizon_int,
                        "arm_name": arm.name,
                        "uses_regional_features": bool(arm.uses_regional_features),
                        "prod_champ_name": prod_champ_name,
                        "prod_champ_mae": prod_champ_mae,
                        "prod_champ_f1_37_5": prod_champ_f1_37_5,
                        "cv_mae": cv_mae,
                        "delta_vs_prod_mae": delta_mae,
                        "beats_prod_mae": beats_prod,
                        "cv_rmse": cv_rmse,
                        "exceedance_f1_37_5": f1_37_5,
                        "delta_vs_prod_f1_37_5": delta_f1_37_5,
                        "exceedance_f1_75_1": f1_75_1,
                        "split_coverage_90": conformal_stats["split_coverage_90"],
                        "split_mean_width_90": conformal_stats["split_mean_width_90"],
                        "aci_coverage_90": conformal_stats["aci_coverage_90"],
                        "aci_mean_width_90": conformal_stats["aci_mean_width_90"],
                    }
                )

    if detail_rows:
        detail_df = (
            pd.DataFrame(detail_rows)[list(ABLATION_DETAIL_COLUMNS)]
            .sort_values(["horizon_h", "city_id", "arm_name"], kind="mergesort")
            .reset_index(drop=True)
        )
    else:
        detail_df = pd.DataFrame(columns=list(ABLATION_DETAIL_COLUMNS))

    summary_df = _summarize_ablation_detail(detail_df)

    if paths is not None:
        paths.results_dir.mkdir(parents=True, exist_ok=True)
        detail_df.to_csv(paths.results_dir / "ablation_7city_detail.csv", index=False)
        summary_df.to_csv(paths.results_dir / "ablation_7city_summary.csv", index=False)
        sync_results_to_drive(paths)

    return detail_df, summary_df


__all__ = [
    "ABLATION_DETAIL_COLUMNS",
    "ABLATION_SUMMARY_COLUMNS",
    "LightGBMDeltaForecaster",
    "compute_oof_aci_coverage_90",
    "run_7city_ablation",
]
