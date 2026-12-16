"""Production Ridge + LightGBM residual hybrid forecaster with chronological shrinkage."""

from __future__ import annotations

from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd

from pm25_ops.features.pipeline import get_feature_columns
from pm25_ops.features.regional import REGIONAL_FEATURE_COLUMNS
from pm25_ops.modeling.baselines import RidgeBaseline

_REGIONAL_FEATURE_SET: frozenset[str] = frozenset(REGIONAL_FEATURE_COLUMNS)
_NON_FEATURE_COLUMNS: frozenset[str] = frozenset(
    {
        "city_id",
        "timestamp_utc",
        "forecast_issue_time_utc",
        "target_time_utc",
        "target_pm2_5",
        "target_cams_residual",
        "pm2_5",
        "pm10",
        "pm2_5_is_interpolated",
        "cams_pm2_5",
        "horizon_h",
        "n_stations",
        "target_source",
    }
)


def _resolve_feature_columns(X: pd.DataFrame) -> list[str]:
    """Select numeric feature columns when ``feature_cols`` is not explicitly supplied."""
    cols = get_feature_columns(X, include_cams=True)
    if cols:
        for col in X.columns:
            if col in cols or col in _NON_FEATURE_COLUMNS:
                continue
            if (col.startswith("city_is_") or col in _REGIONAL_FEATURE_SET) and (
                pd.api.types.is_numeric_dtype(X[col])
            ):
                cols.append(col)
        return cols

    fallback = [
        col
        for col in X.columns
        if col not in _NON_FEATURE_COLUMNS and pd.api.types.is_numeric_dtype(X[col])
    ]
    if not fallback:
        raise ValueError("No numeric feature columns found in input DataFrame.")
    return fallback


def _finite_feature_cols(X: pd.DataFrame, feature_cols: list[str]) -> list[str]:
    """Drop columns that have no finite observations in ``X`` (prevents imputer warnings)."""
    kept: list[str] = []
    for col in feature_cols:
        if col not in X.columns:
            continue
        vals = pd.to_numeric(X[col], errors="coerce").to_numpy(dtype=float)
        if np.isfinite(vals).any():
            kept.append(col)
    if not kept:
        raise ValueError("All feature columns are empty/NaN in training data.")
    return kept


def _clean_frame(X: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    """Reindex to ``cols`` as float64 with non-finite values coerced to ``NaN``."""
    mat = X.reindex(columns=cols).astype(float).to_numpy(dtype=float, copy=True)
    mat[~np.isfinite(mat)] = np.nan
    return pd.DataFrame(mat, columns=cols, index=X.index)


def _predict_ridge_raw(ridge_model: RidgeBaseline, X: pd.DataFrame) -> np.ndarray:
    """Return unclipped linear prediction from a fitted ``RidgeBaseline`` pipeline."""
    assert ridge_model.feature_cols is not None
    clean = _clean_frame(X, ridge_model.feature_cols)
    return np.asarray(ridge_model.pipeline.predict(clean.to_numpy(dtype=float)), dtype=float).reshape(-1)


def _chronological_tail_split(
    X: pd.DataFrame,
    val_fraction: float = 0.2,
    min_rows: int = 60,
) -> tuple[np.ndarray, np.ndarray]:
    """Return strictly chronological ``(train_idx, val_idx)`` without shuffling.

    Returns ``(all_idx, empty_idx)`` when ``len(X) < min_rows`` or ``val_fraction``
    is outside ``(0, 0.5)``. When a timestamp column is present (e.g., pooled
    multi-city frames), aligns the split boundary so identical timestamps never
    straddle train and validation.
    """
    n = len(X)
    all_idx = np.arange(n, dtype=int)
    if n < min_rows or val_fraction <= 0.0 or val_fraction >= 0.5:
        return all_idx, np.empty(0, dtype=int)

    split_pos = max(1, min(n - 1, int(n * (1.0 - val_fraction))))

    ts_col = (
        "forecast_issue_time_utc"
        if "forecast_issue_time_utc" in X.columns
        else ("timestamp_utc" if "timestamp_utc" in X.columns else None)
    )
    order = all_idx
    if ts_col is not None:
        ts_series = pd.to_datetime(X[ts_col], utc=True)
        if not ts_series.isna().any():
            ts_vals = ts_series.to_numpy()
            if not np.all(ts_vals[:-1] <= ts_vals[1:]):
                order = np.argsort(ts_vals, kind="mergesort")
                ts_vals = ts_vals[order]
            if ts_vals[split_pos - 1] == ts_vals[split_pos]:
                boundary_ts = ts_vals[split_pos]
                left = int(np.searchsorted(ts_vals, boundary_ts, side="left"))
                right = int(np.searchsorted(ts_vals, boundary_ts, side="right"))
                if left >= 10 and (n - left) >= 5:
                    split_pos = left
                elif right >= 10 and (n - right) >= 5:
                    split_pos = right
                else:
                    return all_idx, np.empty(0, dtype=int)

    if split_pos < 10 or (n - split_pos) < 5:
        return all_idx, np.empty(0, dtype=int)
    return order[:split_pos], order[split_pos:]


class RidgeLGBMHybridForecaster:
    """Two-stage Ridge + regularized LightGBM residual hybrid with chronological shrinkage.

    Combines linear extrapolation stability from ``RidgeBaseline`` with shallow
    Huber-loss LightGBM residual corrections. When ``len(X) >= 60``, an inner
    chronological validation tail (aligned on timestamp boundaries for pooled
    frames) selects early-stopping iteration count and shrinkage weight
    ``w in {0.0, 0.25, 0.5, 0.75, 1.0}`` minimizing MAE.
    """

    name: str = "ridge_lgbm_hybrid"
    _SHRINKAGE_GRID: tuple[float, ...] = (0.0, 0.25, 0.5, 0.75, 1.0)

    def __init__(
        self,
        ridge_alpha: float = 10.0,
        lgbm_params: dict[str, Any] | None = None,
        val_fraction: float = 0.2,
        feature_cols: list[str] | None = None,
    ) -> None:
        self.ridge_alpha = float(ridge_alpha)
        self.lgbm_params = dict(lgbm_params) if lgbm_params else {}
        self.val_fraction = float(val_fraction)
        self.feature_cols: list[str] = list(feature_cols) if feature_cols is not None else []
        self._explicit_feature_cols = feature_cols is not None

        self.kept_feature_cols_: list[str] = []
        self.ridge_model_: RidgeBaseline | None = None
        self.residual_model_: Any | None = None
        self.shrinkage_weight_: float = 0.0
        self.best_iteration_: int | None = None

    def _default_lgbm_params(self) -> dict[str, Any]:
        cfg: dict[str, Any] = {
            "objective": "huber",
            "alpha": 5.0,
            "n_estimators": 400,
            "learning_rate": 0.03,
            "num_leaves": 15,
            "max_depth": 4,
            "min_child_samples": 25,
            "reg_alpha": 1.0,
            "reg_lambda": 10.0,
            "subsample": 0.8,
            "colsample_bytree": 0.8,
            "random_state": 42,
            "n_jobs": -1,
            "verbose": -1,
        }
        if self.lgbm_params:
            cfg.update(self.lgbm_params)
        return cfg

    def _fit_residual_lgbm(
        self,
        X_tr: pd.DataFrame,
        r_tr: np.ndarray,
        X_va: pd.DataFrame | None = None,
        r_va: np.ndarray | None = None,
        *,
        fixed_n_trees: int | None = None,
    ) -> tuple[lgb.LGBMRegressor, int]:
        cfg = self._default_lgbm_params()
        es_rounds = int(cfg.pop("early_stopping_rounds", 30))
        use_es = X_va is not None and r_va is not None and fixed_n_trees is None
        if fixed_n_trees is not None:
            cfg["n_estimators"] = max(1, int(fixed_n_trees))

        mdl = lgb.LGBMRegressor(**cfg)
        if use_es and X_va is not None and r_va is not None:
            mdl.fit(
                X_tr,
                r_tr,
                eval_set=[(X_va, r_va)],
                callbacks=[lgb.early_stopping(es_rounds, verbose=False)],
            )
            raw_best = getattr(mdl, "best_iteration_", None)
            best_n = (
                int(raw_best)
                if raw_best is not None and int(raw_best) > 0
                else int(cfg["n_estimators"])
            )
        else:
            mdl.fit(X_tr, r_tr)
            best_n = int(cfg["n_estimators"])
        return mdl, max(1, best_n)

    def fit(self, X: pd.DataFrame, y: pd.Series | np.ndarray) -> RidgeLGBMHybridForecaster:
        if not self._explicit_feature_cols or not self.feature_cols:
            self.feature_cols = _resolve_feature_columns(X)

        y_arr = np.asarray(y, dtype=float)
        valid_mask = np.isfinite(y_arr)
        if not np.any(valid_mask):
            raise ValueError("No finite target values available to fit RidgeLGBMHybridForecaster.")

        X_valid = X.iloc[valid_mask]
        y_valid = y_arr[valid_mask]

        self.kept_feature_cols_ = _finite_feature_cols(X_valid, self.feature_cols)
        tr_idx, va_idx = _chronological_tail_split(
            X_valid, val_fraction=self.val_fraction, min_rows=60
        )

        if va_idx.size > 0:
            X_tr_df = X_valid.iloc[tr_idx]
            X_va_df = X_valid.iloc[va_idx]
            y_tr = y_valid[tr_idx]
            y_va = y_valid[va_idx]

            # Drop any column that is all-NaN in the inner training slice to avoid imputer warnings
            inner_kept = _finite_feature_cols(X_tr_df, self.kept_feature_cols_)
            X_tr_mat = _clean_frame(X_tr_df, inner_kept)
            X_va_mat = _clean_frame(X_va_df, inner_kept)

            inner_ridge = RidgeBaseline(alpha=self.ridge_alpha, feature_cols=inner_kept).fit(
                X_tr_mat, y_tr
            )
            ridge_pred_tr = _predict_ridge_raw(inner_ridge, X_tr_mat)
            ridge_pred_va = _predict_ridge_raw(inner_ridge, X_va_mat)

            r_tr = y_tr - ridge_pred_tr
            r_va = y_va - ridge_pred_va

            inner_resid_model, best_n = self._fit_residual_lgbm(X_tr_mat, r_tr, X_va_mat, r_va)
            resid_pred_va = np.asarray(inner_resid_model.predict(X_va_mat), dtype=float).reshape(-1)

            best_w = 0.0
            best_mae = float("inf")
            for w in self._SHRINKAGE_GRID:
                cand_pred = np.clip(ridge_pred_va + w * resid_pred_va, 0.0, None)
                mae = float(np.mean(np.abs(y_va - cand_pred)))
                if mae < best_mae - 1e-12:
                    best_mae = mae
                    best_w = float(w)

            self.shrinkage_weight_ = best_w
            self.best_iteration_ = best_n

            X_full_mat = _clean_frame(X_valid, self.kept_feature_cols_)
            self.ridge_model_ = RidgeBaseline(
                alpha=self.ridge_alpha, feature_cols=self.kept_feature_cols_
            ).fit(X_full_mat, y_valid)

            if self.shrinkage_weight_ > 0.0:
                r_full = y_valid - _predict_ridge_raw(self.ridge_model_, X_full_mat)
                self.residual_model_, _ = self._fit_residual_lgbm(
                    X_full_mat, r_full, fixed_n_trees=best_n
                )
            else:
                self.residual_model_ = None
        else:
            X_full_mat = _clean_frame(X_valid, self.kept_feature_cols_)
            self.ridge_model_ = RidgeBaseline(
                alpha=self.ridge_alpha, feature_cols=self.kept_feature_cols_
            ).fit(X_full_mat, y_valid)
            r_full = y_valid - _predict_ridge_raw(self.ridge_model_, X_full_mat)
            fallback_trees = min(50, int(self._default_lgbm_params().get("n_estimators", 50)))
            self.residual_model_, self.best_iteration_ = self._fit_residual_lgbm(
                X_full_mat, r_full, fixed_n_trees=fallback_trees
            )
            self.shrinkage_weight_ = 0.5

        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        if self.ridge_model_ is None or not self.kept_feature_cols_:
            raise RuntimeError(
                "RidgeLGBMHybridForecaster must be fitted before calling predict()."
            )
        X_mat = _clean_frame(X, self.kept_feature_cols_)
        ridge_pred = _predict_ridge_raw(self.ridge_model_, X_mat)
        if self.residual_model_ is not None and self.shrinkage_weight_ > 0.0:
            resid_pred = np.asarray(self.residual_model_.predict(X_mat), dtype=float).reshape(-1)
            pred = ridge_pred + self.shrinkage_weight_ * resid_pred
        else:
            pred = ridge_pred
        return np.clip(pred, 0.0, None)


__all__ = ["RidgeLGBMHybridForecaster"]
