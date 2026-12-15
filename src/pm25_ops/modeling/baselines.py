"""Mandatory Zero-ML baselines, Ridge sanity baseline, and evaluation metrics."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from pm25_ops.features.pipeline import CAMS_COL, get_feature_columns

THAI_PCD_LIMIT: float = 37.5
US_EPA_RED_LIMIT: float = 55.4


def _binary_f1(y_true_pos: np.ndarray, y_pred_pos: np.ndarray) -> float:
    tp = int(np.sum(y_true_pos & y_pred_pos))
    fp = int(np.sum((~y_true_pos) & y_pred_pos))
    fn = int(np.sum(y_true_pos & (~y_pred_pos)))
    denom = 2 * tp + fp + fn
    if denom == 0:
        return float("nan")
    return float(2 * tp / denom)


def compute_metrics(
    y_true: Sequence[float] | np.ndarray | pd.Series,
    y_pred: Sequence[float] | np.ndarray | pd.Series,
    y_cams: Sequence[float] | np.ndarray | pd.Series | None = None,
) -> dict[str, float | int | None]:
    """Compute overall, peak-episode, and CAMS skill score evaluation metrics.

    Metrics returned:
      - ``mae``: Overall Mean Absolute Error (ug/m^3).
      - ``rmse``: Overall Root Mean Squared Error (ug/m^3).
      - ``peak_mae_37_5``: Sliced MAE where ``y_true > 37.5`` (Thai PCD limit).
      - ``peak_mae_55_4``: Sliced MAE where ``y_true > 55.4`` (US EPA Red onset).
      - ``exceedance_f1_37_5``: Binary exceedance F1 at ``> 37.5 ug/m^3``.
      - ``exceedance_f1_55_4``: Binary exceedance F1 at ``> 55.4 ug/m^3``.
      - ``ss_cams``: ``1 - MAE_model / MAE_cams`` when ``y_cams`` is supplied.
      - ``n_samples``, ``n_peak_37_5``, ``n_peak_55_4``: Valid sample counts.
    """
    yt = np.asarray(y_true, dtype=float)
    yp = np.asarray(y_pred, dtype=float)
    if yt.shape != yp.shape:
        raise ValueError(f"y_true shape {yt.shape} != y_pred shape {yp.shape}")

    valid = np.isfinite(yt) & np.isfinite(yp)
    if y_cams is not None:
        yc = np.asarray(y_cams, dtype=float)
        if yc.shape != yt.shape:
            raise ValueError(f"y_cams shape {yc.shape} != y_true shape {yt.shape}")
        valid = valid & np.isfinite(yc)
    else:
        yc = None

    yt_v = yt[valid]
    yp_v = yp[valid]
    n_valid = int(yt_v.size)

    if n_valid == 0:
        return {
            "mae": float("nan"),
            "rmse": float("nan"),
            "peak_mae_37_5": float("nan"),
            "peak_mae_55_4": float("nan"),
            "exceedance_f1_37_5": float("nan"),
            "exceedance_f1_55_4": float("nan"),
            "ss_cams": float("nan") if yc is not None else None,
            "n_samples": 0,
            "n_peak_37_5": 0,
            "n_peak_55_4": 0,
        }

    abs_err = np.abs(yt_v - yp_v)
    mae = float(np.mean(abs_err))
    rmse = float(np.sqrt(np.mean((yt_v - yp_v) ** 2)))

    mask_37 = yt_v > THAI_PCD_LIMIT
    mask_55 = yt_v > US_EPA_RED_LIMIT

    peak_mae_37_5 = float(np.mean(abs_err[mask_37])) if np.any(mask_37) else float("nan")
    peak_mae_55_4 = float(np.mean(abs_err[mask_55])) if np.any(mask_55) else float("nan")

    f1_37_5 = _binary_f1(mask_37, yp_v > THAI_PCD_LIMIT)
    f1_55_4 = _binary_f1(mask_55, yp_v > US_EPA_RED_LIMIT)

    ss_cams: float | None = None
    if yc is not None:
        yc_v = yc[valid]
        mae_cams = float(np.mean(np.abs(yt_v - yc_v)))
        if mae_cams > 0.0:
            ss_cams = float(1.0 - mae / mae_cams)
        else:
            ss_cams = 0.0 if mae == 0.0 else float("-inf")

    return {
        "mae": mae,
        "rmse": rmse,
        "peak_mae_37_5": peak_mae_37_5,
        "peak_mae_55_4": peak_mae_55_4,
        "exceedance_f1_37_5": f1_37_5,
        "exceedance_f1_55_4": f1_55_4,
        "ss_cams": ss_cams,
        "n_samples": n_valid,
        "n_peak_37_5": int(np.sum(mask_37)),
        "n_peak_55_4": int(np.sum(mask_55)),
    }


class PersistenceBaseline:
    """Zero-ML Floor 1: y_hat(t + h) = y(t)."""

    name: str = "persistence"

    def fit(self, X: pd.DataFrame, y: Any = None) -> PersistenceBaseline:
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        if "pm2_5_current" in X.columns:
            vals = X["pm2_5_current"].to_numpy(dtype=float)
        elif "pm2_5" in X.columns:
            vals = X["pm2_5"].to_numpy(dtype=float)
        elif "pm2_5_lag_1h" in X.columns:
            vals = X["pm2_5_lag_1h"].to_numpy(dtype=float)
        else:
            raise KeyError("PersistenceBaseline requires 'pm2_5_current', 'pm2_5', or 'pm2_5_lag_1h'.")
        return np.clip(vals, 0.0, None)


class SeasonalNaive24hBaseline:
    """Zero-ML Floor 2: y_hat(t + h) = y(t + h - 24h)."""

    name: str = "seasonal_naive_24h"

    def fit(self, X: pd.DataFrame, y: Any = None) -> SeasonalNaive24hBaseline:
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        if "pm2_5_seasonal_naive_24h" in X.columns:
            vals = X["pm2_5_seasonal_naive_24h"].to_numpy(dtype=float)
        elif "pm2_5_lag_24h" in X.columns:
            vals = X["pm2_5_lag_24h"].to_numpy(dtype=float)
        else:
            raise KeyError(
                "SeasonalNaive24hBaseline requires 'pm2_5_seasonal_naive_24h' or 'pm2_5_lag_24h'."
            )
        return np.clip(vals, 0.0, None)


class RawCamsBaseline:
    """Zero-ML Floor 3: y_hat(t + h) = cams_pm2_5_forecast(t + h | t)."""

    name: str = "raw_cams"

    def fit(self, X: pd.DataFrame, y: Any = None) -> RawCamsBaseline:
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        if CAMS_COL not in X.columns:
            raise KeyError(f"RawCamsBaseline requires '{CAMS_COL}' column.")
        vals = X[CAMS_COL].to_numpy(dtype=float)
        return np.clip(vals, 0.0, None)


class RidgeBaseline:
    """Linear sanity baseline using a serialized scikit-learn Pipeline."""

    name: str = "ridge"

    def __init__(self, alpha: float = 10.0, feature_cols: list[str] | None = None) -> None:
        self.alpha = float(alpha)
        self.feature_cols = feature_cols
        self.pipeline: Pipeline = Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
                ("ridge", Ridge(alpha=self.alpha)),
            ]
        )

    def fit(self, X: pd.DataFrame, y: pd.Series | np.ndarray) -> RidgeBaseline:
        if self.feature_cols is None:
            self.feature_cols = get_feature_columns(X, include_cams=True)
        X_mat = X[self.feature_cols].to_numpy(dtype=float)
        y_vec = np.asarray(y, dtype=float)
        self.pipeline.fit(X_mat, y_vec)
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        if self.feature_cols is None:
            raise RuntimeError("RidgeBaseline must be fitted before calling predict().")
        X_mat = X[self.feature_cols].to_numpy(dtype=float)
        preds = self.pipeline.predict(X_mat)
        return np.clip(preds, 0.0, None)
