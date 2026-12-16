"""Apples-to-apples evaluation harness comparing experiments against production baselines.

All production baselines and experimental candidates are scored on the EXACT same
expanding-window time-series CV folds from ``pm25_ops.modeling.train``, using the
same MAE / RMSE / Exceedance F1 metrics and leak-free ``SplitConformalInterval``
90% empirical coverage.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from pm25_ops.features.pipeline import (
    CAMS_COL,
    CAMS_RAW_COL,
    TARGET_COL,
    build_features,
    get_feature_columns,
)
from pm25_ops.modeling.baselines import (
    PersistenceBaseline,
    RawCamsBaseline,
    SeasonalNaive24hBaseline,
    compute_metrics,
)
from pm25_ops.modeling.conformal import SplitConformalInterval, compute_interval_coverage
from pm25_ops.modeling.train import (
    LightGBMForecaster,
    TimeSeriesFold,
    build_model_factories,
    expanding_window_splits,
)

from .drive_sync import WorkspacePaths, sync_results_to_drive

THAI_PCD_RED_LIMIT: float = 75.1

LEADERBOARD_COLUMNS: tuple[str, ...] = (
    "experiment_group",
    "city_id",
    "horizon_h",
    "model_name",
    "is_experimental",
    "cv_mae",
    "cv_rmse",
    "exceedance_f1_37_5",
    "exceedance_f1_75_1",
    "conformal_coverage_90",
    "delta_vs_prod_champion_mae",
    "beats_prod_champion",
    "notes",
)

_NON_FEATURE_PREFIXES: tuple[str, ...] = ("target_",)
_NON_FEATURE_COLUMNS: frozenset[str] = frozenset(
    {
        "city_id",
        "timestamp_utc",
        "forecast_issue_time_utc",
        "target_time_utc",
        "horizon_h",
        "target_pm2_5",
        "target_cams_residual",
        "pm2_5",
        "pm2_5_is_interpolated",
        "target_source",
    }
)


@dataclass
class ExperimentSpec:
    """Declarative specification for one experimental model/feature candidate."""

    name: str
    model_factory: Callable[[], Any] | None = None
    feature_fn: Callable[[pd.DataFrame, int], pd.DataFrame] | None = None
    notes: str = ""


class _DataFrameEstimatorAdapter:
    """Wrap raw sklearn-like estimators so they accept full feature DataFrames."""

    def __init__(self, estimator: Any, feature_cols: list[str]) -> None:
        self.estimator = estimator
        self.feature_cols = list(feature_cols)

    def fit(self, X: pd.DataFrame, y: pd.Series | np.ndarray) -> _DataFrameEstimatorAdapter:
        self.estimator.fit(X[self.feature_cols], np.asarray(y, dtype=float))
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        preds = np.asarray(self.estimator.predict(X[self.feature_cols]), dtype=float)
        return np.clip(preds, 0.0, None)


def _prepare_estimator(model: Any, feature_cols: list[str]) -> Any:
    """Bind ``feature_cols`` cleanly for both ``pm25_ops`` and raw sklearn estimators."""
    if hasattr(model, "feature_cols"):
        if model.feature_cols is None:
            model.feature_cols = list(feature_cols)
        return model
    if isinstance(model, (PersistenceBaseline, SeasonalNaive24hBaseline, RawCamsBaseline)):
        return model
    if getattr(model, "accepts_dataframe", False):
        return model
    return _DataFrameEstimatorAdapter(model, feature_cols)


def _binary_f1_at(y_true: np.ndarray, y_pred: np.ndarray, threshold: float) -> float:
    valid = np.isfinite(y_true) & np.isfinite(y_pred)
    if not np.any(valid):
        return float("nan")
    yt_pos = y_true[valid] > threshold
    yp_pos = y_pred[valid] > threshold
    tp = int(np.sum(yt_pos & yp_pos))
    fp = int(np.sum((~yt_pos) & yp_pos))
    fn = int(np.sum(yt_pos & (~yp_pos)))
    denom = 2 * tp + fp + fn
    if denom == 0:
        return float("nan")
    return float(2 * tp / denom)


def _trainable_row_mask(feat_df: pd.DataFrame) -> pd.Series:
    """Mirror ``pm25_ops.features.pipeline.select_trainable_rows`` as a boolean mask."""
    subset = [TARGET_COL]
    if "pm2_5_current" in feat_df.columns:
        subset.append("pm2_5_current")
    if CAMS_RAW_COL in feat_df.columns and CAMS_COL in feat_df.columns:
        subset.append(CAMS_COL)
    return feat_df[subset].notna().all(axis=1)


def _detect_added_feature_cols(
    base_df: pd.DataFrame,
    exp_df: pd.DataFrame,
    base_feature_cols: list[str],
) -> list[str]:
    """Identify numeric columns newly introduced by ``ExperimentSpec.feature_fn``."""
    base_cols = set(base_df.columns)
    feature_cols = list(base_feature_cols)
    for col in exp_df.columns:
        if col in base_cols or col in feature_cols or col in _NON_FEATURE_COLUMNS:
            continue
        if any(col.startswith(pref) for pref in _NON_FEATURE_PREFIXES):
            continue
        if pd.api.types.is_numeric_dtype(exp_df[col]):
            feature_cols.append(col)
    return feature_cols


def _compute_oof_conformal_coverage_90(
    fold_true: list[np.ndarray],
    fold_pred: list[np.ndarray],
) -> float:
    """Compute leak-free 90% empirical coverage via ``SplitConformalInterval``.

    When multiple expanding-window folds exist, calibrates on strictly earlier folds
    ``0..i-1`` and scores empirical coverage on fold ``i``. For a single fold, splits
    chronologically 50/50 into calibration and evaluation halves.
    """
    if not fold_true:
        return float("nan")

    eval_true_parts: list[np.ndarray] = []
    eval_lo_parts: list[np.ndarray] = []
    eval_hi_parts: list[np.ndarray] = []

    if len(fold_true) >= 2:
        for i in range(1, len(fold_true)):
            cal_y = np.concatenate(fold_true[:i])
            cal_p = np.concatenate(fold_pred[:i])
            mask_cal = np.isfinite(cal_y) & np.isfinite(cal_p)
            if not np.any(mask_cal):
                continue
            conformal = SplitConformalInterval(alphas=(0.10,)).fit(cal_y[mask_cal], cal_p[mask_cal])
            intervals = conformal.predict(fold_pred[i])
            eval_true_parts.append(fold_true[i])
            eval_lo_parts.append(intervals["pred_lower_90"].to_numpy(dtype=float))
            eval_hi_parts.append(intervals["pred_upper_90"].to_numpy(dtype=float))
    else:
        yt = fold_true[0]
        yp = fold_pred[0]
        split = len(yt) // 2
        if split >= 1 and len(yt) - split >= 1:
            mask_cal = np.isfinite(yt[:split]) & np.isfinite(yp[:split])
            if np.any(mask_cal):
                conformal = SplitConformalInterval(alphas=(0.10,)).fit(
                    yt[:split][mask_cal], yp[:split][mask_cal]
                )
                intervals = conformal.predict(yp[split:])
                eval_true_parts.append(yt[split:])
                eval_lo_parts.append(intervals["pred_lower_90"].to_numpy(dtype=float))
                eval_hi_parts.append(intervals["pred_upper_90"].to_numpy(dtype=float))

    if not eval_true_parts:
        return float("nan")

    cov = compute_interval_coverage(
        np.concatenate(eval_true_parts),
        np.concatenate(eval_lo_parts),
        np.concatenate(eval_hi_parts),
    )
    return float(cov["empirical_coverage"])


def _evaluate_candidate_on_folds(
    feat_df: pd.DataFrame,
    folds: list[TimeSeriesFold],
    factory: Callable[[], Any],
    feature_cols: list[str],
    *,
    has_cams: bool,
    include_conformal: bool,
) -> dict[str, float]:
    fold_true: list[np.ndarray] = []
    fold_pred: list[np.ndarray] = []
    fold_cams: list[np.ndarray] = []

    for fold in folds:
        train_df = feat_df.iloc[fold.train_idx]
        val_df = feat_df.iloc[fold.val_idx]
        model = _prepare_estimator(factory(), feature_cols)
        model.fit(train_df, train_df[TARGET_COL])
        fold_true.append(val_df[TARGET_COL].to_numpy(dtype=float))
        fold_pred.append(np.asarray(model.predict(val_df), dtype=float))
        if has_cams:
            fold_cams.append(val_df[CAMS_COL].to_numpy(dtype=float))

    y_true_all = np.concatenate(fold_true)
    y_pred_all = np.concatenate(fold_pred)
    y_cams_all = np.concatenate(fold_cams) if has_cams else None

    metrics = compute_metrics(y_true_all, y_pred_all, y_cams=y_cams_all)
    f1_75_1 = _binary_f1_at(y_true_all, y_pred_all, THAI_PCD_RED_LIMIT)
    cov_90 = (
        _compute_oof_conformal_coverage_90(fold_true, fold_pred)
        if include_conformal
        else float("nan")
    )

    return {
        "cv_mae": float(metrics["mae"]),
        "cv_rmse": float(metrics["rmse"]),
        "exceedance_f1_37_5": float(metrics["exceedance_f1_37_5"]),
        "exceedance_f1_75_1": float(f1_75_1),
        "conformal_coverage_90": float(cov_90),
    }


def load_city_dataset(processed_dir: str | Path, city_id: str) -> pd.DataFrame:
    """Load a processed hourly city dataset (``<city_id>.parquet`` or ``.csv``)."""
    base = Path(processed_dir)
    slug = city_id.lower()
    parquet_path = base / f"{slug}.parquet"
    csv_path = base / f"{slug}.csv"

    if parquet_path.exists():
        df = pd.read_parquet(parquet_path)
    elif csv_path.exists():
        df = pd.read_csv(csv_path)
    else:
        raise FileNotFoundError(
            f"No processed dataset found for '{city_id}' at {parquet_path} or {csv_path}."
        )

    if "timestamp_utc" in df.columns:
        df["timestamp_utc"] = pd.to_datetime(df["timestamp_utc"], utc=True)
        df = df.sort_values("timestamp_utc").reset_index(drop=True)
    return df


def run_benchmark(
    df: pd.DataFrame,
    city_id: str,
    horizon_h: int,
    experiments: Sequence[ExperimentSpec] = (),
    include_production_baselines: bool = True,
    include_conformal: bool = True,
    paths: WorkspacePaths | None = None,
    experiment_group: str = "default",
    n_splits: int = 3,
) -> pd.DataFrame:
    """Benchmark experimental specs against ``pm25_ops`` production baselines on identical folds.

    Returns a DataFrame sorted by ``cv_mae`` ascending. When ``paths`` is supplied,
    appends results to ``paths.results_dir / 'leaderboard.csv'`` and syncs to Drive.
    """
    raw_feat = build_features(df, horizon_h=horizon_h, include_target=True)
    if raw_feat.empty:
        raise ValueError("Input DataFrame produced an empty feature table.")

    trainable_mask = _trainable_row_mask(raw_feat)
    base_feat_df = raw_feat.loc[trainable_mask].reset_index(drop=True)
    base_feature_cols = get_feature_columns(base_feat_df, include_cams=True)
    has_cams = CAMS_COL in base_feat_df.columns and bool(base_feat_df[CAMS_COL].notna().all())

    folds = list(expanding_window_splits(base_feat_df, n_splits=n_splits, gap_hours=horizon_h))
    if not folds:
        raise RuntimeError(
            f"No valid expanding-window CV folds produced for {city_id} +{horizon_h}h."
        )

    rows: list[dict[str, Any]] = []

    if include_production_baselines:
        prod_factories = build_model_factories(base_feature_cols, has_cams=has_cams)
        for model_name, factory in prod_factories.items():
            scores = _evaluate_candidate_on_folds(
                base_feat_df,
                folds,
                factory,
                base_feature_cols,
                has_cams=has_cams,
                include_conformal=include_conformal,
            )
            rows.append(
                {
                    "experiment_group": experiment_group,
                    "city_id": city_id,
                    "horizon_h": int(horizon_h),
                    "model_name": model_name,
                    "is_experimental": False,
                    **scores,
                    "notes": "production baseline",
                }
            )

    for spec in experiments:
        if spec.feature_fn is not None:
            exp_raw = spec.feature_fn(raw_feat.copy(), horizon_h)
            if len(exp_raw) == len(raw_feat):
                exp_feat_df = exp_raw.loc[trainable_mask].reset_index(drop=True)
            else:
                exp_feat_df = spec.feature_fn(base_feat_df.copy(), horizon_h).reset_index(drop=True)
            if len(exp_feat_df) != len(base_feat_df):
                raise ValueError(
                    f"Experiment '{spec.name}' feature_fn changed row count "
                    f"({len(exp_feat_df)} != {len(base_feat_df)}); folds must stay aligned."
                )
            exp_feature_cols = _detect_added_feature_cols(raw_feat, exp_raw, base_feature_cols)
        else:
            exp_feat_df = base_feat_df
            exp_feature_cols = base_feature_cols

        if spec.model_factory is not None:
            factory = spec.model_factory
        else:
            default_mode = "cams_residual" if has_cams else "direct"
            factory = lambda mode=default_mode, cols=exp_feature_cols: LightGBMForecaster(  # noqa: E731
                mode=mode, feature_cols=cols
            )

        scores = _evaluate_candidate_on_folds(
            exp_feat_df,
            folds,
            factory,
            exp_feature_cols,
            has_cams=has_cams,
            include_conformal=include_conformal,
        )
        rows.append(
            {
                "experiment_group": experiment_group,
                "city_id": city_id,
                "horizon_h": int(horizon_h),
                "model_name": spec.name,
                "is_experimental": True,
                **scores,
                "notes": spec.notes,
            }
        )

    if not rows:
        return pd.DataFrame(columns=list(LEADERBOARD_COLUMNS))

    result_df = pd.DataFrame(rows)

    prod_maes = result_df.loc[~result_df["is_experimental"], "cv_mae"].to_numpy(dtype=float)
    finite_prod = prod_maes[np.isfinite(prod_maes)]
    prod_champion_mae = float(np.min(finite_prod)) if finite_prod.size > 0 else float("nan")

    result_df["delta_vs_prod_champion_mae"] = result_df["cv_mae"] - prod_champion_mae
    result_df["beats_prod_champion"] = (
        np.isfinite(result_df["cv_mae"])
        & np.isfinite(prod_champion_mae)
        & (result_df["cv_mae"] < prod_champion_mae)
    )

    result_df = (
        result_df[list(LEADERBOARD_COLUMNS)]
        .sort_values("cv_mae", ascending=True, na_position="last")
        .reset_index(drop=True)
    )

    if paths is not None:
        paths.results_dir.mkdir(parents=True, exist_ok=True)
        leaderboard_path = paths.results_dir / "leaderboard.csv"
        if leaderboard_path.exists() and leaderboard_path.stat().st_size > 0:
            existing = pd.read_csv(leaderboard_path)
            combined = pd.concat([existing, result_df], ignore_index=True)
            combined.to_csv(leaderboard_path, index=False)
        else:
            result_df.to_csv(leaderboard_path, index=False)
        sync_results_to_drive(paths)

    return result_df


__all__ = [
    "LEADERBOARD_COLUMNS",
    "THAI_PCD_RED_LIMIT",
    "ExperimentSpec",
    "load_city_dataset",
    "run_benchmark",
]
