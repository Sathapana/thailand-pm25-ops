"""Expanding-window time-series CV, LightGBM training, and MLflow tracking.

CLI usage:
    python -m pm25_ops.modeling.train --city bangkok --horizons 6 24
    python -m pm25_ops.modeling.train --city bangkok --horizons 6 24 --synthetic-smoke
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import pickle
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd

from pm25_ops.features.pipeline import (
    CAMS_COL,
    TARGET_COL,
    build_features,
    describe_target_source,
    get_feature_columns,
    select_trainable_rows,
)
from pm25_ops.modeling.baselines import (
    PersistenceBaseline,
    RawCamsBaseline,
    RidgeBaseline,
    SeasonalNaive24hBaseline,
    compute_metrics,
)

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class TimeSeriesFold:
    """Index slices for a single leakage-free expanding-window CV fold."""

    fold_id: int
    train_idx: np.ndarray
    val_idx: np.ndarray


def expanding_window_splits(
    df: pd.DataFrame,
    n_splits: int = 3,
    gap_hours: int = 24,
    min_train_fraction: float = 0.5,
) -> Iterator[TimeSeriesFold]:
    """Yield strictly non-overlapping expanding-window time-series CV splits.

    Enforces a temporal purge gap of at least ``gap_hours`` between the last
    training row's ``forecast_issue_time_utc`` and the first validation row's
    ``forecast_issue_time_utc`` so that ``train.target_time_utc.max()`` is
    strictly earlier than ``val.forecast_issue_time_utc.min()``.
    """
    if n_splits < 1:
        raise ValueError(f"n_splits must be >= 1, got {n_splits}")
    if "forecast_issue_time_utc" not in df.columns:
        raise KeyError("DataFrame must contain 'forecast_issue_time_utc'.")

    issue_times = pd.to_datetime(df["forecast_issue_time_utc"], utc=True)
    if not issue_times.is_monotonic_increasing:
        raise ValueError("DataFrame must be sorted by 'forecast_issue_time_utc' ascending.")

    n = len(df)
    min_train = max(48, int(n * min_train_fraction))
    remaining = n - min_train - n_splits * max(1, gap_hours)
    if remaining < n_splits * 12:
        raise ValueError(
            f"Not enough rows ({n}) for n_splits={n_splits} with gap_hours={gap_hours}."
        )

    val_size = max(12, remaining // n_splits)
    gap_delta = pd.Timedelta(hours=int(gap_hours))

    for fold_id in range(n_splits):
        train_end_pos = min_train + fold_id * val_size
        if train_end_pos >= n:
            break
        train_end_ts = issue_times.iloc[train_end_pos - 1]
        # Strict purge: validation starts strictly after train_end_ts + gap_delta
        val_start_candidates = np.flatnonzero(issue_times.to_numpy() > (train_end_ts + gap_delta))
        if val_start_candidates.size == 0:
            break
        val_start_pos = int(val_start_candidates[0])
        val_end_pos = min(n, val_start_pos + val_size)
        if val_end_pos <= val_start_pos:
            break

        train_idx = np.arange(0, train_end_pos, dtype=int)
        val_idx = np.arange(val_start_pos, val_end_pos, dtype=int)
        yield TimeSeriesFold(fold_id=fold_id, train_idx=train_idx, val_idx=val_idx)


def generate_synthetic_bangkok_data(
    n_hours: int = 24 * 60,
    start_utc: str = "2024-12-15T00:00:00Z",
    seed: int = 42,
    city_id: str = "bangkok",
) -> pd.DataFrame:
    """Generate physically plausible offline Bangkok hourly AQ + weather + CAMS data."""
    rng = np.random.default_rng(seed)
    timestamps = pd.date_range(start=start_utc, periods=n_hours, freq="h", tz="UTC")
    hours_bkk = (timestamps.hour + 7) % 24
    days = np.arange(n_hours) / 24.0

    # Diurnal boundary layer (shallow at night, deep mid-afternoon)
    blh = np.clip(
        650.0 + 450.0 * np.sin(2.0 * np.pi * (hours_bkk - 8) / 24.0) + rng.normal(0, 80, n_hours),
        120.0,
        2200.0,
    )
    wind_speed = np.clip(
        2.5 + 1.8 * np.sin(2.0 * np.pi * days / 7.0) + rng.normal(0, 0.7, n_hours),
        0.2,
        12.0,
    )
    wind_dir = (rng.uniform(0, 360, n_hours)) % 360.0
    precip = np.where(rng.random(n_hours) < 0.08, rng.exponential(3.5, n_hours), 0.0)
    temp = 29.0 + 4.5 * np.sin(2.0 * np.pi * (hours_bkk - 9) / 24.0) + rng.normal(0, 0.8, n_hours)
    rh = np.clip(68.0 - 15.0 * np.sin(2.0 * np.pi * (hours_bkk - 9) / 24.0) + rng.normal(0, 4, n_hours), 25.0, 99.0)
    pressure = 1011.0 + rng.normal(0, 2.0, n_hours)

    # Simulate realistic dry-season stagnation episodes + diurnal rush-hour PM2.5
    episode_wave = 22.0 + 26.0 * np.clip(np.sin(2.0 * np.pi * days / 14.0), -0.4, 1.0)
    diurnal_rush = 7.0 * np.cos(2.0 * np.pi * (hours_bkk - 7) / 24.0)
    weather_effect = -2.2 * wind_speed - 0.015 * (blh - 600.0) - 3.5 * np.minimum(precip, 5.0)

    pm25 = np.zeros(n_hours, dtype=float)
    pm25[0] = 32.0
    for t in range(1, n_hours):
        target_level = max(6.0, episode_wave[t] + diurnal_rush[t] + weather_effect[t])
        pm25[t] = np.clip(
            0.72 * pm25[t - 1] + 0.28 * target_level + rng.normal(0, 2.2),
            4.0,
            140.0,
        )

    # CAMS 0.4-deg coarse forecast: smoothed + slightly attenuated peaks + systematic weather bias
    cams_forecast = np.clip(
        0.82 * pd.Series(pm25).rolling(6, min_periods=1).mean().to_numpy()
        + 4.5
        + rng.normal(0, 3.8, n_hours),
        4.0,
        130.0,
    )

    return pd.DataFrame(
        {
            "city_id": city_id,
            "timestamp_utc": timestamps,
            "pm2_5": pm25,
            "pm10": pm25 * 1.45 + rng.uniform(2.0, 6.0, n_hours),
            "temperature_2m": temp,
            "relative_humidity_2m": rh,
            "precipitation": precip,
            "wind_speed_10m": wind_speed,
            "wind_direction_10m": wind_dir,
            "boundary_layer_height": blh,
            "surface_pressure": pressure,
            "cams_pm2_5_forecast": cams_forecast,
        }
    )


class LightGBMForecaster:
    """LightGBM regressor supporting both direct PM2.5 and CAMS-residual modes."""

    def __init__(
        self,
        mode: str = "direct",
        feature_cols: list[str] | None = None,
        params: dict[str, Any] | None = None,
    ) -> None:
        if mode not in {"direct", "cams_residual"}:
            raise ValueError(f"mode must be 'direct' or 'cams_residual', got {mode!r}")
        self.mode = mode
        self.name = f"lgbm_{mode}"
        self.feature_cols = feature_cols
        self.params: dict[str, Any] = {
            "objective": "regression",
            "n_estimators": 150,
            "learning_rate": 0.05,
            "num_leaves": 31,
            "min_child_samples": 20,
            "subsample": 0.8,
            "colsample_bytree": 0.8,
            "random_state": 42,
            "n_jobs": 2,
            "verbose": -1,
        }
        if params:
            self.params.update(params)
        self.model: lgb.LGBMRegressor | None = None

    def fit(self, X: pd.DataFrame, y: pd.Series | np.ndarray) -> LightGBMForecaster:
        if self.feature_cols is None:
            self.feature_cols = get_feature_columns(X, include_cams=True)
        X_mat = X[self.feature_cols]
        if self.mode == "cams_residual":
            if CAMS_COL not in X.columns:
                raise KeyError(f"CAMS residual mode requires '{CAMS_COL}' column.")
            target = np.asarray(y, dtype=float) - X[CAMS_COL].to_numpy(dtype=float)
        else:
            target = np.asarray(y, dtype=float)

        self.model = lgb.LGBMRegressor(**self.params)
        self.model.fit(X_mat, target)
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        if self.model is None or self.feature_cols is None:
            raise RuntimeError("LightGBMForecaster must be fitted before calling predict().")
        raw_pred = self.model.predict(X[self.feature_cols])
        if self.mode == "cams_residual":
            preds = X[CAMS_COL].to_numpy(dtype=float) + raw_pred
        else:
            preds = raw_pred
        return np.clip(np.asarray(preds, dtype=float), 0.0, None)


def build_model_factories(
    feature_cols: list[str],
    *,
    has_cams: bool,
    lgbm_params: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Candidate models for one horizon: zero-ML floors, ridge and both LightGBM modes."""
    factories: dict[str, Any] = {
        "persistence": lambda: PersistenceBaseline(),
        "seasonal_naive_24h": lambda: SeasonalNaive24hBaseline(),
        "ridge": lambda: RidgeBaseline(alpha=10.0, feature_cols=feature_cols),
        "lgbm_direct": lambda: LightGBMForecaster(
            mode="direct", feature_cols=feature_cols, params=lgbm_params
        ),
    }
    if has_cams:
        factories["raw_cams"] = lambda: RawCamsBaseline()
        factories["lgbm_cams_residual"] = lambda: LightGBMForecaster(
            mode="cams_residual", feature_cols=feature_cols, params=lgbm_params
        )
    return factories


def cross_validate_models(
    feat_df: pd.DataFrame,
    folds: list[TimeSeriesFold],
    model_factories: dict[str, Any],
    *,
    has_cams: bool,
) -> dict[str, dict[str, Any]]:
    """Expanding-window CV for every candidate; keeps out-of-fold arrays for calibration.

    Returns ``{name: {"metrics", "oof_true", "oof_pred"}}``.
    """
    results: dict[str, dict[str, Any]] = {}
    for model_name, factory in model_factories.items():
        oof_true: list[np.ndarray] = []
        oof_pred: list[np.ndarray] = []
        oof_cams: list[np.ndarray] = []
        for fold in folds:
            train_df = feat_df.iloc[fold.train_idx]
            val_df = feat_df.iloc[fold.val_idx]
            model = factory()
            model.fit(train_df, train_df[TARGET_COL])
            oof_true.append(val_df[TARGET_COL].to_numpy(dtype=float))
            oof_pred.append(np.asarray(model.predict(val_df), dtype=float))
            if has_cams:
                oof_cams.append(val_df[CAMS_COL].to_numpy(dtype=float))
        y_true_all = np.concatenate(oof_true)
        y_pred_all = np.concatenate(oof_pred)
        y_cams_all = np.concatenate(oof_cams) if has_cams else None
        results[model_name] = {
            "metrics": compute_metrics(y_true_all, y_pred_all, y_cams=y_cams_all),
            "oof_true": y_true_all,
            "oof_pred": y_pred_all,
        }
    return results


def _log_to_mlflow_or_local(
    tracking_uri: str,
    experiment_name: str,
    run_name: str,
    params: dict[str, Any],
    metrics: dict[str, Any],
    artifact_obj: Any | None = None,
    artifact_filename: str = "model.pkl",
) -> str:
    """Log run to MLflow if available, otherwise persist to local JSON/pickle fallback."""
    clean_metrics = {
        k: float(v)
        for k, v in metrics.items()
        if isinstance(v, (int, float, np.floating, np.integer)) and np.isfinite(float(v))
    }

    try:
        import mlflow  # type: ignore[import-untyped]

        uri = tracking_uri
        if "://" not in uri:
            store_dir = Path(uri).resolve()
            store_dir.mkdir(parents=True, exist_ok=True)
            uri = f"sqlite:///{(store_dir / 'mlflow.db').as_posix()}"
        mlflow.set_tracking_uri(uri)
        mlflow.set_experiment(experiment_name)
        with mlflow.start_run(run_name=run_name) as run:
            mlflow.log_params({k: str(v) for k, v in params.items()})
            mlflow.log_metrics(clean_metrics)
            if artifact_obj is not None:
                tmp_dir = Path(tracking_uri) / "_tmp_artifacts" if "://" not in tracking_uri else Path("./mlruns/_tmp_artifacts")
                tmp_dir.mkdir(parents=True, exist_ok=True)
                art_path = tmp_dir / artifact_filename
                with art_path.open("wb") as f:
                    pickle.dump(artifact_obj, f)
                mlflow.log_artifact(str(art_path), artifact_path="model")
            return str(run.info.run_id)
    except ImportError:
        logger.warning(
            "mlflow is not installed; writing local run manifest under %s/local_fallback.",
            tracking_uri,
        )
        base_dir = Path(tracking_uri) if "://" not in tracking_uri else Path("./mlruns")
        run_dir = base_dir / "local_fallback" / run_name
        run_dir.mkdir(parents=True, exist_ok=True)
        manifest = {
            "experiment_name": experiment_name,
            "run_name": run_name,
            "params": params,
            "metrics": clean_metrics,
        }
        (run_dir / "run_manifest.json").write_text(
            json.dumps(manifest, indent=2), encoding="utf-8"
        )
        if artifact_obj is not None:
            with (run_dir / artifact_filename).open("wb") as f:
                pickle.dump(artifact_obj, f)
        return f"local-{run_name}"


def train_and_evaluate_horizon(
    raw_df: pd.DataFrame,
    horizon_h: int,
    *,
    city_id: str = "bangkok",
    n_splits: int = 3,
    tracking_uri: str = "./mlruns",
    experiment_name: str = "pm25-ops-level1",
    lgbm_params: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Run expanding-window CV across all baselines and LightGBM modes for one horizon."""
    feat_df = build_features(raw_df, horizon_h=horizon_h, include_target=True)
    feat_df = select_trainable_rows(feat_df)
    target_source = describe_target_source(raw_df)
    feature_cols = get_feature_columns(feat_df, include_cams=True)
    has_cams = CAMS_COL in feat_df.columns and feat_df[CAMS_COL].notna().all()

    folds = list(expanding_window_splits(feat_df, n_splits=n_splits, gap_hours=horizon_h))
    if not folds:
        raise RuntimeError(f"No valid expanding-window CV folds produced for horizon={horizon_h}h.")

    model_factories = build_model_factories(feature_cols, has_cams=has_cams, lgbm_params=lgbm_params)
    cv_results = cross_validate_models(feat_df, folds, model_factories, has_cams=has_cams)
    for model_name, result in cv_results.items():
        result["run_id"] = _log_to_mlflow_or_local(
            tracking_uri=tracking_uri,
            experiment_name=experiment_name,
            run_name=f"{city_id}_h{horizon_h}_{model_name}",
            params={
                "city_id": city_id,
                "horizon_h": horizon_h,
                "model_name": model_name,
                "n_splits": len(folds),
                "n_features": len(feature_cols),
                "target_source": target_source,
            },
            metrics=result["metrics"],
            artifact_obj=None,
        )

    # Select winning candidate across all servable models (lowest finite CV MAE)
    # and fit final production artifact on full data.
    ranked_candidates = sorted(
        (m for m in cv_results if math.isfinite(float(cv_results[m]["metrics"]["mae"]))),
        key=lambda m: float(cv_results[m]["metrics"]["mae"]),
    )
    if not ranked_candidates:
        raise RuntimeError(f"No candidate model produced finite CV MAE for {city_id} +{horizon_h}h.")
    winner_name = ranked_candidates[0]
    winner_model = model_factories[winner_name]()
    winner_model.fit(feat_df, feat_df[TARGET_COL])

    winner_run_id = _log_to_mlflow_or_local(
        tracking_uri=tracking_uri,
        experiment_name=experiment_name,
        run_name=f"{city_id}_h{horizon_h}_{winner_name}_final",
        params={
            "city_id": city_id,
            "horizon_h": horizon_h,
            "model_name": winner_name,
            "feature_cols": ",".join(feature_cols),
            "stage": "final_fit",
            "target_source": target_source,
        },
        metrics=cv_results[winner_name]["metrics"],
        artifact_obj=winner_model,
        artifact_filename=f"{city_id}_h{horizon_h}_{winner_name}.pkl",
    )

    ts = pd.to_datetime(feat_df["forecast_issue_time_utc"], utc=True)
    return {
        "city_id": city_id,
        "horizon_h": horizon_h,
        "n_folds": len(folds),
        "winner_model": winner_name,
        "winner_run_id": winner_run_id,
        "winner_estimator": winner_model,
        "ranking": ranked_candidates,
        "feature_cols": feature_cols,
        "n_train_rows": int(len(feat_df)),
        "train_start_utc": ts.min().isoformat(),
        "train_end_utc": ts.max().isoformat(),
        "target_source": target_source,
        "cv_results": cv_results,
    }


def _load_city_data(city: str, data_path: str | None, synthetic_smoke: bool) -> pd.DataFrame:
    if synthetic_smoke:
        return generate_synthetic_bangkok_data(n_hours=24 * 45, city_id=city)

    if data_path is not None:
        path = Path(data_path)
        if not path.exists():
            raise FileNotFoundError(f"Data file not found: {path}")
        if path.suffix.lower() == ".parquet":
            return pd.read_parquet(path)
        if path.suffix.lower() == ".csv":
            return pd.read_csv(path)
        raise ValueError(f"Unsupported data file extension: {path.suffix}")

    default_parquet = Path("data") / "processed" / f"{city}.parquet"
    if default_parquet.exists():
        return pd.read_parquet(default_parquet)

    raise FileNotFoundError(
        f"No dataset found at {default_parquet}. Run ingestion first or pass --synthetic-smoke."
    )


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train and benchmark Level 1 PM2.5 forecasting models with expanding-window CV."
    )
    parser.add_argument("--city", default="bangkok", help="Target city_id (default: bangkok)")
    parser.add_argument(
        "--horizons",
        type=int,
        nargs="+",
        default=[6, 24],
        help="Forecast horizons in hours (default: 6 24)",
    )
    parser.add_argument(
        "--n-splits", type=int, default=3, help="Number of expanding-window CV folds (default: 3)"
    )
    parser.add_argument(
        "--mlflow-tracking-uri",
        default="./mlruns",
        help="MLflow tracking URI or local directory (default: ./mlruns)",
    )
    parser.add_argument(
        "--data-path",
        default=None,
        help="Optional path to Parquet or CSV dataset (overrides default data/processed/<city>.parquet)",
    )
    parser.add_argument(
        "--synthetic-smoke",
        action="store_true",
        help="Run offline end-to-end training & CV smoke test on synthetic Bangkok data.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> dict[int, dict[str, Any]]:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    args = parse_args(argv)
    df = _load_city_data(args.city, args.data_path, args.synthetic_smoke)

    lgbm_params = {"n_estimators": 40, "num_leaves": 15} if args.synthetic_smoke else None
    summary: dict[int, dict[str, Any]] = {}

    for h in args.horizons:
        res = train_and_evaluate_horizon(
            df,
            horizon_h=int(h),
            city_id=args.city,
            n_splits=args.n_splits,
            tracking_uri=args.mlflow_tracking_uri,
            lgbm_params=lgbm_params,
        )
        summary[int(h)] = res
        win = res["winner_model"]
        wm = res["cv_results"][win]["metrics"]
        logger.info(
            "[%s +%dh] winner=%s MAE=%.3f RMSE=%.3f SS_CAMS=%s (run_id=%s)",
            args.city,
            h,
            win,
            wm["mae"],
            wm["rmse"],
            f"{wm['ss_cams']:.3f}" if wm["ss_cams"] is not None else "N/A",
            res["winner_run_id"],
        )

    return summary


if __name__ == "__main__":
    main()
