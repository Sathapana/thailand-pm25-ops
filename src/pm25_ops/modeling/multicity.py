"""Controlled multi-city benchmark: global LightGBM vs. per-city fleet LightGBM.

Compares two modeling architectures under identical leakage-free expanding-window
time-series CV folds across active cities (Level 2: Bangkok + Chiang Mai):

1. ``global_lgbm``: A single LightGBM model trained across all cities using shared
   meteorological/lag/calendar features plus ``city_code``, ``latitude``, and
   ``longitude`` (evaluated in both ``direct`` and ``cams_residual`` modes).
2. ``fleet_lgbm``: Independent per-city LightGBM models trained separately on each
   city's history (evaluated in both ``direct`` and ``cams_residual`` modes).

CLI usage:
    python -m pm25_ops.modeling.multicity --cities bangkok chiang_mai --horizons 6 24
    python -m pm25_ops.modeling.multicity --cities bangkok chiang_mai --horizons 6 24 --synthetic-smoke
"""

from __future__ import annotations

import argparse
import logging
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from pm25_ops.config import CityConfig, load_cities
from pm25_ops.features.pipeline import (
    CAMS_COL,
    TARGET_COL,
    build_features,
    get_feature_columns,
)
from pm25_ops.modeling.baselines import compute_metrics
from pm25_ops.modeling.train import (
    LightGBMForecaster,
    _log_to_mlflow_or_local,
    expanding_window_splits,
    generate_synthetic_bangkok_data,
)

logger = logging.getLogger(__name__)

GLOBAL_STATIC_FEATURE_COLUMNS: tuple[str, ...] = (
    "city_code",
    "latitude",
    "longitude",
)


def generate_synthetic_city_data(
    city_id: str,
    *,
    n_hours: int = 24 * 45,
    start_utc: str = "2024-12-15T00:00:00Z",
    seed: int | None = None,
) -> pd.DataFrame:
    """Generate physically plausible offline hourly AQ + weather + CAMS data for a city.

    Chiang Mai simulates northern valley burning-season haze with stronger diurnal
    boundary-layer swings and higher upper-tail biomass peaks than Bangkok.
    """
    norm_city = city_id.strip().lower()
    if norm_city == "bangkok":
        return generate_synthetic_bangkok_data(
            n_hours=n_hours,
            start_utc=start_utc,
            seed=42 if seed is None else seed,
            city_id="bangkok",
        )

    derived_seed = (
        seed if seed is not None else 100 + sum(ord(ch) for ch in norm_city)
    )
    rng = np.random.default_rng(derived_seed)
    timestamps = pd.date_range(start=start_utc, periods=n_hours, freq="h", tz="UTC")
    hours_bkk = (timestamps.hour + 7) % 24
    days = np.arange(n_hours) / 24.0

    if norm_city == "chiang_mai":
        # Valley topography: deeper nocturnal inversion & higher burning-season peaks
        blh = np.clip(
            520.0
            + 580.0 * np.sin(2.0 * np.pi * (hours_bkk - 8) / 24.0)
            + rng.normal(0, 75, n_hours),
            80.0,
            2300.0,
        )
        wind_speed = np.clip(
            1.7 + 1.4 * np.sin(2.0 * np.pi * days / 9.0) + rng.normal(0, 0.5, n_hours),
            0.2,
            9.0,
        )
        temp = (
            24.5
            + 7.5 * np.sin(2.0 * np.pi * (hours_bkk - 9) / 24.0)
            + rng.normal(0, 0.9, n_hours)
        )
        rh = np.clip(
            62.0
            - 20.0 * np.sin(2.0 * np.pi * (hours_bkk - 9) / 24.0)
            + rng.normal(0, 4.5, n_hours),
            20.0,
            98.0,
        )
        precip = np.where(rng.random(n_hours) < 0.05, rng.exponential(2.5, n_hours), 0.0)
        episode_wave = 38.0 + 52.0 * np.clip(np.sin(2.0 * np.pi * days / 18.0), -0.3, 1.0)
        diurnal_cycle = 10.0 * np.cos(2.0 * np.pi * (hours_bkk - 6) / 24.0)
        weather_effect = (
            -3.0 * wind_speed - 0.022 * (blh - 500.0) - 4.5 * np.minimum(precip, 5.0)
        )
        init_pm25 = 48.0
        max_pm25 = 185.0
    else:
        blh = np.clip(
            600.0
            + 420.0 * np.sin(2.0 * np.pi * (hours_bkk - 8) / 24.0)
            + rng.normal(0, 80, n_hours),
            110.0,
            2100.0,
        )
        wind_speed = np.clip(
            2.3 + 1.5 * np.sin(2.0 * np.pi * days / 8.0) + rng.normal(0, 0.6, n_hours),
            0.2,
            11.0,
        )
        temp = (
            28.0
            + 5.0 * np.sin(2.0 * np.pi * (hours_bkk - 9) / 24.0)
            + rng.normal(0, 0.8, n_hours)
        )
        rh = np.clip(
            66.0
            - 16.0 * np.sin(2.0 * np.pi * (hours_bkk - 9) / 24.0)
            + rng.normal(0, 4.0, n_hours),
            25.0,
            98.0,
        )
        precip = np.where(rng.random(n_hours) < 0.07, rng.exponential(3.0, n_hours), 0.0)
        episode_wave = 24.0 + 28.0 * np.clip(np.sin(2.0 * np.pi * days / 15.0), -0.4, 1.0)
        diurnal_cycle = 6.5 * np.cos(2.0 * np.pi * (hours_bkk - 7) / 24.0)
        weather_effect = (
            -2.4 * wind_speed - 0.016 * (blh - 580.0) - 3.8 * np.minimum(precip, 5.0)
        )
        init_pm25 = 30.0
        max_pm25 = 150.0

    wind_dir = rng.uniform(0, 360, n_hours) % 360.0
    pressure = 1010.0 + rng.normal(0, 2.2, n_hours)

    pm25 = np.zeros(n_hours, dtype=float)
    pm25[0] = init_pm25
    for t in range(1, n_hours):
        target_level = max(6.0, episode_wave[t] + diurnal_cycle[t] + weather_effect[t])
        pm25[t] = np.clip(
            0.74 * pm25[t - 1] + 0.26 * target_level + rng.normal(0, 2.6),
            4.0,
            max_pm25,
        )

    cams_forecast = np.clip(
        0.78 * pd.Series(pm25).rolling(6, min_periods=1).mean().to_numpy()
        + 5.5
        + rng.normal(0, 4.2, n_hours),
        4.0,
        max_pm25 - 10.0,
    )

    return pd.DataFrame(
        {
            "city_id": norm_city,
            "timestamp_utc": timestamps,
            "pm2_5": pm25,
            "pm10": pm25 * 1.48 + rng.uniform(2.0, 6.0, n_hours),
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


def _flatten_city_metrics(
    pooled_metrics: dict[str, Any],
    per_city_metrics: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    """Combine pooled metrics and city-prefixed metrics for MLflow logging."""
    flat: dict[str, Any] = dict(pooled_metrics)
    for city_id, metrics in per_city_metrics.items():
        for key, value in metrics.items():
            flat[f"{city_id}_{key}"] = value
    return flat


def _attach_city_metadata(
    feat_df: pd.DataFrame,
    city_id: str,
    city_code: int,
    city_cfg: CityConfig | None,
) -> pd.DataFrame:
    """Attach static geographic/identity columns required by the global model."""
    out = feat_df.copy()
    out["city_id"] = city_id
    out["city_code"] = int(city_code)
    out["latitude"] = float(city_cfg.latitude) if city_cfg is not None else 0.0
    out["longitude"] = float(city_cfg.longitude) if city_cfg is not None else 0.0
    return out


def _build_synchronized_folds(
    city_features: dict[str, pd.DataFrame],
    *,
    n_splits: int,
    gap_hours: int,
) -> list[tuple[int, pd.Timestamp, pd.Timestamp, pd.Timestamp]]:
    """Build synchronized temporal expanding-window fold boundaries across all cities.

    Splitting on the shared sorted unique ``forecast_issue_time_utc`` axis guarantees:
      1. Zero cross-city future leakage: every city's train rows satisfy
         ``forecast_issue_time_utc <= train_end_ts`` and val rows satisfy
         ``forecast_issue_time_utc > train_end_ts + gap_hours``.
      2. Identical validation windows for both ``global_lgbm`` and ``fleet_lgbm``.
    """
    all_ts = pd.concat(
        [df["forecast_issue_time_utc"] for df in city_features.values()],
        ignore_index=True,
    )
    unique_ts = pd.DataFrame(
        {"forecast_issue_time_utc": pd.to_datetime(all_ts, utc=True).drop_duplicates().sort_values()}
    ).reset_index(drop=True)

    raw_folds = list(
        expanding_window_splits(unique_ts, n_splits=n_splits, gap_hours=gap_hours)
    )
    if not raw_folds:
        raise RuntimeError(
            f"No valid synchronized expanding-window CV folds for gap_hours={gap_hours}."
        )

    bounds: list[tuple[int, pd.Timestamp, pd.Timestamp, pd.Timestamp]] = []
    for fold in raw_folds:
        train_end_ts = pd.Timestamp(unique_ts.iloc[fold.train_idx[-1]]["forecast_issue_time_utc"])
        val_start_ts = pd.Timestamp(unique_ts.iloc[fold.val_idx[0]]["forecast_issue_time_utc"])
        val_end_ts = pd.Timestamp(unique_ts.iloc[fold.val_idx[-1]]["forecast_issue_time_utc"])
        bounds.append((fold.fold_id, train_end_ts, val_start_ts, val_end_ts))
    return bounds


def benchmark_multicity_horizon(
    city_raw_dfs: dict[str, pd.DataFrame],
    horizon_h: int,
    *,
    city_configs: dict[str, CityConfig] | None = None,
    n_splits: int = 3,
    tracking_uri: str = "./mlruns",
    experiment_name: str = "pm25-ops-level2-multicity",
    lgbm_params: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Run controlled global vs. per-city fleet LightGBM benchmark for one horizon."""
    if not city_raw_dfs:
        raise ValueError("city_raw_dfs must contain at least one city.")

    cities = list(city_raw_dfs.keys())
    cfg_map = city_configs if city_configs is not None else load_cities()
    city_codes = {city_id: idx for idx, city_id in enumerate(sorted(cities))}

    city_features: dict[str, pd.DataFrame] = {}
    for city_id in cities:
        feat = build_features(
            city_raw_dfs[city_id], horizon_h=horizon_h, include_target=True
        )
        feat = feat.dropna(subset=[TARGET_COL]).reset_index(drop=True)
        city_features[city_id] = _attach_city_metadata(
            feat,
            city_id=city_id,
            city_code=city_codes[city_id],
            city_cfg=cfg_map.get(city_id),
        )

    sample_df = city_features[cities[0]]
    base_feature_cols = get_feature_columns(sample_df, include_cams=True)
    global_feature_cols = [*base_feature_cols, *GLOBAL_STATIC_FEATURE_COLUMNS]

    has_cams = all(
        CAMS_COL in df.columns and df[CAMS_COL].notna().all()
        for df in city_features.values()
    )
    modes: tuple[str, ...] = ("direct", "cams_residual") if has_cams else ("direct",)

    fold_bounds = _build_synchronized_folds(
        city_features, n_splits=n_splits, gap_hours=horizon_h
    )

    # ------------------------------------------------------------------
    # 1. Global LightGBM (1 model across all cities + city_code/lat/lon)
    # ------------------------------------------------------------------
    global_by_mode: dict[str, dict[str, Any]] = {}
    for mode in modes:
        city_oof_true: dict[str, list[np.ndarray]] = {c: [] for c in cities}
        city_oof_pred: dict[str, list[np.ndarray]] = {c: [] for c in cities}
        city_oof_cams: dict[str, list[np.ndarray]] = {c: [] for c in cities}

        for _fold_id, train_end_ts, val_start_ts, val_end_ts in fold_bounds:
            train_parts: list[pd.DataFrame] = []
            val_parts: dict[str, pd.DataFrame] = {}

            for city_id, df in city_features.items():
                ts = df["forecast_issue_time_utc"]
                tr = df.loc[ts <= train_end_ts]
                va = df.loc[(ts >= val_start_ts) & (ts <= val_end_ts)]
                if not tr.empty:
                    train_parts.append(tr)
                if not va.empty:
                    val_parts[city_id] = va

            if not train_parts or not val_parts:
                continue

            train_all = pd.concat(train_parts, ignore_index=True)
            model = LightGBMForecaster(
                mode=mode,
                feature_cols=global_feature_cols,
                params=lgbm_params,
            )
            model.fit(train_all, train_all[TARGET_COL])

            for city_id, val_df in val_parts.items():
                preds = model.predict(val_df)
                city_oof_true[city_id].append(val_df[TARGET_COL].to_numpy(dtype=float))
                city_oof_pred[city_id].append(np.asarray(preds, dtype=float))
                if has_cams:
                    city_oof_cams[city_id].append(val_df[CAMS_COL].to_numpy(dtype=float))

        per_city_metrics: dict[str, dict[str, Any]] = {}
        pooled_true: list[np.ndarray] = []
        pooled_pred: list[np.ndarray] = []
        pooled_cams: list[np.ndarray] = []

        for city_id in cities:
            y_t = np.concatenate(city_oof_true[city_id])
            y_p = np.concatenate(city_oof_pred[city_id])
            y_c = np.concatenate(city_oof_cams[city_id]) if has_cams else None
            per_city_metrics[city_id] = compute_metrics(y_t, y_p, y_cams=y_c)
            pooled_true.append(y_t)
            pooled_pred.append(y_p)
            if y_c is not None:
                pooled_cams.append(y_c)

        pooled_metrics = compute_metrics(
            np.concatenate(pooled_true),
            np.concatenate(pooled_pred),
            y_cams=np.concatenate(pooled_cams) if has_cams else None,
        )

        run_id = _log_to_mlflow_or_local(
            tracking_uri=tracking_uri,
            experiment_name=experiment_name,
            run_name=f"global_lgbm_{mode}_h{horizon_h}",
            params={
                "strategy": "global_lgbm",
                "mode": mode,
                "cities": ",".join(cities),
                "horizon_h": horizon_h,
                "n_splits": len(fold_bounds),
                "n_features": len(global_feature_cols),
                "static_features": ",".join(GLOBAL_STATIC_FEATURE_COLUMNS),
            },
            metrics=_flatten_city_metrics(pooled_metrics, per_city_metrics),
            artifact_obj=None,
        )

        global_by_mode[mode] = {
            "pooled_metrics": pooled_metrics,
            "per_city_metrics": per_city_metrics,
            "run_id": run_id,
        }

    best_global_mode = min(
        modes, key=lambda m: global_by_mode[m]["pooled_metrics"]["mae"]
    )

    # ------------------------------------------------------------------
    # 2. Fleet LightGBM (independent per-city LightGBM models)
    # ------------------------------------------------------------------
    fleet_by_mode: dict[str, dict[str, Any]] = {}
    for mode in modes:
        per_city_metrics = {}
        city_run_ids: dict[str, str] = {}
        pooled_true = []
        pooled_pred = []
        pooled_cams = []

        for city_id in cities:
            df = city_features[city_id]
            ts = df["forecast_issue_time_utc"]
            oof_t: list[np.ndarray] = []
            oof_p: list[np.ndarray] = []
            oof_c: list[np.ndarray] = []

            for _fold_id, train_end_ts, val_start_ts, val_end_ts in fold_bounds:
                tr = df.loc[ts <= train_end_ts]
                va = df.loc[(ts >= val_start_ts) & (ts <= val_end_ts)]
                if tr.empty or va.empty:
                    continue

                model = LightGBMForecaster(
                    mode=mode,
                    feature_cols=base_feature_cols,
                    params=lgbm_params,
                )
                model.fit(tr, tr[TARGET_COL])
                preds = model.predict(va)

                oof_t.append(va[TARGET_COL].to_numpy(dtype=float))
                oof_p.append(np.asarray(preds, dtype=float))
                if has_cams:
                    oof_c.append(va[CAMS_COL].to_numpy(dtype=float))

            y_t = np.concatenate(oof_t)
            y_p = np.concatenate(oof_p)
            y_c = np.concatenate(oof_c) if has_cams else None
            city_m = compute_metrics(y_t, y_p, y_cams=y_c)
            per_city_metrics[city_id] = city_m

            city_run_ids[city_id] = _log_to_mlflow_or_local(
                tracking_uri=tracking_uri,
                experiment_name=experiment_name,
                run_name=f"fleet_lgbm_{mode}_{city_id}_h{horizon_h}",
                params={
                    "strategy": "fleet_lgbm",
                    "mode": mode,
                    "city_id": city_id,
                    "horizon_h": horizon_h,
                    "n_splits": len(fold_bounds),
                    "n_features": len(base_feature_cols),
                },
                metrics=city_m,
                artifact_obj=None,
            )

            pooled_true.append(y_t)
            pooled_pred.append(y_p)
            if y_c is not None:
                pooled_cams.append(y_c)

        pooled_metrics = compute_metrics(
            np.concatenate(pooled_true),
            np.concatenate(pooled_pred),
            y_cams=np.concatenate(pooled_cams) if has_cams else None,
        )
        city_run_ids["_pooled"] = _log_to_mlflow_or_local(
            tracking_uri=tracking_uri,
            experiment_name=experiment_name,
            run_name=f"fleet_lgbm_{mode}_pooled_h{horizon_h}",
            params={
                "strategy": "fleet_lgbm",
                "mode": mode,
                "cities": ",".join(cities),
                "horizon_h": horizon_h,
                "n_splits": len(fold_bounds),
                "n_features": len(base_feature_cols),
            },
            metrics=_flatten_city_metrics(pooled_metrics, per_city_metrics),
            artifact_obj=None,
        )

        fleet_by_mode[mode] = {
            "pooled_metrics": pooled_metrics,
            "per_city_metrics": per_city_metrics,
            "run_ids": city_run_ids,
        }

    best_fleet_mode = min(
        modes, key=lambda m: fleet_by_mode[m]["pooled_metrics"]["mae"]
    )

    global_best_mae = global_by_mode[best_global_mode]["pooled_metrics"]["mae"]
    fleet_best_mae = fleet_by_mode[best_fleet_mode]["pooled_metrics"]["mae"]

    if global_best_mae <= fleet_best_mae:
        winner_strategy = "global_lgbm"
        winner_mode = best_global_mode
    else:
        winner_strategy = "fleet_lgbm"
        winner_mode = best_fleet_mode

    per_city_winner: dict[str, str] = {}
    for city_id in cities:
        g_mae = global_by_mode[best_global_mode]["per_city_metrics"][city_id]["mae"]
        f_mae = fleet_by_mode[best_fleet_mode]["per_city_metrics"][city_id]["mae"]
        per_city_winner[city_id] = "global_lgbm" if g_mae <= f_mae else "fleet_lgbm"

    return {
        "horizon_h": horizon_h,
        "cities": cities,
        "n_folds": len(fold_bounds),
        "modes": list(modes),
        "global_lgbm": {
            "best_mode": best_global_mode,
            "pooled_metrics": global_by_mode[best_global_mode]["pooled_metrics"],
            "per_city_metrics": global_by_mode[best_global_mode]["per_city_metrics"],
            "by_mode": global_by_mode,
        },
        "fleet_lgbm": {
            "best_mode": best_fleet_mode,
            "pooled_metrics": fleet_by_mode[best_fleet_mode]["pooled_metrics"],
            "per_city_metrics": fleet_by_mode[best_fleet_mode]["per_city_metrics"],
            "by_mode": fleet_by_mode,
        },
        "winner_strategy": winner_strategy,
        "winner_mode": winner_mode,
        "per_city_winner": per_city_winner,
    }


def _load_multicity_data(
    cities: Sequence[str],
    *,
    synthetic_smoke: bool,
    data_dir: str | Path = "data/processed",
) -> dict[str, pd.DataFrame]:
    """Load per-city hourly datasets from Parquet or generate synthetic smoke data."""
    dfs: dict[str, pd.DataFrame] = {}
    base_dir = Path(data_dir)
    for city_id in cities:
        if synthetic_smoke:
            dfs[city_id] = generate_synthetic_city_data(city_id, n_hours=24 * 45)
        else:
            parquet_path = base_dir / f"{city_id}.parquet"
            if not parquet_path.exists():
                raise FileNotFoundError(
                    f"No dataset found at {parquet_path}. "
                    "Run ingestion first or pass --synthetic-smoke."
                )
            dfs[city_id] = pd.read_parquet(parquet_path)
    return dfs


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Controlled Level-2 multi-city benchmark comparing global_lgbm vs. fleet_lgbm."
        )
    )
    parser.add_argument(
        "--cities",
        nargs="+",
        default=None,
        help="List of city_ids to benchmark (default: all active cities from configs/cities.yaml)",
    )
    parser.add_argument(
        "--horizons",
        type=int,
        nargs="+",
        default=[6, 24],
        help="Forecast horizons in hours (default: 6 24)",
    )
    parser.add_argument(
        "--n-splits",
        type=int,
        default=3,
        help="Number of expanding-window CV folds (default: 3)",
    )
    parser.add_argument(
        "--mlflow-tracking-uri",
        default="./mlruns",
        help="MLflow tracking URI or local directory (default: ./mlruns)",
    )
    parser.add_argument(
        "--experiment-name",
        default="pm25-ops-level2-multicity",
        help="MLflow experiment name (default: pm25-ops-level2-multicity)",
    )
    parser.add_argument(
        "--data-dir",
        default="data/processed",
        help="Directory containing <city_id>.parquet files (default: data/processed)",
    )
    parser.add_argument(
        "--synthetic-smoke",
        action="store_true",
        help="Run offline end-to-end multi-city benchmark smoke test on synthetic data.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> dict[int, dict[str, Any]]:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    args = parse_args(argv)
    city_configs = load_cities()

    if args.cities:
        cities = [c.strip().lower() for c in args.cities]
    else:
        cities = [cid for cid, cfg in city_configs.items() if cfg.active]

    if not cities:
        raise ValueError("No cities specified and no active cities found in configs/cities.yaml.")

    city_raw_dfs = _load_multicity_data(
        cities,
        synthetic_smoke=args.synthetic_smoke,
        data_dir=args.data_dir,
    )
    lgbm_params = {"n_estimators": 40, "num_leaves": 15} if args.synthetic_smoke else None

    summary: dict[int, dict[str, Any]] = {}
    for h in args.horizons:
        res = benchmark_multicity_horizon(
            city_raw_dfs,
            horizon_h=int(h),
            city_configs=city_configs,
            n_splits=args.n_splits,
            tracking_uri=args.mlflow_tracking_uri,
            experiment_name=args.experiment_name,
            lgbm_params=lgbm_params,
        )
        summary[int(h)] = res
        g_mae = res["global_lgbm"]["pooled_metrics"]["mae"]
        f_mae = res["fleet_lgbm"]["pooled_metrics"]["mae"]
        logger.info(
            "[+%dh] cities=%s winner=%s (%s) | global_lgbm(%s) MAE=%.3f vs fleet_lgbm(%s) MAE=%.3f",
            h,
            ",".join(cities),
            res["winner_strategy"],
            res["winner_mode"],
            res["global_lgbm"]["best_mode"],
            g_mae,
            res["fleet_lgbm"]["best_mode"],
            f_mae,
        )
        for cid in cities:
            gm = res["global_lgbm"]["per_city_metrics"][cid]
            fm = res["fleet_lgbm"]["per_city_metrics"][cid]
            logger.info(
                "  [%s +%dh] global MAE=%.3f (SS_CAMS=%s) | fleet MAE=%.3f (SS_CAMS=%s)",
                cid,
                h,
                gm["mae"],
                f"{gm['ss_cams']:.3f}" if gm["ss_cams"] is not None else "N/A",
                fm["mae"],
                f"{fm['ss_cams']:.3f}" if fm["ss_cams"] is not None else "N/A",
            )

    return summary


if __name__ == "__main__":
    main()
