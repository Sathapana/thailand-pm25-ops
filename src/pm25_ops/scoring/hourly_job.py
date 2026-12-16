"""Automated hourly live scoring, delayed-actual reconciliation, alert evaluation,
and ephemeral-safe Parquet ledger export CLI.

CLI usage:
    python -m pm25_ops.scoring.hourly_job --cities bangkok chiang_mai
    python -m pm25_ops.scoring.hourly_job --cities bangkok chiang_mai --synthetic-smoke
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import pickle
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from pm25_ops.config import StationTargetConfig, active_city_ids, load_station_targets
from pm25_ops.features.fire import compute_fire_features
from pm25_ops.features.pipeline import (
    build_features,
    get_feature_columns,
    interpolate_short_gaps,
)
from pm25_ops.features.regional import (
    REGIONAL_FEATURE_COLUMNS,
    add_causal_regional_features,
)
from pm25_ops.ingestion.firms import FirmsClient
from pm25_ops.ingestion.open_meteo import (
    AEROSOL_VARIABLES,
    AIR_QUALITY_VARIABLES,
    WEATHER_VARIABLES,
    OpenMeteoClient,
    load_city_coordinates,
)
from pm25_ops.ingestion.schemas import AirQualitySchema, PredictionSchema, WeatherSchema
from pm25_ops.ingestion.stations import fetch_city_station_history, station_fetch_window
from pm25_ops.modeling.explain import (
    explain_fallback,
    explain_registry_model,
    fallback_weights,
    feature_group,
)
from pm25_ops.modeling.hub_registry import load_registry_model, pull_registry
from pm25_ops.monitoring.alerts import AlertEngine
from pm25_ops.storage.duckdb_store import DuckDBStore

logger = logging.getLogger(__name__)

OPEN_METEO_DAILY_CAP: int = 10_000
OPEN_METEO_MONTHLY_CAP: int = 310_000
BUDGET_GATE_PCT: float = 20.0
DEFAULT_SYNTHETIC_AS_OF_UTC: str = "2025-01-24T12:00:00Z"
# Station history pulled each run: 168h lags + 48h issue lookback + slack.
DEFAULT_STATION_HISTORY_DAYS: int = 10
MAX_STATION_GAP_FILL_HOURS: int = 3
COMPOSITION_SOURCE_COLUMNS: tuple[str, ...] = (
    "aerosol_optical_depth",
    "dust",
    "nitrogen_dioxide",
    "carbon_monoxide",
)


@dataclass(frozen=True)
class HourlyJobResult:
    """Summary of an hourly scoring and reconciliation run."""

    as_of_utc: pd.Timestamp
    cities: tuple[str, ...]
    horizons: tuple[int, ...]
    mode: str
    aq_rows_upserted: int
    weather_rows_upserted: int
    predictions_upserted: int
    reconciled_rows: int
    alert_episodes: int
    target_source: str
    station_rows_upserted: int
    fire_hotspots_upserted: int
    model_revision: str | None
    city_target_sources: dict[str, str]
    duckdb_path: Path
    ledger_dir: Path
    quota_status: dict[str, Any]


def _parse_utc_timestamp(value: datetime | str | pd.Timestamp | None) -> pd.Timestamp:
    if value is None:
        now = datetime.now(UTC).replace(minute=0, second=0, microsecond=0)
        return pd.Timestamp(now)
    ts = pd.Timestamp(value)
    if ts.tzinfo is None:
        ts = ts.tz_localize("UTC")
    else:
        ts = ts.tz_convert("UTC")
    return ts.floor("h")


def _city_seed(city_id: str, base_seed: int = 42) -> int:
    digest = hashlib.sha256(f"{base_seed}:{city_id}".encode()).digest()
    return int.from_bytes(digest[:4], "little")


def compute_quota_status(
    *,
    cities: Sequence[str],
    mode: str,
    as_of_utc: pd.Timestamp,
    weighted_calls_this_run: float,
    past_days: int = 2,
    forecast_days: int = 2,
) -> dict[str, Any]:
    """Compute Open-Meteo weighted API quota metrics matching research/quota_check.py."""
    n_cities = len(cities)
    window_days = past_days + forecast_days
    day_factor = max(1.0, window_days / 14.0)
    aq_var_count = len(AIR_QUALITY_VARIABLES) + len(AEROSOL_VARIABLES)
    var_factor_aq = max(1.0, aq_var_count / 10.0)
    var_factor_wx = max(1.0, len(WEATHER_VARIABLES) / 10.0)
    calls_per_city_per_hour = day_factor * (var_factor_aq + var_factor_wx)
    estimated_hourly_calls = round(n_cities * calls_per_city_per_hour, 4)
    estimated_daily_calls = round(estimated_hourly_calls * 24.0, 4)
    estimated_monthly_calls = round(estimated_daily_calls * 31.0, 4)
    daily_quota_pct = round((estimated_daily_calls / OPEN_METEO_DAILY_CAP) * 100.0, 4)
    monthly_quota_pct = round((estimated_monthly_calls / OPEN_METEO_MONTHLY_CAP) * 100.0, 4)

    return {
        "updated_at_utc": as_of_utc.isoformat(),
        "mode": mode,
        "cities": list(cities),
        "n_cities": n_cities,
        "endpoints_per_city": 2,
        "window_days": window_days,
        "weighted_calls_this_run": round(float(weighted_calls_this_run), 4),
        "estimated_hourly_weighted_calls": estimated_hourly_calls,
        "estimated_daily_weighted_calls": estimated_daily_calls,
        "estimated_monthly_weighted_calls": estimated_monthly_calls,
        "daily_cap": OPEN_METEO_DAILY_CAP,
        "monthly_cap": OPEN_METEO_MONTHLY_CAP,
        "daily_quota_pct": daily_quota_pct,
        "monthly_quota_pct": monthly_quota_pct,
        "budget_gate_pct": BUDGET_GATE_PCT,
        "within_budget_gate": daily_quota_pct < BUDGET_GATE_PCT,
    }


def generate_synthetic_live_window(
    city_id: str,
    *,
    as_of_utc: pd.Timestamp,
    past_hours: int = 72,
    forecast_hours: int = 24,
    seed: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Generate deterministic offline AQ, weather, and CAMS series for smoke testing.

    Returns ``(aq_df, weather_df, cams_df)`` all validated against Pandera schemas.
    Includes a sustained haze episode (for alert evaluation) and a single-hour
    CAMS ``00:00 UTC`` boundary spike (for hysteresis suppression verification).
    """
    rng = np.random.default_rng(_city_seed(city_id, seed))
    start_ts = as_of_utc - pd.Timedelta(hours=past_hours)
    total_hours = past_hours + forecast_hours + 1
    timestamps = pd.date_range(start=start_ts, periods=total_hours, freq="h", tz="UTC")
    hours_bkk = ((timestamps.hour + 7) % 24).to_numpy(dtype=float)
    idx = np.arange(total_hours, dtype=float)

    # City-specific baseline meteorology & haze profile
    is_northern = city_id.lower() in {"chiang_mai", "chiang_rai", "nan", "khon_kaen"}
    base_pm = 42.0 if is_northern else 30.0
    episode_boost = 38.0 if is_northern else 24.0

    blh = np.clip(
        620.0 + 420.0 * np.sin(2.0 * np.pi * (hours_bkk - 8) / 24.0) + rng.normal(0, 55, total_hours),
        140.0,
        2100.0,
    )
    wind_speed = np.clip(
        2.2 + 1.4 * np.cos(2.0 * np.pi * idx / 48.0) + rng.normal(0, 0.4, total_hours),
        0.3,
        11.0,
    )
    wind_dir = np.mod(110.0 + 30.0 * np.sin(2.0 * np.pi * idx / 24.0) + rng.normal(0, 15, total_hours), 360.0)
    temp = np.clip(
        (25.5 if is_northern else 29.0)
        + 4.5 * np.sin(2.0 * np.pi * (hours_bkk - 9) / 24.0)
        + rng.normal(0, 0.7, total_hours),
        12.0,
        42.0,
    )
    rh = np.clip(
        68.0 - 15.0 * np.sin(2.0 * np.pi * (hours_bkk - 9) / 24.0) + rng.normal(0, 3.0, total_hours),
        22.0,
        98.0,
    )
    precip = np.where(rng.random(total_hours) < 0.06, rng.exponential(1.8, total_hours), 0.0)
    pressure = np.clip(1013.0 + rng.normal(0, 1.5, total_hours), 995.0, 1028.0)

    # Sustained dry-season inversion episode in the middle of the past window
    episode_mask = (idx >= past_hours - 26) & (idx <= past_hours - 16)
    pm25_signal = (
        base_pm
        + 10.0 * np.cos(2.0 * np.pi * (hours_bkk - 6) / 24.0)
        + 0.018 * (900.0 - blh)
        - 2.2 * wind_speed
        - 3.0 * np.minimum(precip, 5.0)
        + np.where(episode_mask, episode_boost, 0.0)
        + rng.normal(0, 2.2, total_hours)
    )
    pm25 = np.clip(pm25_signal, 6.0, 180.0)

    # Inject a single-hour CAMS 00:00 UTC boundary spike during an otherwise clean period
    # (near the start of the window) to exercise boundary-spike suppression.
    boundary_candidates = np.flatnonzero(
        (timestamps.hour == 0) & (idx >= 2) & (idx <= 14)
    )
    if boundary_candidates.size > 0:
        b_idx = int(boundary_candidates[0])
        pm25[b_idx - 1] = 22.0
        pm25[b_idx] = 46.5
        pm25[b_idx + 1] = 23.0

    # CAMS forecast: slightly smoother/biased version of actual PM2.5
    cams_pm25 = np.clip(
        0.88 * pm25 + 4.5 + rng.normal(0, 3.5, total_hours),
        4.0,
        180.0,
    )

    aq_df = pd.DataFrame(
        {
            "city_id": city_id,
            "source": "open_meteo_aq",
            "timestamp_utc": timestamps,
            "pm2_5": pm25,
            "pm10": np.clip(pm25 * 1.45 + rng.normal(0, 2.0, total_hours), 8.0, 260.0),
            "carbon_monoxide": np.clip(280.0 + pm25 * 6.5 + rng.normal(0, 18, total_hours), 80.0, 2500.0),
            "nitrogen_dioxide": np.clip(10.0 + pm25 * 0.45 + rng.normal(0, 2.0, total_hours), 1.0, 160.0),
            "ozone": np.clip(45.0 + 18.0 * np.sin(2.0 * np.pi * (hours_bkk - 10) / 24.0), 5.0, 180.0),
            "us_aqi": np.clip(pm25 * 2.4, 5.0, 350.0),
            "european_aqi": np.clip(pm25 * 1.9, 5.0, 300.0),
        }
    )

    wx_df = pd.DataFrame(
        {
            "city_id": city_id,
            "source": "open_meteo_forecast",
            "timestamp_utc": timestamps,
            "temperature_2m": temp,
            "relative_humidity_2m": rh,
            "precipitation": precip,
            "wind_speed_10m": wind_speed,
            "wind_direction_10m": wind_dir,
            "boundary_layer_height": blh,
            "surface_pressure": pressure,
        }
    )

    cams_df = pd.DataFrame(
        {
            "city_id": city_id,
            "timestamp_utc": timestamps,
            "cams_pm2_5_forecast": cams_pm25,
        }
    )

    aq_df = AirQualitySchema.validate(aq_df)
    wx_df = WeatherSchema.validate(wx_df)
    return aq_df, wx_df, cams_df


def _try_load_model_artifact(
    model_dir: Path | None,
    *,
    city_id: str,
    horizon_h: int,
) -> tuple[Any | None, str | None]:
    """Attempt to load a serialized model artifact for ``(city_id, horizon_h)``."""
    if model_dir is None or not model_dir.exists():
        return None, None

    candidates = [
        model_dir / f"{city_id}_h{horizon_h}.pkl",
        model_dir / f"lgbm_{city_id}_h{horizon_h}.pkl",
        model_dir / f"global_lgbm_h{horizon_h}.pkl",
    ]
    for path in candidates:
        if path.exists():
            try:
                with path.open("rb") as fh:
                    artifact = pickle.load(fh)
                return artifact, path.stem
            except Exception as exc:  # pragma: no cover
                logger.warning("Failed to load model artifact %s: %s", path, exc)
    return None, None


def _fallback_blend(feat_df: pd.DataFrame, horizon_h: int) -> pd.Series:
    """Deterministic CAMS + persistence blend used when no trained model can serve."""
    current = feat_df["pm2_5_current"].astype(float)
    cams = feat_df["cams_pm2_5_forecast"].astype(float) if "cams_pm2_5_forecast" in feat_df.columns else pd.Series(np.nan, index=feat_df.index)
    roll_24 = feat_df["pm2_5_roll_mean_24h"].astype(float) if "pm2_5_roll_mean_24h" in feat_df.columns else current

    # Short horizon leans on the current observation, +24 h on the CAMS physics forecast and
    # the 24 h diurnal baseline. Weights are shared with the forecast explanation.
    wc, wn, wr = fallback_weights(horizon_h, has_cams=True)
    _, vn, vr = fallback_weights(horizon_h, has_cams=False)
    blended = np.where(
        cams.notna(),
        wc * cams + wn * current + wr * roll_24,
        vn * current + vr * roll_24,
    )
    return pd.Series(np.clip(blended, 0.0, None), index=feat_df.index, dtype=float)


EXPLANATION_LEDGER_COLUMNS: tuple[str, ...] = (
    "city_id",
    "forecast_issue_time_utc",
    "target_time_utc",
    "horizon_h",
    "model_name",
    "feature",
    "group",
    "feature_value",
    "imputed",
    "contribution",
    "base_value",
    "y_pred",
    "in_model",
)


def _inject_city_indicator_columns(
    df: pd.DataFrame,
    *,
    city_id: str,
    model: Any,
) -> pd.DataFrame:
    """Auto-fill ``city_is_<cid>`` one-hot columns required by pooled registry models."""
    meta = getattr(model, "metadata", None)
    if not isinstance(meta, dict):
        return df
    feature_cols = meta.get("feature_columns") or ()
    indicator_cols = [
        str(col)
        for col in feature_cols
        if isinstance(col, str) and col.startswith("city_is_") and col not in df.columns
    ]
    if not indicator_cols:
        return df
    out = df.copy()
    normalized_city = str(city_id).strip().lower()
    for col in indicator_cols:
        target_cid = col[len("city_is_") :].strip().lower()
        out[col] = 1.0 if target_cid == normalized_city else 0.0
    return out


def _attach_regional_features(
    feats: pd.DataFrame,
    regional_df: pd.DataFrame | None,
    *,
    city_id: str,
    as_of_utc: pd.Timestamp,
) -> pd.DataFrame:
    """Merge strictly causal (``<= as_of_utc``) regional PM2.5 features onto ``feats``."""
    if regional_df is None or regional_df.empty or feats.empty:
        return feats
    reg = regional_df.copy()
    if "city_id" in reg.columns:
        target_cid = str(city_id).strip().lower()
        reg = reg[reg["city_id"].astype(str).str.strip().str.lower() == target_cid]
    if reg.empty:
        return feats
    ts_col = "timestamp_utc" if "timestamp_utc" in reg.columns else "forecast_issue_time_utc"
    if ts_col not in reg.columns:
        return feats
    reg_cols = [c for c in REGIONAL_FEATURE_COLUMNS if c in reg.columns]
    if not reg_cols:
        return feats

    reg[ts_col] = pd.to_datetime(reg[ts_col], utc=True)
    reg = reg[reg[ts_col] <= as_of_utc].drop_duplicates(subset=[ts_col], keep="last")
    if reg.empty:
        return feats

    reg_indexed = reg.set_index(ts_col)
    issue_ts = pd.to_datetime(feats["forecast_issue_time_utc"], utc=True)
    out = feats.copy()
    for col in reg_cols:
        out[col] = issue_ts.map(reg_indexed[col]).astype(float)
    return out


def _extract_reconciled_pairs(
    recent_reconciled: pd.DataFrame | None,
    *,
    city_id: str,
    horizon_h: int,
    as_of_utc: pd.Timestamp,
) -> tuple[np.ndarray, np.ndarray]:
    """Extract chronologically ordered finite ``(y_true, y_pred)`` pairs for ``(city_id, horizon_h)``."""
    empty = np.array([], dtype=float)
    if recent_reconciled is None or recent_reconciled.empty:
        return empty, empty

    df = recent_reconciled.copy()
    if "city_id" in df.columns:
        target_cid = str(city_id).strip().lower()
        df = df[df["city_id"].astype(str).str.strip().str.lower() == target_cid]
    if "horizon_h" in df.columns:
        df = df[pd.to_numeric(df["horizon_h"], errors="coerce") == int(horizon_h)]
    if df.empty:
        return empty, empty

    if "target_time_utc" in df.columns:
        df["target_time_utc"] = pd.to_datetime(df["target_time_utc"], utc=True)
        df = df[df["target_time_utc"] <= as_of_utc]
        sort_cols = ["target_time_utc"]
        if "forecast_issue_time_utc" in df.columns:
            df["forecast_issue_time_utc"] = pd.to_datetime(df["forecast_issue_time_utc"], utc=True)
            sort_cols.append("forecast_issue_time_utc")
        df = df.sort_values(sort_cols, kind="stable")
    elif "forecast_issue_time_utc" in df.columns:
        df["forecast_issue_time_utc"] = pd.to_datetime(df["forecast_issue_time_utc"], utc=True)
        df = df.sort_values("forecast_issue_time_utc", kind="stable")

    if df.empty:
        return empty, empty

    true_col = "y_actual" if "y_actual" in df.columns else ("y_true" if "y_true" in df.columns else None)
    if true_col is None or "y_pred" not in df.columns:
        return empty, empty

    y_true = pd.to_numeric(df[true_col], errors="coerce").to_numpy(dtype=float)
    y_pred = pd.to_numeric(df["y_pred"], errors="coerce").to_numpy(dtype=float)
    mask = np.isfinite(y_true) & np.isfinite(y_pred)
    return y_true[mask], y_pred[mask]


def _resolve_interval_halfwidths(
    model: Any,
    *,
    recent_true: np.ndarray | None = None,
    recent_pred: np.ndarray | None = None,
) -> tuple[float, float]:
    """Return effective ``(q80, q90)`` interval halfwidths via online ACI with static fallback."""
    if hasattr(model, "effective_interval_halfwidths"):
        has_recent = (
            recent_true is not None
            and recent_pred is not None
            and len(recent_true) > 0
            and len(recent_true) == len(recent_pred)
        )
        q80, q90 = model.effective_interval_halfwidths(
            recent_true=recent_true if has_recent else None,
            recent_pred=recent_pred if has_recent else None,
        )
        q80_f, q90_f = float(q80), float(q90)
        if np.isfinite(q80_f) and np.isfinite(q90_f):
            return max(0.0, q80_f), max(0.0, q90_f)
    if hasattr(model, "conformal_halfwidths"):
        q80, q90 = model.conformal_halfwidths()
        return max(0.0, float(q80)), max(0.0, float(q90))
    conf = model.metadata["conformal"]
    return max(0.0, float(conf["q80"])), max(0.0, float(conf["q90"]))


def _assemble_regional_features(
    *,
    city_obs_frames: dict[str, pd.DataFrame],
    store: DuckDBStore,
    as_of_utc: pd.Timestamp,
    target_source: str,
    station_cfg: StationTargetConfig | None,
) -> dict[str, pd.DataFrame]:
    """Assemble strictly causal (``<= as_of_utc``) cross-city regional PM2.5 features."""
    frames: list[pd.DataFrame] = []

    if target_source == "station" and station_cfg is not None:
        db_hist = store.query_city_station_target(
            min_stations=station_cfg.min_stations,
            aggregation=station_cfg.aggregation,
        )
        if not db_hist.empty:
            frames.append(db_hist[["city_id", "timestamp_utc", "pm2_5"]].copy())
    else:
        db_aq = store.query_air_quality(source="open_meteo_aq")
        if not db_aq.empty:
            frames.append(db_aq[["city_id", "timestamp_utc", "pm2_5"]].copy())

    obs_min_times: list[pd.Timestamp] = []
    for obs_frame in city_obs_frames.values():
        if obs_frame.empty:
            continue
        if {"city_id", "timestamp_utc", "pm2_5"}.issubset(obs_frame.columns):
            sub = obs_frame[["city_id", "timestamp_utc", "pm2_5"]].copy()
            ts = pd.to_datetime(sub["timestamp_utc"], utc=True)
            if not ts.empty:
                obs_min_times.append(ts.min())
            frames.append(sub)

    if not frames:
        return {}

    pooled = pd.concat(frames, ignore_index=True)
    pooled["city_id"] = pooled["city_id"].astype(str).str.strip().str.lower()
    pooled["timestamp_utc"] = pd.to_datetime(pooled["timestamp_utc"], utc=True)
    pooled["pm2_5"] = pd.to_numeric(pooled["pm2_5"], errors="coerce").astype(float)

    min_needed_utc = (
        min(obs_min_times) - pd.Timedelta(hours=6)
        if obs_min_times
        else as_of_utc - pd.Timedelta(days=DEFAULT_STATION_HISTORY_DAYS)
    )
    pooled = pooled[
        (pooled["timestamp_utc"] >= min_needed_utc)
        & (pooled["timestamp_utc"] <= as_of_utc)
    ]
    pooled = pooled.drop_duplicates(subset=["city_id", "timestamp_utc"], keep="last")
    if pooled.empty or int(pooled["city_id"].nunique()) < 2:
        return {}

    reg_all = add_causal_regional_features(pooled)
    keep_cols = ["timestamp_utc", *REGIONAL_FEATURE_COLUMNS]
    out: dict[str, pd.DataFrame] = {}
    for cid in city_obs_frames:
        norm_cid = str(cid).strip().lower()
        sub = reg_all[reg_all["city_id"] == norm_cid]
        if not sub.empty:
            out[cid] = (
                sub[keep_cols]
                .sort_values("timestamp_utc")
                .drop_duplicates(subset=["timestamp_utc"], keep="last")
                .reset_index(drop=True)
            )
    return out


def explain_latest_issue(
    feats: pd.DataFrame,
    *,
    city_id: str,
    horizon_h: int,
    model_dir: Path | None,
    model_name: str,
) -> pd.DataFrame:
    """Per-feature contributions behind the newest forecast of one city and horizon.

    Explains the model that produced ``model_name``: the registry champion, or the
    CAMS/persistence blend (also when the champion could not score this row). Legacy pickled
    artifacts are not explained. Never raises: an explanation must not stop scoring.

    Candidate inputs the model does not use (e.g. fire features for a champion trained
    before FIRMS data existed) are added with ``in_model=False`` and zero contribution, so
    the dashboard can still show the conditions behind the measured value.
    """
    if feats.empty:
        return pd.DataFrame(columns=list(EXPLANATION_LEDGER_COLUMNS))
    latest = feats.loc[[pd.to_datetime(feats["forecast_issue_time_utc"], utc=True).idxmax()]]
    empty = pd.DataFrame(columns=list(EXPLANATION_LEDGER_COLUMNS))
    try:
        name = "cams_persistence_fallback"
        expl = None
        if model_name != name:
            registry_model = load_registry_model(model_dir, city_id, horizon_h)
            if registry_model is None or registry_model.name != model_name:
                return empty  # legacy pickled artifact: not explained
            latest_for_model = _inject_city_indicator_columns(
                latest, city_id=city_id, model=registry_model
            )
            if np.isfinite(registry_model.predict(latest_for_model)).all():
                expl, name = explain_registry_model(registry_model, latest_for_model), model_name
            # else: the champion could not score this row, so the fallback produced it
        if expl is None:
            expl = explain_fallback(latest, horizon_h)
    except Exception as exc:  # pragma: no cover - defensive
        logger.warning("Could not explain %s +%dh forecast (%s).", city_id, horizon_h, exc)
        return empty
    expl = expl.drop(columns=["row"])
    expl["in_model"] = True
    candidate_cols = [
        *get_feature_columns(latest, include_cams=True),
        *(c for c in REGIONAL_FEATURE_COLUMNS if c in latest.columns),
    ]
    unused = [c for c in candidate_cols if c not in set(expl["feature"])]
    if unused:
        context = pd.DataFrame(
            {
                "feature": unused,
                "group": [feature_group(c) for c in unused],
                "feature_value": latest[unused].iloc[0].to_numpy(dtype=float),
                "imputed": False,
                "contribution": 0.0,
                "base_value": float(expl["base_value"].iloc[0]),
                "y_pred": float(expl["y_pred"].iloc[0]),
                "in_model": False,
            }
        )
        expl = pd.concat([expl, context], ignore_index=True)
    expl.insert(0, "city_id", city_id)
    expl.insert(1, "forecast_issue_time_utc", pd.to_datetime(latest["forecast_issue_time_utc"].iloc[0], utc=True))
    expl.insert(2, "target_time_utc", pd.to_datetime(latest["target_time_utc"].iloc[0], utc=True))
    expl.insert(3, "horizon_h", int(horizon_h))
    expl.insert(4, "model_name", name)
    return expl[list(EXPLANATION_LEDGER_COLUMNS)]


def latest_station_readings(
    store: DuckDBStore,
    station_cfg: StationTargetConfig,
    *,
    as_of_utc: pd.Timestamp,
    hours: int = 72,
) -> pd.DataFrame:
    """Recent per-station PM2.5 for the configured target monitors, with station names.

    One row per station and hour (Air4Thai preferred over the OpenAQ mirror), so the
    dashboard can show which monitors the city median is built from.
    """
    cols = ["city_id", "station_id", "station_name", "source", "timestamp_utc", "pm2_5"]
    raw = store.query_station_pm25()
    if raw.empty:
        return pd.DataFrame(columns=cols)
    configured = {
        (city, sid) for city, cfg in station_cfg.cities.items() for sid in cfg.air4thai
    }
    is_configured = pd.Series(
        [(c, s) in configured for c, s in zip(raw["city_id"], raw["station_id"], strict=True)],
        index=raw.index,
        dtype=bool,
    )
    raw = raw[
        (raw["timestamp_utc"] > as_of_utc - pd.Timedelta(hours=hours))
        & (raw["timestamp_utc"] <= as_of_utc)
        & is_configured
    ].copy()
    raw["_prio"] = (raw["source"] != "air4thai").astype(int)
    raw = raw.sort_values(["city_id", "station_id", "timestamp_utc", "_prio"]).drop_duplicates(
        ["city_id", "station_id", "timestamp_utc"], keep="first"
    )
    raw["station_name"] = raw["station_id"].map(station_cfg.station_names).fillna("")
    return raw[cols].reset_index(drop=True)


def _predict_with_artifact_or_fallback(
    feat_df: pd.DataFrame,
    *,
    city_id: str,
    horizon_h: int,
    model_dir: Path | None = None,
    recent_true: np.ndarray | None = None,
    recent_pred: np.ndarray | None = None,
) -> tuple[pd.Series, str, pd.DataFrame | None]:
    """Predict PM2.5 with the registry champion, a legacy artifact, or the CAMS/persistence blend.

    Returns ``(y_pred, model_name, intervals)``; ``intervals`` holds calibrated (or online ACI
    adapted) ``pred_lower_80 / pred_upper_80 / pred_lower_90 / pred_upper_90`` for registry
    models and is ``None`` otherwise. Rows a model cannot score (e.g. CAMS missing for a
    CAMS-residual model) get the fallback value, so no prediction is ever NaN.
    """
    fallback = _fallback_blend(feat_df, horizon_h)

    try:
        registry_model = load_registry_model(model_dir, city_id, horizon_h)
    except Exception as exc:  # corrupt or incompatible registry files
        logger.warning("Registry model for %s +%dh could not be loaded (%s).", city_id, horizon_h, exc)
        registry_model = None
    if registry_model is not None:
        scoring_df = _inject_city_indicator_columns(
            feat_df, city_id=city_id, model=registry_model
        )
        missing = registry_model.missing_required(scoring_df)
        if missing:
            logger.warning(
                "Registry model %s for %s +%dh needs missing columns %s; using fallback.",
                registry_model.name, city_id, horizon_h, missing,
            )
        else:
            try:
                raw = pd.Series(registry_model.predict(scoring_df), index=feat_df.index, dtype=float)
                n_bad = int(raw.isna().sum())
                if n_bad:
                    logger.warning("%d rows not scorable by %s; using fallback for them.", n_bad, registry_model.name)
                preds = raw.fillna(fallback)
                q80, q90 = _resolve_interval_halfwidths(
                    registry_model,
                    recent_true=recent_true,
                    recent_pred=recent_pred,
                )
                y_clipped = np.clip(preds.to_numpy(dtype=float), 0.0, None)
                intervals = pd.DataFrame(
                    {
                        "pred_lower_80": np.clip(y_clipped - q80, 0.0, None),
                        "pred_upper_80": y_clipped + q80,
                        "pred_lower_90": np.clip(y_clipped - q90, 0.0, None),
                        "pred_upper_90": y_clipped + q90,
                    },
                    index=feat_df.index,
                )
                return preds, registry_model.name, intervals
            except Exception as exc:
                logger.warning(
                    "Registry model %s failed during inference (%s); using fallback.",
                    registry_model.name, exc,
                )

    artifact, artifact_name = _try_load_model_artifact(
        model_dir, city_id=city_id, horizon_h=horizon_h
    )
    if artifact is not None and artifact_name is not None:
        try:
            model = artifact["model"] if isinstance(artifact, dict) and "model" in artifact else artifact
            feature_cols = (
                artifact.get("feature_columns")
                if isinstance(artifact, dict)
                else None
            ) or get_feature_columns(feat_df, include_cams=True)
            # Forward-fill only: rows are issue times, so a later row is information from the future.
            x_mat = feat_df.reindex(columns=feature_cols).astype(float).ffill().fillna(0.0)
            raw_pred = np.asarray(model.predict(x_mat), dtype=float)
            if isinstance(artifact, dict) and artifact.get("target_mode") == "cams_residual":
                cams_vals = feat_df["cams_pm2_5_forecast"].fillna(feat_df["pm2_5_current"]).to_numpy(dtype=float)
                raw_pred = cams_vals + raw_pred
            preds = pd.Series(np.clip(raw_pred, 0.0, None), index=feat_df.index).fillna(fallback)
            return preds, artifact_name, None
        except Exception as exc:  # pragma: no cover
            logger.warning(
                "Model artifact %s failed during inference (%s); falling back to CAMS/persistence.",
                artifact_name,
                exc,
            )

    return fallback, "cams_persistence_fallback", None


def _build_city_predictions(
    *,
    city_id: str,
    aq_actuals: pd.DataFrame,
    wx_df: pd.DataFrame,
    cams_lookup: pd.Series,
    horizons: Sequence[int],
    as_of_utc: pd.Timestamp,
    model_dir: Path | None,
    issue_lookback_hours: int = 48,
    hotspots: pd.DataFrame | None = None,
    fire_coverage_start_utc: pd.Timestamp | None = None,
    city_latlon: tuple[float, float] | None = None,
    explanations_out: list[pd.DataFrame] | None = None,
    regional_df: pd.DataFrame | None = None,
    recent_reconciled: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Generate validated +6h / +24h predictions for recent issue times up to ``as_of_utc``.

    With ``explanations_out``, the per-feature explanation of each horizon's newest forecast
    is appended to it. Optional ``regional_df`` attaches strictly causal cross-city regional
    PM2.5 features, and optional ``recent_reconciled`` feeds online ACI interval adaptation.
    """
    joined = (
        aq_actuals.merge(
            wx_df[["timestamp_utc", *WEATHER_VARIABLES]],
            on="timestamp_utc",
            how="left",
        )
        .sort_values("timestamp_utc")
        .reset_index(drop=True)
    )
    if joined.empty:
        return pd.DataFrame()
    if city_latlon is not None and (
        fire_coverage_start_utc is not None
        or (hotspots is not None and not hotspots.empty)
    ):
        joined = compute_fire_features(
            joined,
            hotspots if hotspots is not None else pd.DataFrame(),
            latitude=city_latlon[0],
            longitude=city_latlon[1],
            coverage_start_utc=fire_coverage_start_utc,
        )

    cutoff_issue = as_of_utc - pd.Timedelta(hours=issue_lookback_hours)
    frames: list[pd.DataFrame] = []

    for horizon_h in horizons:
        feats = build_features(joined, horizon_h=int(horizon_h), include_target=False)
        if feats.empty:
            continue
        feats = feats[
            (feats["forecast_issue_time_utc"] >= cutoff_issue)
            & (feats["forecast_issue_time_utc"] <= as_of_utc)
            & feats["pm2_5_current"].notna()
        ].copy()
        if feats.empty:
            continue

        feats["cams_pm2_5_forecast"] = feats["target_time_utc"].map(cams_lookup).astype(float)
        feats = _attach_regional_features(
            feats,
            regional_df,
            city_id=city_id,
            as_of_utc=as_of_utc,
        )
        recent_true, recent_pred = _extract_reconciled_pairs(
            recent_reconciled,
            city_id=city_id,
            horizon_h=int(horizon_h),
            as_of_utc=as_of_utc,
        )
        y_pred, model_name, intervals = _predict_with_artifact_or_fallback(
            feats,
            city_id=city_id,
            horizon_h=int(horizon_h),
            model_dir=model_dir,
            recent_true=recent_true if recent_true.size > 0 else None,
            recent_pred=recent_pred if recent_pred.size > 0 else None,
        )
        if explanations_out is not None:
            explanations_out.append(
                explain_latest_issue(
                    feats, city_id=city_id, horizon_h=int(horizon_h), model_dir=model_dir, model_name=model_name
                )
            )

        y_vals = y_pred.to_numpy(dtype=float)
        if intervals is not None:
            # Split-conformal 80% band calibrated on the champion's out-of-fold errors.
            lower = intervals["pred_lower_80"].to_numpy(dtype=float)
            upper = intervals["pred_upper_80"].to_numpy(dtype=float)
        else:
            # Uncalibrated envelope for the fallback (+/- max(3.0, 15% of pred)).
            spread = np.maximum(3.0, 0.15 * y_vals)
            lower = np.clip(y_vals - spread, 0.0, None)
            upper = y_vals + spread
        pred_frame = pd.DataFrame(
            {
                "city_id": feats["city_id"].astype(str),
                "forecast_issue_time_utc": pd.to_datetime(feats["forecast_issue_time_utc"], utc=True),
                "target_time_utc": pd.to_datetime(feats["target_time_utc"], utc=True),
                "horizon_h": int(horizon_h),
                "model_name": model_name,
                "y_pred": y_pred.to_numpy(dtype=float),
                "cams_pm2_5_forecast": feats["cams_pm2_5_forecast"].to_numpy(dtype=float),
                "y_pred_lower": lower,
                "y_pred_upper": upper,
            }
        )
        frames.append(pred_frame)

    if not frames:
        return pd.DataFrame()

    combined = pd.concat(frames, ignore_index=True)
    return PredictionSchema.validate(combined)


def synthetic_station_rows(aq_full: pd.DataFrame, *, as_of_utc: pd.Timestamp) -> pd.DataFrame:
    """Offline stand-in for Air4Thai: one synthetic monitor reporting the true series."""
    past = aq_full[aq_full["timestamp_utc"] <= as_of_utc]
    return pd.DataFrame(
        {
            "city_id": past["city_id"].astype(str).to_numpy(),
            "station_id": "synthetic_" + past["city_id"].astype(str).to_numpy(),
            "source": "air4thai",
            "timestamp_utc": pd.to_datetime(past["timestamp_utc"], utc=True).to_numpy(),
            "pm2_5": past["pm2_5"].astype(float).to_numpy(),
        }
    )


def build_station_observation_frame(
    station_target: pd.DataFrame,
    *,
    city_id: str,
    cams_lookup: pd.Series,
    as_of_utc: pd.Timestamp,
    max_gap_fill_hours: int = MAX_STATION_GAP_FILL_HOURS,
    aq_covariates: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Contiguous hourly frame of station ``pm2_5`` (<= as_of) with ``cams_pm2_5`` alongside.

    Short station gaps are linearly interpolated so lag features stay defined;
    reconciliation always uses the raw station target, never these filled values.
    """
    target = station_target[station_target["timestamp_utc"] <= as_of_utc]
    if target.empty:
        return pd.DataFrame()
    grid = pd.date_range(
        start=target["timestamp_utc"].min(), end=as_of_utc, freq="h", tz="UTC"
    )
    frame = pd.DataFrame({"timestamp_utc": grid}).merge(
        target[["timestamp_utc", "pm2_5"]], on="timestamp_utc", how="left"
    )
    frame["pm2_5"] = interpolate_short_gaps(frame["pm2_5"], int(max_gap_fill_hours))
    frame["city_id"] = city_id
    lookup = cams_lookup.copy()
    lookup.index = pd.to_datetime(lookup.index, utc=True)
    frame["cams_pm2_5"] = frame["timestamp_utc"].map(lookup).astype(float)
    if aq_covariates is not None and not aq_covariates.empty:
        cov_cols = [c for c in COMPOSITION_SOURCE_COLUMNS if c in aq_covariates.columns]
        cov = aq_covariates[["timestamp_utc", *cov_cols]].copy()
        cov["timestamp_utc"] = pd.to_datetime(cov["timestamp_utc"], utc=True)
        frame = frame.merge(
            cov.drop_duplicates("timestamp_utc", keep="last"), on="timestamp_utc", how="left"
        )
    return frame


def run_hourly_job(
    *,
    cities: Sequence[str] | None = None,
    horizons: Sequence[int] = (6, 24),
    duckdb_path: str | Path = "data/pm25_ops.duckdb",
    ledger_dir: str | Path = "data/ledgers",
    model_dir: str | Path | None = "artifacts/models",
    config_path: str | Path | None = "configs/cities.yaml",
    synthetic_smoke: bool = False,
    as_of_utc: datetime | str | pd.Timestamp | None = None,
    pace_sec: float = 1.0,
    target_source: str = "station",
    stations_config_path: str | Path | None = None,
    station_history_days: int = DEFAULT_STATION_HISTORY_DAYS,
    model_repo: str | None = None,
) -> HourlyJobResult:
    """Execute the end-to-end hourly scoring, reconciliation, alert, and Parquet ledger job.

    ``model_repo`` (or env ``PM25_MODEL_REPO``) names a Hugging Face model repo; its champion
    models are downloaded into ``model_dir`` before scoring. A failed download is logged and
    scoring continues with whatever is already in ``model_dir`` (or the fallback blend).
    """
    raw_cities = cities if cities is not None else active_city_ids(config_path)
    city_list = tuple(str(c).strip().lower() for c in raw_cities)
    horizon_list = tuple(int(h) for h in horizons)
    if not city_list:
        raise ValueError("At least one city must be specified.")
    if not horizon_list:
        raise ValueError("At least one horizon must be specified.")
    if target_source not in {"station", "cams"}:
        raise ValueError(f"target_source must be 'station' or 'cams', got {target_source!r}")
    station_cfg: StationTargetConfig | None = (
        load_station_targets(stations_config_path) if target_source == "station" else None
    )

    resolved_as_of = _parse_utc_timestamp(
        as_of_utc if as_of_utc is not None else (DEFAULT_SYNTHETIC_AS_OF_UTC if synthetic_smoke else None)
    )
    db_path = Path(duckdb_path)
    out_ledger_dir = Path(ledger_dir)
    out_ledger_dir.mkdir(parents=True, exist_ok=True)
    resolved_model_dir = Path(model_dir) if model_dir is not None else None
    model_revision: str | None = None
    repo = model_repo if model_repo is not None else os.getenv("PM25_MODEL_REPO", "")
    if repo and not synthetic_smoke and resolved_model_dir is not None:
        try:
            model_revision = pull_registry(repo, resolved_model_dir)
            logger.info("Pulled champion models from %s @ %s", repo, model_revision[:7])
        except Exception as exc:
            logger.warning("Could not pull models from %s (%s); using local models/fallback.", repo, exc)

    city_coords = load_city_coordinates(config_path)
    mode = "synthetic_smoke" if synthetic_smoke else "live"

    total_aq_upserted = 0
    total_wx_upserted = 0
    total_preds_upserted = 0
    total_station_upserted = 0
    city_target_sources: dict[str, str] = {}
    weighted_calls_used = 0.0
    alert_input_frames: list[pd.DataFrame] = []
    explanation_frames: list[pd.DataFrame] = []

    with DuckDBStore(db_path) as store:
        hotspots: pd.DataFrame | None = None
        fire_coverage_start_utc: pd.Timestamp | None = None
        total_fire_upserted = 0
        if not synthetic_smoke:
            # Keyless rolling 7-day FIRMS feeds: enough for 48 h issue lookback + 51 h windows.
            fire_window_start = resolved_as_of - pd.Timedelta(days=7)
            try:
                with FirmsClient() as firms:
                    recent_fires = firms.fetch_recent()
                total_fire_upserted = store.upsert_fire_hotspots(recent_fires)
                hotspots = store.query_fire_hotspots(
                    start_utc=fire_window_start, end_utc=resolved_as_of
                )
                fire_coverage_start_utc = fire_window_start
            except Exception as exc:
                logger.warning("FIRMS fetch failed (%s); fire features will remain NaN.", exc)
                hotspots = None
                fire_coverage_start_utc = None
        client_cm = None if synthetic_smoke else OpenMeteoClient(pace_sec=pace_sec)
        city_scoring_inputs: dict[str, tuple[pd.DataFrame, pd.DataFrame, pd.Series]] = {}
        city_obs_frames: dict[str, pd.DataFrame] = {}
        try:
            for city_id in city_list:
                if synthetic_smoke:
                    aq_full, wx_df, cams_df = generate_synthetic_live_window(
                        city_id,
                        as_of_utc=resolved_as_of,
                    )
                    cams_lookup = cams_df.set_index("timestamp_utc")["cams_pm2_5_forecast"]
                else:
                    if city_id not in city_coords:
                        raise ValueError(
                            f"Unknown city '{city_id}'. Available: {sorted(city_coords)}."
                        )
                    lat, lon = city_coords[city_id]
                    assert client_cm is not None
                    aq_full, wx_df = client_cm.fetch_live_window(
                        city_id=city_id,
                        lat=lat,
                        lon=lon,
                        past_days=2,
                        forecast_days=2,
                        validate=True,
                    )
                    # 4-day window (<= 14) and 9 AQ / 7 WX vars (<= 10) -> 1.0 weighted call per endpoint
                    weighted_calls_used += 2.0
                    cams_lookup = aq_full.set_index("timestamp_utc")["pm2_5"]

                aq_actuals = aq_full[aq_full["timestamp_utc"] <= resolved_as_of].copy()
                if not aq_actuals.empty:
                    total_aq_upserted += store.upsert_air_quality(
                        aq_actuals, default_source="open_meteo_aq", validate=True
                    )

                # Observation frame driving lag features and alerts: station ground
                # truth when available, CAMS (legacy) otherwise.
                obs_frame = aq_actuals
                city_source = "cams"
                if station_cfg is not None:
                    if synthetic_smoke:
                        station_rows = synthetic_station_rows(aq_full, as_of_utc=resolved_as_of)
                    else:
                        station_rows = fetch_city_station_history(
                            city_id,
                            *station_fetch_window(resolved_as_of, station_history_days),
                            station_config=station_cfg,
                        )
                    total_station_upserted += store.upsert_station_pm25(station_rows)
                    station_target = store.query_city_station_target(
                        city_id,
                        min_stations=station_cfg.min_stations,
                        aggregation=station_cfg.aggregation,
                    )
                    station_obs = build_station_observation_frame(
                        station_target,
                        city_id=city_id,
                        cams_lookup=cams_lookup,
                        as_of_utc=resolved_as_of,
                        aq_covariates=aq_actuals,
                    )
                    if not station_obs.empty and station_obs["pm2_5"].notna().any():
                        obs_frame = station_obs
                        city_source = "station"
                    else:
                        logger.warning(
                            "No station PM2.5 for %s up to %s; scoring on CAMS values instead"
                            " (these predictions will not be reconciled against stations).",
                            city_id,
                            resolved_as_of.isoformat(),
                        )
                city_target_sources[city_id] = city_source
                if not obs_frame.empty:
                    alert_input_frames.append(
                        obs_frame.dropna(subset=["pm2_5"])[["city_id", "timestamp_utc", "pm2_5"]].copy()
                    )

                if not wx_df.empty:
                    total_wx_upserted += store.upsert_weather(
                        wx_df, default_source="open_meteo_forecast", validate=True
                    )

                city_obs_frames[city_id] = obs_frame
                city_scoring_inputs[city_id] = (obs_frame, wx_df, cams_lookup)
        finally:
            if client_cm is not None:
                client_cm.close()

        # Assemble strictly causal regional PM2.5 features across active cities (>= 2 cities)
        regional_by_city: dict[str, pd.DataFrame] = (
            _assemble_regional_features(
                city_obs_frames=city_obs_frames,
                store=store,
                as_of_utc=resolved_as_of,
                target_source=target_source,
                station_cfg=station_cfg,
            )
            if len(city_list) >= 2
            else {}
        )

        # Reconcile previously issued predictions whose targets have realized by resolved_as_of
        # so online Adaptive Conformal Inference (ACI) can adapt interval halfwidths.
        pre_reconciled_df = store.reconcile_predictions_with_actuals(
            aq_source="open_meteo_aq",
            as_of_utc=resolved_as_of,
            target_source=target_source,
            min_stations=station_cfg.min_stations if station_cfg else 1,
            aggregation=station_cfg.aggregation if station_cfg else "median",
        )

        for city_id in city_list:
            obs_frame, wx_df, cams_lookup = city_scoring_inputs[city_id]
            preds_df = _build_city_predictions(
                hotspots=hotspots,
                fire_coverage_start_utc=fire_coverage_start_utc,
                city_latlon=city_coords.get(city_id),
                city_id=city_id,
                aq_actuals=obs_frame,
                wx_df=wx_df,
                cams_lookup=cams_lookup,
                horizons=horizon_list,
                as_of_utc=resolved_as_of,
                model_dir=resolved_model_dir,
                explanations_out=explanation_frames,
                regional_df=regional_by_city.get(city_id),
                recent_reconciled=pre_reconciled_df,
            )
            if not preds_df.empty:
                # Write-once: an issue time already scored (e.g. restored from the
                # persisted history) keeps its original forecast.
                total_preds_upserted += store.upsert_predictions(
                    preds_df, validate=True, keep_existing=True
                )

        # Query full ledgers from DuckDB and reconcile delayed realized actuals
        all_predictions_df = store.query_predictions()
        reconciled_df = store.reconcile_predictions_with_actuals(
            aq_source="open_meteo_aq",
            as_of_utc=resolved_as_of,
            target_source=target_source,
            min_stations=station_cfg.min_stations if station_cfg else 1,
            aggregation=station_cfg.aggregation if station_cfg else "median",
        )

        # Evaluate alert episodes across recent realized observations
        alert_engine = AlertEngine()
        if alert_input_frames:
            combined_aq = pd.concat(alert_input_frames, ignore_index=True)
            alerts_df = alert_engine.evaluate(
                combined_aq,
                timestamp_col="timestamp_utc",
                value_col="pm2_5",
                city_col="city_id",
                as_of_utc=resolved_as_of,
            )
        else:
            alerts_df = alert_engine.evaluate(pd.DataFrame())

        # Export flat Parquet ledgers for direct Hugging Face Spaces hydration
        all_predictions_df.to_parquet(out_ledger_dir / "predictions.parquet", index=False)
        reconciled_df.to_parquet(out_ledger_dir / "reconciled.parquet", index=False)
        alerts_df.to_parquet(out_ledger_dir / "alerts.parquet", index=False)
        # Why the newest forecasts are what they are (per-feature contributions), and which
        # monitors the measured city value comes from.
        non_empty = [f for f in explanation_frames if not f.empty]
        explanations_df = (
            pd.concat(non_empty, ignore_index=True)
            if non_empty
            else pd.DataFrame(columns=list(EXPLANATION_LEDGER_COLUMNS))
        )
        explanations_df.to_parquet(out_ledger_dir / "explanations.parquet", index=False)
        if station_cfg is not None:
            latest_station_readings(store, station_cfg, as_of_utc=resolved_as_of).to_parquet(
                out_ledger_dir / "station_readings.parquet", index=False
            )

        # Export Hive-partitioned Parquet snapshots alongside flat ledgers
        partitioned_dir = out_ledger_dir / "partitioned"
        if not all_predictions_df.empty:
            store.export_partitioned_parquet("predictions_hourly", partitioned_dir)
        if total_aq_upserted > 0:
            store.export_partitioned_parquet("air_quality_hourly", partitioned_dir)
        if total_station_upserted > 0:
            store.export_partitioned_parquet("station_pm25_hourly", partitioned_dir)
            store.query_city_station_target(
                min_stations=station_cfg.min_stations if station_cfg else 1,
                aggregation=station_cfg.aggregation if station_cfg else "median",
            ).to_parquet(out_ledger_dir / "station_target.parquet", index=False)

    quota_status = compute_quota_status(
        cities=city_list,
        mode=mode,
        as_of_utc=resolved_as_of,
        weighted_calls_this_run=weighted_calls_used,
    )
    (out_ledger_dir / "quota_status.json").write_text(
        json.dumps(quota_status, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )

    result = HourlyJobResult(
        as_of_utc=resolved_as_of,
        cities=city_list,
        horizons=horizon_list,
        mode=mode,
        aq_rows_upserted=total_aq_upserted,
        weather_rows_upserted=total_wx_upserted,
        predictions_upserted=total_preds_upserted,
        reconciled_rows=len(reconciled_df),
        alert_episodes=len(alerts_df),
        target_source=target_source,
        station_rows_upserted=total_station_upserted,
        fire_hotspots_upserted=total_fire_upserted,
        model_revision=model_revision,
        city_target_sources=city_target_sources,
        duckdb_path=db_path,
        ledger_dir=out_ledger_dir,
        quota_status=quota_status,
    )
    logger.info(
        "Hourly job (%s, target=%s) complete as_of=%s | cities=%s | aq=%d wx=%d stations=%d"
        " preds=%d reconciled=%d alerts=%d | daily_quota=%.2f%%",
        result.mode,
        result.target_source,
        result.as_of_utc.isoformat(),
        ",".join(result.cities),
        result.aq_rows_upserted,
        result.weather_rows_upserted,
        result.station_rows_upserted,
        result.predictions_upserted,
        result.reconciled_rows,
        result.alert_episodes,
        result.quota_status["daily_quota_pct"],
    )
    return result


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m pm25_ops.scoring.hourly_job",
        description="Automated hourly PM2.5 live scoring, reconciliation, and Parquet ledger export.",
    )
    parser.add_argument(
        "--cities",
        nargs="+",
        default=None,
        help="City IDs to score (default: every city marked active in --config).",
    )
    parser.add_argument(
        "--horizons",
        nargs="+",
        type=int,
        default=[6, 24],
        help="Forecast horizons in hours (default: 6 24).",
    )
    parser.add_argument(
        "--duckdb-path",
        default="data/pm25_ops.duckdb",
        help="Path to DuckDB database file (default: data/pm25_ops.duckdb).",
    )
    parser.add_argument(
        "--ledger-dir",
        default="data/ledgers",
        help="Output directory for Parquet ledgers and quota_status.json (default: data/ledgers).",
    )
    parser.add_argument(
        "--model-dir",
        default="artifacts/models",
        help="Optional directory containing serialized model artifacts.",
    )
    parser.add_argument(
        "--model-repo",
        default=None,
        help="Hugging Face model repo with champion models, downloaded into --model-dir before"
        " scoring (default: env PM25_MODEL_REPO; empty disables).",
    )
    parser.add_argument(
        "--config",
        default="configs/cities.yaml",
        help="Path to cities YAML config (default: configs/cities.yaml).",
    )
    parser.add_argument(
        "--as-of-utc",
        default=None,
        help="Optional ISO-8601 UTC reference timestamp (defaults to current UTC hour, or fixed date in --synthetic-smoke).",
    )
    parser.add_argument(
        "--pace-sec",
        type=float,
        default=1.0,
        help="Minimum seconds between Open-Meteo HTTP requests in live mode (default: 1.0).",
    )
    parser.add_argument(
        "--synthetic-smoke",
        action="store_true",
        help="Run end-to-end offline using deterministic synthetic multi-city data.",
    )
    parser.add_argument(
        "--target-source",
        choices=("station", "cams"),
        default="station",
        help="Ground truth for features, alerts and reconciliation: Thai PCD station"
        " median (default) or legacy CAMS model values.",
    )
    parser.add_argument(
        "--stations-config",
        default=None,
        help="Path to stations YAML (default: configs/stations.yaml).",
    )
    parser.add_argument(
        "--station-history-days",
        type=int,
        default=DEFAULT_STATION_HISTORY_DAYS,
        help="Days of Air4Thai history fetched each run for lag features (default: 10).",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    args = _build_arg_parser().parse_args(argv)
    result = run_hourly_job(
        cities=args.cities if args.cities is not None else active_city_ids(args.config),
        horizons=args.horizons,
        duckdb_path=args.duckdb_path,
        ledger_dir=args.ledger_dir,
        model_dir=args.model_dir,
        model_repo=args.model_repo,
        config_path=args.config,
        synthetic_smoke=args.synthetic_smoke,
        as_of_utc=args.as_of_utc,
        pace_sec=args.pace_sec,
        target_source=args.target_source,
        stations_config_path=args.stations_config,
        station_history_days=args.station_history_days,
    )
    print(
        json.dumps(
            {
                "mode": result.mode,
                "as_of_utc": result.as_of_utc.isoformat(),
                "cities": list(result.cities),
                "horizons": list(result.horizons),
                "aq_rows_upserted": result.aq_rows_upserted,
                "weather_rows_upserted": result.weather_rows_upserted,
                "predictions_upserted": result.predictions_upserted,
                "reconciled_rows": result.reconciled_rows,
                "alert_episodes": result.alert_episodes,
                "target_source": result.target_source,
                "station_rows_upserted": result.station_rows_upserted,
                "fire_hotspots_upserted": result.fire_hotspots_upserted,
                "model_revision": result.model_revision,
                "city_target_sources": result.city_target_sources,
                "daily_quota_pct": result.quota_status["daily_quota_pct"],
                "ledger_dir": str(result.ledger_dir),
            }
        )
    )
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
