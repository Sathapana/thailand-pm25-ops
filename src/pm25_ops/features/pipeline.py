"""Strict point-in-time feature pipeline for hourly PM2.5 forecasting.

Every feature emitted at ``forecast_issue_time_utc = t`` is computed strictly
from observations at timestamps ``<= t`` and deterministic calendar attributes
of ``target_time_utc = t + horizon_h``. Mutating any row strictly after ``t``
cannot alter any feature row at or before ``t``.
"""

from __future__ import annotations

import logging
from collections.abc import Iterable
from datetime import date, timedelta, timezone

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

LAG_HOURS: tuple[int, ...] = (1, 3, 6, 12, 24, 48, 168)
ROLLING_WINDOWS: tuple[int, ...] = (6, 24)

CAMS_COL: str = "cams_pm2_5_forecast"
TARGET_COL: str = "target_pm2_5"
CAMS_RESIDUAL_COL: str = "target_cams_residual"

WEATHER_FEATURE_COLUMNS: tuple[str, ...] = (
    "temperature_2m",
    "relative_humidity_2m",
    "precipitation",
    "wind_speed_10m",
    "wind_direction_10m",
    "wind_u",
    "wind_v",
    "boundary_layer_height",
    "surface_pressure",
)

CALENDAR_FEATURE_COLUMNS: tuple[str, ...] = (
    "hour_bkk_sin",
    "hour_bkk_cos",
    "dow_bkk_sin",
    "dow_bkk_cos",
    "month_bkk_sin",
    "month_bkk_cos",
    "is_th_holiday",
)

CORE_FEATURE_COLUMNS: tuple[str, ...] = (
    "pm2_5_current",
    *(f"pm2_5_lag_{h}h" for h in LAG_HOURS),
    *(f"pm2_5_roll_mean_{w}h" for w in ROLLING_WINDOWS),
    *(f"pm2_5_roll_std_{w}h" for w in ROLLING_WINDOWS),
    *CALENDAR_FEATURE_COLUMNS,
    *WEATHER_FEATURE_COLUMNS,
)

# Offline fallback Thai national holidays used only if `python-holidays` is not installed.
_FALLBACK_TH_FIXED_MD: set[tuple[int, int]] = {
    (1, 1),    # New Year's Day
    (4, 6),    # Chakri Memorial Day
    (4, 13),   # Songkran Festival
    (4, 14),   # Songkran Festival
    (4, 15),   # Songkran Festival
    (5, 1),    # National Labour Day
    (5, 4),    # Coronation Day
    (6, 3),    # Queen Suthida's Birthday
    (7, 28),   # King Vajiralongkorn's Birthday
    (8, 12),   # Mother's Day
    (10, 13),  # King Bhumibol Memorial Day
    (10, 23),  # Chulalongkorn Day
    (12, 5),   # Father's Day
    (12, 10),  # Constitution Day
    (12, 31),  # New Year's Eve
}

_BKK_FIXED_OFFSET = timezone(timedelta(hours=7))


def _to_bangkok_tz(utc_series: pd.Series) -> pd.Series:
    """Convert a UTC datetime Series to Asia/Bangkok (UTC+7, no DST)."""
    ts = pd.to_datetime(utc_series, utc=True)
    try:
        return ts.dt.tz_convert("Asia/Bangkok")
    except Exception:
        # Windows environments without `tzdata` still support fixed UTC+7
        # (Thailand does not observe daylight saving time).
        return ts.dt.tz_convert(_BKK_FIXED_OFFSET)


def _get_thai_holiday_dates(years: Iterable[int]) -> set[date]:
    """Return offline Thai public holiday dates using python-holidays('TH')."""
    unique_years = sorted({int(y) for y in years})
    if not unique_years:
        return set()
    try:
        import holidays as py_holidays  # type: ignore[import-untyped]

        th_cal = py_holidays.country_holidays("TH", years=unique_years)
        return set(th_cal.keys())
    except ImportError:
        logger.warning(
            "python-holidays is not installed; falling back to built-in fixed Thai holiday table."
        )
        return {
            date(year, month, day)
            for year in unique_years
            for month, day in _FALLBACK_TH_FIXED_MD
        }


def add_thai_holiday_flag(timestamps_utc: pd.Series) -> pd.Series:
    """Compute binary Thai public holiday flag (0/1) in Asia/Bangkok local date."""
    bkk_ts = _to_bangkok_tz(timestamps_utc)
    local_dates = bkk_ts.dt.date
    holiday_dates = _get_thai_holiday_dates(bkk_ts.dt.year.dropna().unique())
    return local_dates.isin(holiday_dates).astype("int8")


def compute_wind_uv(
    wind_speed_10m: pd.Series, wind_direction_10m: pd.Series
) -> tuple[pd.Series, pd.Series]:
    """Convert meteorological wind speed & direction (deg from North) to (u, v)."""
    rad = np.deg2rad(wind_direction_10m.astype(float))
    speed = wind_speed_10m.astype(float)
    wind_u = -speed * np.sin(rad)
    wind_v = -speed * np.cos(rad)
    return wind_u, wind_v


def get_feature_columns(df: pd.DataFrame, include_cams: bool = True) -> list[str]:
    """Return ordered list of numeric model feature columns present in ``df``."""
    cols = [c for c in CORE_FEATURE_COLUMNS if c in df.columns]
    if include_cams and CAMS_COL in df.columns:
        cols.append(CAMS_COL)
    return cols


def build_features(
    df: pd.DataFrame,
    horizon_h: int = 6,
    *,
    include_target: bool = True,
) -> pd.DataFrame:
    """Build strict point-in-time feature table for a given forecast horizon.

    Parameters
    ----------
    df:
        Input hourly dataframe containing at minimum ``timestamp_utc`` (or
        ``forecast_issue_time_utc``) and ``pm2_5``. Optional canonical columns:
        ``city_id``, ``pm10``, ``temperature_2m``, ``relative_humidity_2m``,
        ``precipitation``, ``wind_speed_10m``, ``wind_direction_10m``,
        ``boundary_layer_height``, ``surface_pressure``, ``cams_pm2_5_forecast``.
    horizon_h:
        Forecast lead time in hours (e.g. ``6`` or ``24``). Must be positive.
    include_target:
        When ``True``, attach ``target_pm2_5 = pm2_5(t + horizon_h)`` and
        ``target_cams_residual = target_pm2_5 - cams_pm2_5_forecast`` (when
        CAMS is present). Targets are never included in ``get_feature_columns``.

    Returns
    -------
    pd.DataFrame
        Point-in-time aligned dataframe with lineage keys
        ``(city_id, forecast_issue_time_utc, target_time_utc, horizon_h)``,
        lagged/rolling PM2.5 features, cyclical Asia/Bangkok calendar features,
        offline Thai holiday flag, wind u/v vectors, weather covariates, and
        optional CAMS forecast & targets.
    """
    if horizon_h <= 0:
        raise ValueError(f"horizon_h must be a positive integer, got {horizon_h}")

    if df.empty:
        return pd.DataFrame()

    work = df.copy()

    if "city_id" not in work.columns:
        work["city_id"] = "bangkok"

    if "forecast_issue_time_utc" in work.columns:
        issue_ts = pd.to_datetime(work["forecast_issue_time_utc"], utc=True)
    elif "timestamp_utc" in work.columns:
        issue_ts = pd.to_datetime(work["timestamp_utc"], utc=True)
    else:
        raise KeyError("Input dataframe must contain 'timestamp_utc' or 'forecast_issue_time_utc'.")

    if "pm2_5" not in work.columns:
        raise KeyError("Input dataframe must contain 'pm2_5'.")

    work["forecast_issue_time_utc"] = issue_ts
    if "timestamp_utc" not in work.columns:
        work["timestamp_utc"] = issue_ts
    else:
        work["timestamp_utc"] = pd.to_datetime(work["timestamp_utc"], utc=True)

    # Sort deterministically per city so all shifts and rollings are strictly causal.
    work = work.sort_values(["city_id", "forecast_issue_time_utc"]).reset_index(drop=True)
    work["horizon_h"] = int(horizon_h)
    work["target_time_utc"] = work["forecast_issue_time_utc"] + pd.to_timedelta(
        int(horizon_h), unit="h"
    )

    # 1. Strictly causal PM2.5 lags & backward-looking rolling windows (<= t only)
    grouped_pm25 = work.groupby("city_id", sort=False)["pm2_5"]
    work["pm2_5_current"] = work["pm2_5"].astype(float)

    for lag in LAG_HOURS:
        work[f"pm2_5_lag_{lag}h"] = grouped_pm25.shift(lag).astype(float)

    # 24h seasonal naive value y(t + h - 24): for h=6 -> lag 18h; for h=24 -> lag 0h.
    seasonal_lag = max(0, 24 - int(horizon_h))
    work["pm2_5_seasonal_naive_24h"] = (
        grouped_pm25.shift(seasonal_lag).astype(float)
        if seasonal_lag > 0
        else work["pm2_5"].astype(float)
    )

    for window in ROLLING_WINDOWS:
        roll_mean = grouped_pm25.transform(
            lambda s, w=window: s.rolling(window=w, min_periods=1).mean()
        )
        roll_std = grouped_pm25.transform(
            lambda s, w=window: s.rolling(window=w, min_periods=1).std().fillna(0.0)
        )
        work[f"pm2_5_roll_mean_{window}h"] = roll_mean.astype(float)
        work[f"pm2_5_roll_std_{window}h"] = roll_std.astype(float)

    # 2. Deterministic Asia/Bangkok calendar features for target_time_utc (zero future data leakage)
    target_bkk = _to_bangkok_tz(work["target_time_utc"])
    hour = target_bkk.dt.hour.astype(float)
    dow = target_bkk.dt.dayofweek.astype(float)
    month = (target_bkk.dt.month - 1).astype(float)

    work["hour_bkk_sin"] = np.sin(2.0 * np.pi * hour / 24.0)
    work["hour_bkk_cos"] = np.cos(2.0 * np.pi * hour / 24.0)
    work["dow_bkk_sin"] = np.sin(2.0 * np.pi * dow / 7.0)
    work["dow_bkk_cos"] = np.cos(2.0 * np.pi * dow / 7.0)
    work["month_bkk_sin"] = np.sin(2.0 * np.pi * month / 12.0)
    work["month_bkk_cos"] = np.cos(2.0 * np.pi * month / 12.0)
    work["is_th_holiday"] = add_thai_holiday_flag(work["target_time_utc"])

    # 3. Wind u/v vector decomposition from covariates available at issue time t
    if "wind_speed_10m" in work.columns and "wind_direction_10m" in work.columns:
        work["wind_u"], work["wind_v"] = compute_wind_uv(
            work["wind_speed_10m"], work["wind_direction_10m"]
        )
    else:
        work["wind_u"] = np.nan
        work["wind_v"] = np.nan

    # 4. Target & CAMS residual target (training/evaluation columns only)
    if include_target:
        work[TARGET_COL] = grouped_pm25.shift(-int(horizon_h)).astype(float)
        if CAMS_COL in work.columns:
            work[CAMS_RESIDUAL_COL] = work[TARGET_COL] - work[CAMS_COL].astype(float)
        else:
            work[CAMS_RESIDUAL_COL] = np.nan

    return work
