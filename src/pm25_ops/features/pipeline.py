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

from pm25_ops.features.fire import FIRE_FEATURE_COLUMNS

logger = logging.getLogger(__name__)

LAG_HOURS: tuple[int, ...] = (1, 3, 6, 12, 24, 48, 168)
ROLLING_WINDOWS: tuple[int, ...] = (6, 24)
# Minimum history span (in days, ~10 months) before emitting non-zero seasonal
# month_bkk_sin / month_bkk_cos encodings; shorter histories zero them out to
# prevent linear/tree models from extrapolating a partial-year trend.
MIN_SEASONAL_HISTORY_DAYS: float = 300.0

CAMS_COL: str = "cams_pm2_5_forecast"
TARGET_COL: str = "target_pm2_5"
CAMS_RESIDUAL_COL: str = "target_cams_residual"
# CAMS PM2.5 valid at each row's own timestamp (station-target frames carry this
# alongside the station ``pm2_5``).
CAMS_RAW_COL: str = "cams_pm2_5"
INTERPOLATED_FLAG_COL: str = "pm2_5_is_interpolated"

# CAMS composition at issue time t: aerosol load (AOD, dust) and combustion/traffic
# tracers (NO2, CO). Emitted only when the source column is present.
CAMS_COMPOSITION_SOURCES: dict[str, str] = {
    "cams_aod_current": "aerosol_optical_depth",
    "cams_dust_current": "dust",
    "cams_no2_current": "nitrogen_dioxide",
    "cams_co_current": "carbon_monoxide",
}

# Traffic-activity proxy for the target hour. No free hourly Bangkok traffic feed exists,
# so this is a calendar proxy: Bangkok working days and local rush hours.
TRAFFIC_PROXY_FEATURE_COLUMNS: tuple[str, ...] = (
    "is_working_day_target",
    "is_rush_hour_target",
)
RUSH_HOURS_BKK: frozenset[int] = frozenset({7, 8, 9, 16, 17, 18, 19})

# Emitted only when ``cams_pm2_5`` is present (station ground-truth target).
STATION_CAMS_FEATURE_COLUMNS: tuple[str, ...] = (
    "cams_pm2_5_current",
    "station_cams_bias_current",
    "station_cams_bias_roll_mean_24h",
)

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
    if include_cams:
        cols.extend(c for c in STATION_CAMS_FEATURE_COLUMNS if c in df.columns)
    cols.extend(c for c in CAMS_COMPOSITION_SOURCES if c in df.columns)
    cols.extend(c for c in TRAFFIC_PROXY_FEATURE_COLUMNS if c in df.columns)
    cols.extend(c for c in FIRE_FEATURE_COLUMNS if c in df.columns)
    return cols


def interpolate_short_gaps(series: pd.Series, max_gap_hours: int) -> pd.Series:
    """Causally forward-fill up to ``max_gap_hours`` consecutive NaNs; leave longer gaps NaN.

    Uses strictly causal forward-fill (``ffill(limit=max_gap_hours)``) rather than
    bidirectional interpolation so future observations never leak into lag or rolling
    features computed at earlier timestamps.
    """
    values = series.astype(float)
    if max_gap_hours <= 0 or not values.isna().any():
        return values
    return values.ffill(limit=int(max_gap_hours))


def _reindex_per_city_hourly(work: pd.DataFrame) -> pd.DataFrame:
    """Reindex each city onto a contiguous hourly UTC grid before row-based shifts.

    Inserted gap rows carry ``_is_orig_row = False`` and ``NaN`` feature values so
    ``.shift(k)`` and ``.rolling(w)`` always correspond to true ``k``-hour / ``w``-hour
    offsets. Callers filter back to ``_is_orig_row`` after computing lags and targets.
    """
    work = work.copy()
    work["_is_orig_row"] = True
    parts: list[pd.DataFrame] = []
    one_hour = pd.Timedelta(hours=1)

    for city_id, grp in work.groupby("city_id", sort=False):
        grp = grp.drop_duplicates(subset=["forecast_issue_time_utc"], keep="last")
        if len(grp) < 2:
            parts.append(grp)
            continue
        ts = grp["forecast_issue_time_utc"]
        min_ts = ts.iloc[0]
        max_ts = ts.iloc[-1]
        expected_len = int((max_ts - min_ts) // one_hour) + 1
        offsets = ts - min_ts
        is_hourly_aligned = bool((offsets % one_hour == pd.Timedelta(0)).all())
        if not is_hourly_aligned or len(grp) == expected_len:
            parts.append(grp)
            continue

        grid = pd.date_range(start=min_ts, end=max_ts, freq="h", tz="UTC")
        reindexed = grp.set_index("forecast_issue_time_utc").reindex(grid)
        reindexed.index.name = "forecast_issue_time_utc"
        reindexed = reindexed.reset_index()
        reindexed["city_id"] = city_id
        reindexed["timestamp_utc"] = reindexed["forecast_issue_time_utc"]
        reindexed["_is_orig_row"] = reindexed["_is_orig_row"].eq(True)
        parts.append(reindexed)

    return pd.concat(parts, ignore_index=True)


def select_trainable_rows(feat_df: pd.DataFrame) -> pd.DataFrame:
    """Keep rows usable for fitting and fair model comparison.

    Drops rows with no target, no current observation (persistence would be
    undefined), and, for station-target frames, no CAMS forecast (so every model,
    including ``raw_cams``, is scored on the same hours and SS_CAMS is defined).
    """
    subset = [TARGET_COL]
    if "pm2_5_current" in feat_df.columns:
        subset.append("pm2_5_current")
    if CAMS_RAW_COL in feat_df.columns and CAMS_COL in feat_df.columns:
        subset.append(CAMS_COL)
    return feat_df.dropna(subset=subset).reset_index(drop=True)


def describe_target_source(raw_df: pd.DataFrame) -> str:
    """Label the ground truth a raw frame carries: ``station``, ``cams`` or ``synthetic``."""
    if CAMS_RAW_COL in raw_df.columns:
        return "station"
    if "target_source" in raw_df.columns:
        return "cams"
    return "synthetic"


def build_features(
    df: pd.DataFrame,
    horizon_h: int = 6,
    *,
    include_target: bool = True,
    enable_seasonal_month: bool | None = None,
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

    # Sort deterministically per city and reindex onto a contiguous hourly grid so
    # all row-based shifts and rolling windows correspond to exact hour offsets.
    work = work.sort_values(["city_id", "forecast_issue_time_utc"]).reset_index(drop=True)
    work = _reindex_per_city_hourly(work)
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

    # 1b. Station-target frames: CAMS as covariate + reference forecast.
    # ``cams_pm2_5`` holds the CAMS value valid at each row's timestamp. The value at
    # the target hour is treated as the CAMS forecast for t + h, issued by t (a
    # declared known-future input, like the weather forecast). The station-minus-CAMS
    # bias uses only hours <= t.
    if CAMS_RAW_COL in work.columns:
        cams_raw = work[CAMS_RAW_COL].astype(float)
        if CAMS_COL not in work.columns:
            work[CAMS_COL] = work.groupby("city_id", sort=False)[CAMS_RAW_COL].shift(
                -int(horizon_h)
            ).astype(float)
        work["cams_pm2_5_current"] = cams_raw
        work["station_cams_bias_current"] = work["pm2_5"].astype(float) - cams_raw
        work["station_cams_bias_roll_mean_24h"] = work.groupby("city_id", sort=False)[
            "station_cams_bias_current"
        ].transform(lambda s: s.rolling(window=24, min_periods=1).mean()).astype(float)

    # 2. Deterministic Asia/Bangkok calendar features for target_time_utc (zero future data leakage)
    target_bkk = _to_bangkok_tz(work["target_time_utc"])
    hour = target_bkk.dt.hour.astype(float)
    dow = target_bkk.dt.day_of_week.astype(float)
    month = (target_bkk.dt.month - 1).astype(float)

    work["hour_bkk_sin"] = np.sin(2.0 * np.pi * hour / 24.0)
    work["hour_bkk_cos"] = np.cos(2.0 * np.pi * hour / 24.0)
    work["dow_bkk_sin"] = np.sin(2.0 * np.pi * dow / 7.0)
    work["dow_bkk_cos"] = np.cos(2.0 * np.pi * dow / 7.0)
    if enable_seasonal_month is True:
        use_month = pd.Series(True, index=work.index)
    elif enable_seasonal_month is False:
        use_month = pd.Series(False, index=work.index)
    else:
        span_days = work.groupby("city_id", sort=False)["forecast_issue_time_utc"].transform(
            lambda s: (s.max() - s.min()).total_seconds() / 86400.0
        )
        use_month = span_days >= MIN_SEASONAL_HISTORY_DAYS
    work["month_bkk_sin"] = np.where(use_month, np.sin(2.0 * np.pi * month / 12.0), 0.0)
    work["month_bkk_cos"] = np.where(use_month, np.cos(2.0 * np.pi * month / 12.0), 0.0)
    work["is_th_holiday"] = add_thai_holiday_flag(work["target_time_utc"])
    working = (dow < 5) & (work["is_th_holiday"] == 0)
    work["is_working_day_target"] = working.astype("int8")
    work["is_rush_hour_target"] = (working & hour.isin(RUSH_HOURS_BKK)).astype("int8")

    # 2b. CAMS composition at issue time t (columns of the row at t: causal).
    for feature_col, source_col in CAMS_COMPOSITION_SOURCES.items():
        if source_col in work.columns:
            work[feature_col] = pd.to_numeric(work[source_col], errors="coerce").astype(float)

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
        if INTERPOLATED_FLAG_COL in work.columns:
            # Gap-filled hours may feed lag features but are never scored as truth.
            target_is_filled = (
                work[INTERPOLATED_FLAG_COL]
                .eq(True)
                .groupby(work["city_id"], sort=False)
                .shift(-int(horizon_h), fill_value=False)
                .astype(bool)
            )
            work.loc[target_is_filled, TARGET_COL] = np.nan
        if CAMS_COL in work.columns:
            work[CAMS_RESIDUAL_COL] = work[TARGET_COL] - work[CAMS_COL].astype(float)
        else:
            work[CAMS_RESIDUAL_COL] = np.nan

    return work.loc[work["_is_orig_row"]].drop(columns=["_is_orig_row"]).reset_index(drop=True)
