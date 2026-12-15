"""Pandera data contracts for PM2.5 air quality, meteorology, predictions, and actuals.

Enforces timezone-aware UTC timestamps, physical value bounds, per-batch null-rate
ceilings, and Air4Thai ``-1`` missing-value sentinel coercion.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from datetime import UTC

import numpy as np
import pandas as pd

try:
    import pandera.pandas as pa
except ImportError:  # pragma: no cover
    import pandera as pa  # type: ignore[no-redef]


# Canonical column groups (Section 2.2 of framing-dossier.md)
KEY_COLUMNS: tuple[str, ...] = (
    "city_id",
    "timestamp_utc",
    "forecast_issue_time_utc",
    "target_time_utc",
    "horizon_h",
)

AIR_QUALITY_VARIABLES: tuple[str, ...] = (
    "pm2_5",
    "pm10",
    "carbon_monoxide",
    "nitrogen_dioxide",
    "ozone",
    "us_aqi",
    "european_aqi",
)

# CAMS aerosol fields requested in the same Air Quality call (9 vars <= 10 keeps the
# call at weight 1.0). Optional and nullable so older stores and synthetic frames
# without them still validate.
AEROSOL_VARIABLES: tuple[str, ...] = (
    "aerosol_optical_depth",
    "dust",
)

WEATHER_VARIABLES: tuple[str, ...] = (
    "temperature_2m",
    "relative_humidity_2m",
    "precipitation",
    "wind_speed_10m",
    "wind_direction_10m",
    "boundary_layer_height",
    "surface_pressure",
)

VALID_HORIZONS: tuple[int, ...] = (6, 24)
DEFAULT_MAX_NULL_RATE: float = 0.20


def _is_utc_datetime_series(series: pd.Series) -> bool:
    """Return True iff *series* has a timezone-aware UTC datetime dtype."""
    dtype = series.dtype
    if not isinstance(dtype, pd.DatetimeTZDtype):
        return False
    tz = dtype.tz
    if tz is None:
        return False
    if tz is UTC:
        return True
    tz_str = str(tz).upper()
    if tz_str in {"UTC", "UTC+00:00", "ETC/UTC", "TZUTC()"}:
        return True
    zone = getattr(tz, "zone", None)
    return isinstance(zone, str) and zone.upper() in {"UTC", "ETC/UTC"}


def _utc_timestamp_check() -> pa.Check:
    return pa.Check(
        _is_utc_datetime_series,
        element_wise=False,
        name="is_utc_timestamp",
        error="Timestamp column must be timezone-aware UTC (e.g. datetime64[ns, UTC]).",
    )


def _null_rate_check(max_null_rate: float = DEFAULT_MAX_NULL_RATE) -> pa.Check:
    def _check(series: pd.Series) -> bool:
        if len(series) == 0:
            return True
        return float(series.isna().mean()) <= max_null_rate

    return pa.Check(
        _check,
        element_wise=False,
        ignore_na=False,
        name=f"max_null_rate_{max_null_rate:.2f}",
        error=f"Null rate exceeds maximum allowed threshold of {max_null_rate:.0%}.",
    )


def _non_empty_str_check() -> pa.Check:
    return pa.Check(
        lambda s: s.astype(str).str.strip().str.len() > 0,
        name="non_empty_string",
        error="String identifier must be non-empty.",
    )


def _float_col(
    *,
    ge: float | None = None,
    le: float | None = None,
    nullable: bool = True,
    max_null_rate: float = DEFAULT_MAX_NULL_RATE,
    required: bool = True,
) -> pa.Column:
    checks: list[pa.Check] = []
    if ge is not None and le is not None:
        checks.append(pa.Check.in_range(ge, le, include_min=True, include_max=True))
    elif ge is not None:
        checks.append(pa.Check.greater_than_or_equal_to(ge))
    elif le is not None:
        checks.append(pa.Check.less_than_or_equal_to(le))
    if nullable:
        checks.append(_null_rate_check(max_null_rate))
    return pa.Column(
        float,
        checks=checks,
        nullable=nullable,
        required=required,
        coerce=True,
    )


def _utc_col(*, required: bool = True) -> pa.Column:
    # Do not coerce so naive or non-UTC timestamps fail validation explicitly.
    return pa.Column(
        checks=[_utc_timestamp_check()],
        nullable=False,
        required=required,
        coerce=False,
    )


AirQualitySchema = pa.DataFrameSchema(
    columns={
        "city_id": pa.Column(
            str,
            checks=[_non_empty_str_check()],
            nullable=False,
            coerce=False,
        ),
        "timestamp_utc": _utc_col(),
        "pm2_5": _float_col(ge=0.0),
        "pm10": _float_col(ge=0.0),
        "carbon_monoxide": _float_col(ge=0.0),
        "nitrogen_dioxide": _float_col(ge=0.0),
        "ozone": _float_col(ge=0.0),
        "us_aqi": _float_col(ge=0.0),
        "european_aqi": _float_col(ge=0.0),
        "aerosol_optical_depth": _float_col(ge=0.0, required=False, max_null_rate=1.0),
        "dust": _float_col(ge=0.0, required=False, max_null_rate=1.0),
        "source": pa.Column(
            str,
            checks=[_non_empty_str_check()],
            nullable=False,
            required=False,
            coerce=False,
        ),
    },
    name="AirQualitySchema",
    strict=False,
)


WeatherSchema = pa.DataFrameSchema(
    columns={
        "city_id": pa.Column(
            str,
            checks=[_non_empty_str_check()],
            nullable=False,
            coerce=False,
        ),
        "timestamp_utc": _utc_col(),
        "temperature_2m": _float_col(ge=-50.0, le=60.0),
        "relative_humidity_2m": _float_col(ge=0.0, le=100.0),
        "precipitation": _float_col(ge=0.0),
        "wind_speed_10m": _float_col(ge=0.0),
        "wind_direction_10m": _float_col(ge=0.0, le=360.0),
        "boundary_layer_height": _float_col(ge=0.0),
        "surface_pressure": _float_col(ge=800.0, le=1100.0),
        "source": pa.Column(
            str,
            checks=[_non_empty_str_check()],
            nullable=False,
            required=False,
            coerce=False,
        ),
    },
    name="WeatherSchema",
    strict=False,
)


def _check_target_matches_issue_plus_horizon(df: pd.DataFrame) -> bool:
    if df.empty:
        return True
    expected = df["forecast_issue_time_utc"] + pd.to_timedelta(df["horizon_h"], unit="h")
    return bool((df["target_time_utc"] == expected).all())


PredictionSchema = pa.DataFrameSchema(
    columns={
        "city_id": pa.Column(
            str,
            checks=[_non_empty_str_check()],
            nullable=False,
            coerce=False,
        ),
        "forecast_issue_time_utc": _utc_col(),
        "target_time_utc": _utc_col(),
        "horizon_h": pa.Column(
            int,
            checks=[pa.Check.isin(VALID_HORIZONS)],
            nullable=False,
            coerce=True,
        ),
        "model_name": pa.Column(
            str,
            checks=[_non_empty_str_check()],
            nullable=False,
            coerce=False,
        ),
        "y_pred": _float_col(ge=0.0, nullable=False),
        "cams_pm2_5_forecast": _float_col(ge=0.0, nullable=True, required=False),
        "y_pred_lower": _float_col(ge=0.0, nullable=True, required=False),
        "y_pred_upper": _float_col(ge=0.0, nullable=True, required=False),
    },
    checks=[
        pa.Check(
            _check_target_matches_issue_plus_horizon,
            name="target_time_equals_issue_plus_horizon",
            error="target_time_utc must equal forecast_issue_time_utc + horizon_h hours.",
        )
    ],
    name="PredictionSchema",
    strict=False,
)


ActualSchema = pa.DataFrameSchema(
    columns={
        "city_id": pa.Column(
            str,
            checks=[_non_empty_str_check()],
            nullable=False,
            coerce=False,
        ),
        "timestamp_utc": _utc_col(),
        "pm2_5": _float_col(ge=0.0),
        "source": pa.Column(
            str,
            checks=[_non_empty_str_check()],
            nullable=False,
            required=False,
            coerce=False,
        ),
    },
    name="ActualSchema",
    strict=False,
)


def coerce_air4thai_sentinel(
    df: pd.DataFrame,
    columns: Sequence[str] | Iterable[str] | None = None,
    sentinel: float = -1.0,
) -> pd.DataFrame:
    """Replace Thai PCD Air4Thai missing-value sentinels (``-1``) with ``NaN``.

    Air4Thai ``getNewAQI_JSON.php`` encodes missing/unmeasured pollutants as numeric
    ``-1`` (or string ``"-1"``). This helper returns a copy of *df* with sentinel
    values coerced to ``np.nan`` before Pandera validation.

    Parameters
    ----------
    df:
        Input DataFrame containing pollutant observations.
    columns:
        Columns to coerce. Defaults to all canonical ``AIR_QUALITY_VARIABLES``
        present in *df*.
    sentinel:
        Numeric sentinel value to replace with ``np.nan`` (default ``-1.0``).
    """
    out = df.copy()
    target_cols = (
        [c for c in columns if c in out.columns]
        if columns is not None
        else [c for c in AIR_QUALITY_VARIABLES if c in out.columns]
    )
    sentinel_strs = {str(int(sentinel)), str(float(sentinel))}
    for col in target_cols:
        series = out[col]
        if pd.api.types.is_numeric_dtype(series):
            out[col] = series.astype(float).where(series.astype(float) != sentinel, np.nan)
        else:
            cleaned = series.replace(list(sentinel_strs), np.nan)
            numeric = pd.to_numeric(cleaned, errors="coerce")
            out[col] = numeric.where(numeric != sentinel, np.nan)
    return out


__all__ = [
    "AIR_QUALITY_VARIABLES",
    "AEROSOL_VARIABLES",
    "WEATHER_VARIABLES",
    "KEY_COLUMNS",
    "VALID_HORIZONS",
    "DEFAULT_MAX_NULL_RATE",
    "AirQualitySchema",
    "WeatherSchema",
    "PredictionSchema",
    "ActualSchema",
    "coerce_air4thai_sentinel",
]
