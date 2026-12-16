"""Causal experimental feature transforms for PM2.5 research iterations.

Every feature computed at issue time ``t`` uses ONLY observations at timestamps
``<= t`` (strictly backward lags/rolling/EWMA and current-hour weather), ensuring
zero future data leakage when evaluated in ``eval_harness.run_benchmark``.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

EXPERIMENTAL_FEATURE_COLUMNS: tuple[str, ...] = (
    "exp_pm25_momentum_3h",
    "exp_pm25_momentum_6h",
    "exp_pm25_ratio_24h",
    "exp_pm25_ewm_12h",
    "exp_horizon_scaled_momentum",
    "exp_ventilation_index",
    "exp_stagnation_flag",
    "exp_humidity_pm25_interaction",
)


def _group_pm25_series(df: pd.DataFrame) -> tuple[pd.Series, pd.Series | None]:
    if "pm2_5_current" in df.columns:
        pm25 = pd.to_numeric(df["pm2_5_current"], errors="coerce").astype(float)
    elif "pm2_5" in df.columns:
        pm25 = pd.to_numeric(df["pm2_5"], errors="coerce").astype(float)
    else:
        raise KeyError("DataFrame must contain 'pm2_5_current' or 'pm2_5'.")

    city_col = df["city_id"] if "city_id" in df.columns else None
    return pm25, city_col


def add_experimental_features(df: pd.DataFrame, horizon_h: int) -> pd.DataFrame:
    """Add strictly causal experimental PM2.5 momentum & atmospheric dispersion features.

    Preserves all existing columns and row order safely on a copy of ``df``.
    """
    if horizon_h <= 0:
        raise ValueError(f"horizon_h must be a positive integer, got {horizon_h}")

    out = df.copy()
    if out.empty:
        return out

    pm25, city_col = _group_pm25_series(out)

    # 1. Causal lagged PM2.5 momentum (reuse hourly-grid lags from build_features when present)
    if "pm2_5_lag_3h" in out.columns:
        lag_3h = pd.to_numeric(out["pm2_5_lag_3h"], errors="coerce").astype(float)
    elif city_col is not None:
        lag_3h = pm25.groupby(city_col, sort=False).shift(3)
    else:
        lag_3h = pm25.shift(3)

    if "pm2_5_lag_6h" in out.columns:
        lag_6h = pd.to_numeric(out["pm2_5_lag_6h"], errors="coerce").astype(float)
    elif city_col is not None:
        lag_6h = pm25.groupby(city_col, sort=False).shift(6)
    else:
        lag_6h = pm25.shift(6)

    out["exp_pm25_momentum_3h"] = (pm25 - lag_3h).astype(float)
    out["exp_pm25_momentum_6h"] = (pm25 - lag_6h).astype(float)

    # 2. Causal spike ratio relative to trailing 24h rolling mean
    if "pm2_5_roll_mean_24h" in out.columns:
        roll_24h = pd.to_numeric(out["pm2_5_roll_mean_24h"], errors="coerce").astype(float)
    elif city_col is not None:
        roll_24h = pm25.groupby(city_col, sort=False).transform(
            lambda s: s.rolling(window=24, min_periods=1).mean()
        )
    else:
        roll_24h = pm25.rolling(window=24, min_periods=1).mean()

    out["exp_pm25_ratio_24h"] = ((pm25.clip(lower=0.0) + 1.0) / (roll_24h.clip(lower=0.0) + 1.0)).astype(
        float
    )

    # 3. Strictly causal exponentially weighted recency trend (span=12h, adjust=False)
    if city_col is not None:
        ewm_12h = pm25.groupby(city_col, sort=False).transform(
            lambda s: s.ewm(span=12, adjust=False, min_periods=1).mean()
        )
    else:
        ewm_12h = pm25.ewm(span=12, adjust=False, min_periods=1).mean()
    out["exp_pm25_ewm_12h"] = ewm_12h.astype(float)

    # 4. Horizon-damped short-term momentum
    out["exp_horizon_scaled_momentum"] = (
        out["exp_pm25_momentum_3h"] / max(1.0, float(horizon_h))
    ).astype(float)

    # 5. Atmospheric ventilation & thermal-inversion stagnation proxies (at issue time t)
    if "wind_speed_10m" in out.columns and "boundary_layer_height" in out.columns:
        wind = pd.to_numeric(out["wind_speed_10m"], errors="coerce").astype(float).clip(lower=0.0)
        blh = (
            pd.to_numeric(out["boundary_layer_height"], errors="coerce")
            .astype(float)
            .clip(lower=0.0)
        )
        out["exp_ventilation_index"] = (wind * blh).astype(float)
        out["exp_stagnation_flag"] = ((wind < 2.0) & (blh < 400.0)).astype(float)

    # 6. Hygroscopic aerosol growth interaction proxy (at issue time t)
    if "relative_humidity_2m" in out.columns:
        rh = pd.to_numeric(out["relative_humidity_2m"], errors="coerce").astype(float)
        out["exp_humidity_pm25_interaction"] = (
            rh * np.log1p(pm25.clip(lower=0.0))
        ).astype(float)

    return out


__all__ = [
    "EXPERIMENTAL_FEATURE_COLUMNS",
    "add_experimental_features",
]
