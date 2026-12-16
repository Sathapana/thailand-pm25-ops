"""Strictly causal cross-city regional PM2.5 features for multi-city pooled models.

Every feature computed at timestamp ``t`` for city ``c`` uses ONLY observations at
timestamps ``<= t`` and excludes city ``c`` from leave-one-city-out regional
aggregates. Time-lagged terms (``t - 6h``) use exact timestamp-indexed lookups so
missing hours never shift values across gaps.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

NORTH_BASIN_CITIES: tuple[str, ...] = ("chiang_mai", "chiang_rai", "nan")
_NORTH_BASIN_SET: frozenset[str] = frozenset(NORTH_BASIN_CITIES)

REGIONAL_FEATURE_COLUMNS: tuple[str, ...] = (
    "regional_pm25_mean_t",
    "regional_pm25_max_t",
    "pm25_diff_vs_regional_t",
    "north_basin_pm25_t",
    "north_basin_pm25_lag6",
    "regional_pm25_change_6h",
)


def add_causal_regional_features(pooled_df: pd.DataFrame) -> pd.DataFrame:
    """Attach strictly causal (``<= t``) cross-city regional PM2.5 features.

    Preserves the input row order, index, and existing columns. Handles empty or
    single-city DataFrames gracefully by filling all regional feature columns
    with ``NaN`` rather than raising.

    Columns added:
      - ``regional_pm25_mean_t``: leave-one-city-out mean ``pm2_5`` across other
        cities at exact timestamp ``t``.
      - ``regional_pm25_max_t``: leave-one-city-out max ``pm2_5`` across other
        cities at exact timestamp ``t``.
      - ``pm25_diff_vs_regional_t``: ``pm2_5(t) - regional_pm25_mean_t(t)``.
      - ``north_basin_pm25_t``: northern Thai basin (``chiang_mai``, ``chiang_rai``,
        ``nan``) mean ``pm2_5`` at exact timestamp ``t`` (excluding self when other
        northern basin cities are present).
      - ``north_basin_pm25_lag6``: ``north_basin_pm25_t`` at exact timestamp ``t - 6h``.
      - ``regional_pm25_change_6h``: ``regional_pm25_mean_t(t) - regional_pm25_mean_t(t - 6h)``.
    """
    out = pooled_df.copy()
    if out.empty:
        for col in REGIONAL_FEATURE_COLUMNS:
            out[col] = pd.Series(dtype="float64", index=out.index)
        return out

    if "city_id" not in out.columns:
        raise KeyError("pooled_df must contain a 'city_id' column.")
    ts_col = "timestamp_utc" if "timestamp_utc" in out.columns else "forecast_issue_time_utc"
    if ts_col not in out.columns:
        raise KeyError("pooled_df must contain 'timestamp_utc' or 'forecast_issue_time_utc'.")
    pm_col = "pm2_5" if "pm2_5" in out.columns else "pm2_5_current"
    if pm_col not in out.columns:
        raise KeyError("pooled_df must contain 'pm2_5' or 'pm2_5_current'.")

    ts = pd.to_datetime(out[ts_col], utc=True)
    cid = out["city_id"].astype(str).str.strip().str.lower()
    pm25 = pd.to_numeric(out[pm_col], errors="coerce").astype(float)

    if int(cid.nunique()) < 2:
        for col in REGIONAL_FEATURE_COLUMNS:
            out[col] = np.nan
        return out

    tmp = pd.DataFrame({"_ts": ts, "_cid": cid, "_pm25": pm25})
    pivot = tmp.pivot_table(
        index="_ts",
        columns="_cid",
        values="_pm25",
        aggfunc="mean",
        dropna=False,
    )
    if pivot.empty or len(pivot.columns) < 2:
        for col in REGIONAL_FEATURE_COLUMNS:
            out[col] = np.nan
        return out

    all_cities = list(pivot.columns)
    basin_cities = [c for c in all_cities if c in _NORTH_BASIN_SET]

    reg_mean_cols: dict[str, pd.Series] = {}
    reg_max_cols: dict[str, pd.Series] = {}
    nb_cols: dict[str, pd.Series] = {}

    for city in all_cities:
        other_cities = [c for c in all_cities if c != city]
        if other_cities:
            other_frame = pivot[other_cities]
            reg_mean_cols[city] = other_frame.mean(axis=1)
            reg_max_cols[city] = other_frame.max(axis=1)
        else:
            reg_mean_cols[city] = pd.Series(np.nan, index=pivot.index, dtype=float)
            reg_max_cols[city] = pd.Series(np.nan, index=pivot.index, dtype=float)

        other_basin = [c for c in basin_cities if c != city]
        nb_source = other_basin if other_basin else basin_cities
        if nb_source:
            nb_cols[city] = pivot[nb_source].mean(axis=1)
        else:
            nb_cols[city] = pd.Series(np.nan, index=pivot.index, dtype=float)

    reg_mean_wide = pd.DataFrame(reg_mean_cols, index=pivot.index)[all_cities]
    reg_max_wide = pd.DataFrame(reg_max_cols, index=pivot.index)[all_cities]
    nb_wide = pd.DataFrame(nb_cols, index=pivot.index)[all_cities]

    mi = pd.MultiIndex.from_product([pivot.index, all_cities])
    reg_mean_s = pd.Series(reg_mean_wide.to_numpy(dtype=float).ravel(), index=mi)
    reg_max_s = pd.Series(reg_max_wide.to_numpy(dtype=float).ravel(), index=mi)
    nb_s = pd.Series(nb_wide.to_numpy(dtype=float).ravel(), index=mi)

    keys_t = pd.MultiIndex.from_arrays([ts, cid])
    keys_lag6 = pd.MultiIndex.from_arrays([ts - pd.Timedelta(hours=6), cid])

    reg_mean_t = reg_mean_s.reindex(keys_t).to_numpy(dtype=float)
    reg_max_t = reg_max_s.reindex(keys_t).to_numpy(dtype=float)
    reg_mean_lag6 = reg_mean_s.reindex(keys_lag6).to_numpy(dtype=float)
    nb_t = nb_s.reindex(keys_t).to_numpy(dtype=float)
    nb_lag6 = nb_s.reindex(keys_lag6).to_numpy(dtype=float)

    out["regional_pm25_mean_t"] = reg_mean_t
    out["regional_pm25_max_t"] = reg_max_t
    out["pm25_diff_vs_regional_t"] = pm25.to_numpy(dtype=float) - reg_mean_t
    out["north_basin_pm25_t"] = nb_t
    out["north_basin_pm25_lag6"] = nb_lag6
    out["regional_pm25_change_6h"] = reg_mean_t - reg_mean_lag6
    return out


__all__ = [
    "NORTH_BASIN_CITIES",
    "REGIONAL_FEATURE_COLUMNS",
    "add_causal_regional_features",
]
