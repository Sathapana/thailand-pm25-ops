"""Point-in-time feature leakage and expanding-window split boundary tests."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from pm25_ops.features.pipeline import (
    CAMS_RESIDUAL_COL,
    TARGET_COL,
    add_thai_holiday_flag,
    build_features,
    compute_wind_uv,
    get_feature_columns,
)
from pm25_ops.modeling.train import (
    expanding_window_splits,
    generate_synthetic_bangkok_data,
)


@pytest.mark.parametrize("horizon_h", [6, 24])
def test_mutating_future_rows_never_changes_features_at_or_before_t(horizon_h: int) -> None:
    """Mutating any row strictly after timestamp t must not alter any feature at <= t."""
    df_orig = generate_synthetic_bangkok_data(n_hours=24 * 20, seed=7)
    cutoff_idx = 24 * 12
    cutoff_ts = df_orig.loc[cutoff_idx, "timestamp_utc"]

    df_mut = df_orig.copy()
    future_mask = df_mut["timestamp_utc"] > cutoff_ts
    numeric_cols = [
        "pm2_5",
        "pm10",
        "temperature_2m",
        "relative_humidity_2m",
        "precipitation",
        "wind_speed_10m",
        "wind_direction_10m",
        "boundary_layer_height",
        "surface_pressure",
        "cams_pm2_5_forecast",
    ]
    for col in numeric_cols:
        df_mut.loc[future_mask, col] = df_mut.loc[future_mask, col] * 99.0 + 500.0

    feat_orig = build_features(df_orig, horizon_h=horizon_h, include_target=True)
    feat_mut = build_features(df_mut, horizon_h=horizon_h, include_target=True)

    feature_cols = get_feature_columns(feat_orig, include_cams=True) + [
        "pm2_5_seasonal_naive_24h"
    ]
    past_orig = feat_orig.loc[
        feat_orig["forecast_issue_time_utc"] <= cutoff_ts, feature_cols
    ].reset_index(drop=True)
    past_mut = feat_mut.loc[
        feat_mut["forecast_issue_time_utc"] <= cutoff_ts, feature_cols
    ].reset_index(drop=True)

    pd.testing.assert_frame_equal(past_orig, past_mut, check_exact=True)


def test_targets_never_appear_in_feature_columns() -> None:
    df = generate_synthetic_bangkok_data(n_hours=24 * 10, seed=11)
    feat_df = build_features(df, horizon_h=6, include_target=True)
    feature_cols = set(get_feature_columns(feat_df, include_cams=True))
    assert TARGET_COL not in feature_cols
    assert CAMS_RESIDUAL_COL not in feature_cols


@pytest.mark.parametrize("horizon_h", [6, 24])
def test_expanding_window_splits_strict_non_overlap_and_purge_gap(horizon_h: int) -> None:
    """Expanding-window folds must never overlap and must purge at least horizon_h hours."""
    df = generate_synthetic_bangkok_data(n_hours=24 * 30, seed=19)
    feat_df = build_features(df, horizon_h=horizon_h, include_target=True)
    feat_df = feat_df.dropna(subset=[TARGET_COL]).reset_index(drop=True)

    folds = list(expanding_window_splits(feat_df, n_splits=3, gap_hours=horizon_h))
    assert len(folds) == 3

    prev_train_len = 0
    for fold in folds:
        assert set(fold.train_idx).isdisjoint(set(fold.val_idx))
        assert len(fold.train_idx) > prev_train_len
        prev_train_len = len(fold.train_idx)

        train_df = feat_df.iloc[fold.train_idx]
        val_df = feat_df.iloc[fold.val_idx]

        # Strict temporal order AND purge gap: no training target overlaps any val issue time
        assert train_df["forecast_issue_time_utc"].max() < val_df["forecast_issue_time_utc"].min()
        assert train_df["target_time_utc"].max() < val_df["forecast_issue_time_utc"].min()


def test_multi_city_lags_do_not_bleed_across_cities() -> None:
    bkk = generate_synthetic_bangkok_data(n_hours=72, seed=1, city_id="bangkok")
    cnx = generate_synthetic_bangkok_data(n_hours=72, seed=2, city_id="chiang_mai")
    cnx["pm2_5"] = cnx["pm2_5"] + 100.0
    combined = pd.concat([bkk, cnx], ignore_index=True)

    feat = build_features(combined, horizon_h=6, include_target=False)
    cnx_first = feat.loc[feat["city_id"] == "chiang_mai"].iloc[0]
    assert np.isnan(cnx_first["pm2_5_lag_1h"])
    assert np.isnan(cnx_first["pm2_5_lag_24h"])


def test_wind_uv_and_thai_holiday_flag_offline() -> None:
    # North wind (0 deg) blows southward -> u=0, v=-speed
    # East wind (90 deg) blows westward -> u=-speed, v=0
    u, v = compute_wind_uv(pd.Series([10.0, 5.0]), pd.Series([0.0, 90.0]))
    np.testing.assert_allclose(u.to_numpy(), [0.0, -5.0], atol=1e-9)
    np.testing.assert_allclose(v.to_numpy(), [-10.0, 0.0], atol=1e-9)

    # 2025-01-01 (New Year), 2025-04-13 (Songkran), 2025-02-12 (regular workday)
    ts = pd.Series(
        [
            pd.Timestamp("2025-01-01T03:00:00Z"),
            pd.Timestamp("2025-04-13T05:00:00Z"),
            pd.Timestamp("2025-02-11T05:00:00Z"),
        ]
    )
    flags = add_thai_holiday_flag(ts).tolist()
    assert flags[0] == 1
    assert flags[1] == 1
    assert flags[2] == 0
