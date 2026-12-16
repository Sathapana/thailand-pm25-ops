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
    interpolate_short_gaps,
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


def test_interpolate_short_gaps_is_strictly_causal_forward_fill() -> None:
    """Gap-filling must use causal forward-fill so future values never leak backward."""
    s1 = pd.Series([10.0, np.nan, np.nan, 100.0, np.nan, np.nan, np.nan, np.nan, 200.0])
    s2 = s1.copy()
    s2.iloc[3] = 9999.0  # mutate value immediately after 2h gap
    s2.iloc[8] = 8888.0  # mutate value after 4h gap

    f1 = interpolate_short_gaps(s1, max_gap_hours=3)
    f2 = interpolate_short_gaps(s2, max_gap_hours=3)

    # First 2h gap filled causally from index 0 (10.0), unaffected by index 3
    assert f1.iloc[1] == pytest.approx(10.0)
    assert f1.iloc[2] == pytest.approx(10.0)
    assert f2.iloc[1] == pytest.approx(10.0)
    assert f2.iloc[2] == pytest.approx(10.0)
    # 4h gap: first 3 hours filled causally from index 3, 4th hour stays NaN
    assert f1.iloc[4:7].tolist() == [100.0, 100.0, 100.0]
    assert np.isnan(f1.iloc[7])


def test_build_features_reindexes_hourly_gaps_so_shifts_equal_true_hours() -> None:
    """Missing timestamp rows must not compress .shift(k) across hour gaps."""
    df = generate_synthetic_bangkok_data(n_hours=48, seed=13)
    # Drop hours 10..14 (a 5-hour gap in the timestamp index)
    gapped = df.drop(index=range(10, 15)).reset_index(drop=True)
    feat = build_features(gapped, horizon_h=6, include_target=True)

    # Original row count is preserved
    assert len(feat) == len(gapped)

    row_15 = feat.loc[feat["forecast_issue_time_utc"] == df.loc[15, "timestamp_utc"]].iloc[0]
    # 1h lag at hour 15 must be NaN (hour 14 is missing), NOT hour 9!
    assert np.isnan(row_15["pm2_5_lag_1h"])
    assert np.isnan(row_15["pm2_5_lag_3h"])
    # 6h lag at hour 15 MUST be hour 9 (true 6-hour offset)
    assert row_15["pm2_5_lag_6h"] == pytest.approx(df.loc[9, "pm2_5"])

    # Target at hour 9 (9 + 6 = 15) must equal hour 15; target at hour 8 (8 + 6 = 14) must be NaN
    row_9 = feat.loc[feat["forecast_issue_time_utc"] == df.loc[9, "timestamp_utc"]].iloc[0]
    row_8 = feat.loc[feat["forecast_issue_time_utc"] == df.loc[8, "timestamp_utc"]].iloc[0]
    assert row_9[TARGET_COL] == pytest.approx(df.loc[15, "pm2_5"])
    assert np.isnan(row_8[TARGET_COL])


def test_seasonal_month_features_gated_on_short_histories() -> None:
    """Short histories (< 300 days) zero out month_bkk_sin/cos to avoid seasonal extrapolation."""
    short_df = generate_synthetic_bangkok_data(n_hours=24 * 60, seed=3)
    short_feat = build_features(short_df, horizon_h=6, include_target=False)
    cols = get_feature_columns(short_feat)
    assert "month_bkk_sin" in cols
    assert "month_bkk_cos" in cols
    assert (short_feat["month_bkk_sin"] == 0.0).all()
    assert (short_feat["month_bkk_cos"] == 0.0).all()

    # Long history (>= 300 days) enables cyclical month encoding
    long_ts = pd.date_range("2025-01-01T00:00:00Z", periods=24 * 320, freq="h", tz="UTC")
    long_df = pd.DataFrame(
        {
            "city_id": "bangkok",
            "timestamp_utc": long_ts,
            "pm2_5": np.full(len(long_ts), 25.0),
        }
    )
    long_feat = build_features(long_df, horizon_h=6, include_target=False)
    assert (long_feat["month_bkk_sin"].abs() > 0.0).any()
    assert (long_feat["month_bkk_cos"].abs() > 0.0).any()


def test_causal_regional_features_no_future_or_self_leakage() -> None:
    """Perturbing future PM2.5 (> T) or self PM2.5 must never leak into regional aggregates."""
    from pm25_ops.features.regional import (
        REGIONAL_FEATURE_COLUMNS,
        add_causal_regional_features,
    )

    cities = ("bangkok", "chiang_mai", "chiang_rai", "nan")
    frames = [
        generate_synthetic_bangkok_data(n_hours=96, seed=10 + idx, city_id=cid)[
            ["city_id", "timestamp_utc", "pm2_5"]
        ]
        for idx, cid in enumerate(cities)
    ]
    pooled = pd.concat(frames, ignore_index=True)
    timestamps = sorted(pooled["timestamp_utc"].unique())
    cutoff_ts = timestamps[48]

    # 1. Strict causality: mutating pm2_5 at t > T across all cities cannot alter t <= T
    mutated_future = pooled.copy()
    mutated_future.loc[mutated_future["timestamp_utc"] > cutoff_ts, "pm2_5"] = (
        mutated_future.loc[mutated_future["timestamp_utc"] > cutoff_ts, "pm2_5"] * 50.0 + 999.0
    )

    orig_out = add_causal_regional_features(pooled)
    future_out = add_causal_regional_features(mutated_future)

    past_mask = orig_out["timestamp_utc"] <= cutoff_ts
    pd.testing.assert_frame_equal(
        orig_out.loc[past_mask, list(REGIONAL_FEATURE_COLUMNS)].reset_index(drop=True),
        future_out.loc[past_mask, list(REGIONAL_FEATURE_COLUMNS)].reset_index(drop=True),
        check_exact=True,
    )

    # 2. Strict leave-one-city-out: perturbing chiang_mai's own pm2_5 must NOT change its
    #    other-city regional aggregates (mean, max, north_basin, lag6, change_6h)
    mutated_self = pooled.copy()
    self_mask = (mutated_self["city_id"] == "chiang_mai") & (
        mutated_self["timestamp_utc"] == cutoff_ts
    )
    mutated_self.loc[self_mask, "pm2_5"] = mutated_self.loc[self_mask, "pm2_5"] + 500.0
    self_out = add_causal_regional_features(mutated_self)

    cm_orig = orig_out[
        (orig_out["city_id"] == "chiang_mai") & (orig_out["timestamp_utc"] == cutoff_ts)
    ].iloc[0]
    cm_mut = self_out[
        (self_out["city_id"] == "chiang_mai") & (self_out["timestamp_utc"] == cutoff_ts)
    ].iloc[0]

    other_only_cols = (
        "regional_pm25_mean_t",
        "regional_pm25_max_t",
        "north_basin_pm25_t",
        "north_basin_pm25_lag6",
        "regional_pm25_change_6h",
    )
    for col in other_only_cols:
        assert cm_mut[col] == pytest.approx(cm_orig[col], abs=1e-12), col
    assert cm_mut["pm25_diff_vs_regional_t"] == pytest.approx(
        cm_orig["pm25_diff_vs_regional_t"] + 500.0, abs=1e-12
    )

    # Meanwhile, another city at cutoff_ts MUST see chiang_mai's perturbation in its regional mean
    bkk_orig = orig_out[
        (orig_out["city_id"] == "bangkok") & (orig_out["timestamp_utc"] == cutoff_ts)
    ].iloc[0]
    bkk_mut = self_out[
        (self_out["city_id"] == "bangkok") & (self_out["timestamp_utc"] == cutoff_ts)
    ].iloc[0]
    assert bkk_mut["regional_pm25_mean_t"] > bkk_orig["regional_pm25_mean_t"] + 100.0
