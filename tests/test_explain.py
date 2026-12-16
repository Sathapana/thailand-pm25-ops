"""Forecast explanations: exact additive contributions for every servable model."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from pm25_ops.features.pipeline import (
    TARGET_COL,
    build_features,
    get_feature_columns,
    select_trainable_rows,
)
from pm25_ops.modeling.explain import (
    back_trajectory_origin,
    explain_fallback,
    explain_registry_model,
    feature_group,
    group_contributions,
)
from pm25_ops.modeling.hub_registry import (
    ChampionResult,
    RegistryModel,
    export_champion,
    train_champion,
)
from pm25_ops.modeling.train import LightGBMForecaster, generate_synthetic_bangkok_data
from pm25_ops.scoring.hourly_job import _fallback_blend


@pytest.fixture(scope="module")
def raw() -> pd.DataFrame:
    return generate_synthetic_bangkok_data(n_hours=24 * 30, city_id="bangkok")


@pytest.fixture(scope="module")
def feats(raw: pd.DataFrame) -> pd.DataFrame:
    return select_trainable_rows(build_features(raw, horizon_h=6, include_target=True))


@pytest.fixture(scope="module")
def meta(raw: pd.DataFrame) -> dict:
    return train_champion(raw, city_id="bangkok", horizon_h=6, n_splits=3).metadata


def _assert_exact(model: RegistryModel, df: pd.DataFrame) -> pd.DataFrame:
    expl = explain_registry_model(model, df)
    per_row = expl.groupby("row").agg(base=("base_value", "first"), contrib=("contribution", "sum"), y=("y_pred", "first"))
    np.testing.assert_allclose(per_row["base"] + per_row["contrib"], model.predict(df), rtol=1e-9, atol=1e-7)
    np.testing.assert_allclose(per_row["y"], model.predict(df), rtol=1e-9, atol=1e-7)
    assert len(per_row) == len(df)
    return expl


def test_ridge_contributions_sum_to_prediction_and_flag_imputed(meta: dict, feats: pd.DataFrame, tmp_path: Path) -> None:
    from pm25_ops.modeling.baselines import RidgeBaseline

    cols = get_feature_columns(feats, include_cams=True)
    ridge = RidgeBaseline(alpha=10.0, feature_cols=cols).fit(feats, feats[TARGET_COL])
    model = RegistryModel.load(export_champion(ChampionResult("bangkok", 6, "ridge", ridge, cols, dict(meta, champion="ridge")), tmp_path))

    probe = feats.head(40).copy()
    probe.iloc[::5, probe.columns.get_indexer(["pm2_5_current"])] = np.nan
    expl = _assert_exact(model, probe)
    cur = expl[expl["feature"] == "pm2_5_current"]
    assert cur["imputed"].tolist()[::5] == [True] * 8
    assert set(expl["group"]) <= {"recent_pm", "cams", "weather", "fires", "composition", "time", "other"}
    # Base value is the intercept: the forecast under average training conditions.
    assert expl["base_value"].iloc[0] == pytest.approx(model.metadata["ridge"]["intercept"])


def test_lightgbm_residual_contributions_include_cams_anchor(meta: dict, feats: pd.DataFrame, tmp_path: Path) -> None:
    cols = get_feature_columns(feats, include_cams=True)
    lgbm = LightGBMForecaster(mode="cams_residual", feature_cols=cols).fit(feats, feats[TARGET_COL])
    model = RegistryModel.load(
        export_champion(ChampionResult("bangkok", 6, "lgbm_cams_residual", lgbm, cols, dict(meta, champion="lgbm_cams_residual")), tmp_path)
    )
    expl = _assert_exact(model, feats.head(30))
    anchor = expl[expl["feature"] == "cams_anchor"]
    np.testing.assert_allclose(anchor["contribution"], feats.head(30)["cams_pm2_5_forecast"])
    assert set(anchor["group"]) == {"cams"}


def test_column_model_explains_itself(meta: dict, feats: pd.DataFrame, tmp_path: Path) -> None:
    from pm25_ops.modeling.baselines import PersistenceBaseline

    m = dict(meta, champion="persistence", conformal={"q80": 2.0, "q90": 3.0, "n_calib": 10})
    model = RegistryModel.load(export_champion(ChampionResult("bangkok", 6, "persistence", PersistenceBaseline(), [], m), tmp_path))
    expl = _assert_exact(model, feats.head(5))
    assert expl["feature"].unique().tolist() == ["pm2_5_current"]
    assert (expl["base_value"] == 0).all()


def test_clip_at_zero_keeps_the_sum_exact() -> None:
    from pm25_ops.modeling.explain import _long_frame

    out = _long_frame(["a"], np.array([[1.0]]), np.array([[-9.0]]), np.array([4.0]))
    assert out["y_pred"].iloc[0] == 0.0
    assert out["contribution"].sum() + out["base_value"].iloc[0] == pytest.approx(0.0)
    assert "clip_at_zero" in set(out["feature"])


@pytest.mark.parametrize("horizon", [6, 24])
def test_fallback_explanation_matches_blend_with_and_without_cams(feats: pd.DataFrame, horizon: int) -> None:
    probe = feats.head(20).copy()
    probe.loc[probe.index[:5], "cams_pm2_5_forecast"] = np.nan
    expl = explain_fallback(probe, horizon)
    per_row = expl.groupby("row")["contribution"].sum().to_numpy()
    np.testing.assert_allclose(per_row, _fallback_blend(probe, horizon).to_numpy(), rtol=1e-9, atol=1e-9)
    no_cams = expl[(expl["row"] < 5) & (expl["feature"] == "cams_pm2_5_forecast")]
    assert (no_cams["contribution"] == 0).all()


def test_feature_groups_cover_every_model_input(feats: pd.DataFrame) -> None:
    from pm25_ops.features.regional import REGIONAL_FEATURE_COLUMNS

    cols = get_feature_columns(feats, include_cams=True)
    assert all(feature_group(c) != "other" for c in cols), [c for c in cols if feature_group(c) == "other"]
    assert feature_group("fire_upwind_count_200km_24h") == "fires"
    assert feature_group("traj_dx_km_24h") == "fires"
    assert feature_group("cams_no2_current") == "composition"
    assert feature_group("is_rush_hour_target") == "time"
    assert feature_group("boundary_layer_height") == "weather"
    for col in REGIONAL_FEATURE_COLUMNS:
        assert feature_group(col) == "recent_pm"


def test_group_contributions_sorted_by_effect() -> None:
    expl = pd.DataFrame(
        {"group": ["cams", "weather", "cams", "time"], "contribution": [3.0, -8.0, 2.0, 0.5]}
    )
    out = group_contributions(expl)
    assert out["group"].tolist() == ["weather", "cams", "time"]
    assert out["contribution"].tolist() == [-8.0, 5.0, 0.5]


def test_back_trajectory_origin_compass() -> None:
    ne = back_trajectory_origin(300.0, 300.0)
    assert ne["compass"] == "NE" and ne["distance_km"] == pytest.approx(424.26, abs=0.01)
    assert back_trajectory_origin(0.0, -100.0)["compass"] == "S"
    assert back_trajectory_origin(float("nan"), 1.0) is None


def test_hourly_job_writes_exact_explanations_and_station_readings(tmp_path: Path) -> None:
    """Synthetic run: every newest forecast is explained, and the parts add up to it."""
    from pm25_ops.scoring.hourly_job import run_hourly_job

    ledger = tmp_path / "ledgers"
    run_hourly_job(
        cities=["bangkok", "chiang_mai"],
        horizons=[6, 24],
        duckdb_path=tmp_path / "db.duckdb",
        ledger_dir=ledger,
        synthetic_smoke=True,
    )
    expl = pd.read_parquet(ledger / "explanations.parquet")
    preds = pd.read_parquet(ledger / "predictions.parquet")
    assert set(zip(expl["city_id"], expl["horizon_h"], strict=True)) == {
        ("bangkok", 6), ("bangkok", 24), ("chiang_mai", 6), ("chiang_mai", 24)
    }
    for (city, h), g in expl.groupby(["city_id", "horizon_h"]):
        used = g[g["in_model"]]
        total = used["base_value"].iloc[0] + used["contribution"].sum()
        assert total == pytest.approx(used["y_pred"].iloc[0], abs=1e-6)
        issued = preds[(preds["city_id"] == city) & (preds["horizon_h"] == h)]
        newest = issued[issued["forecast_issue_time_utc"] == issued["forecast_issue_time_utc"].max()]
        assert used["y_pred"].iloc[0] == pytest.approx(float(newest["y_pred"].iloc[0]), abs=1e-6)
        assert (g.loc[~g["in_model"], "contribution"] == 0).all()
    readings = pd.read_parquet(ledger / "station_readings.parquet")
    assert {"station_id", "station_name", "pm2_5", "timestamp_utc"} <= set(readings.columns)


def test_causal_regional_features_strict_causality_gaps_and_edge_cases() -> None:
    from pm25_ops.features.regional import (
        NORTH_BASIN_CITIES,
        REGIONAL_FEATURE_COLUMNS,
        add_causal_regional_features,
    )

    assert NORTH_BASIN_CITIES == ("chiang_mai", "chiang_rai", "nan")

    # Empty DataFrame -> regional columns added with float64 dtype, no crash
    empty = add_causal_regional_features(pd.DataFrame(columns=["city_id", "timestamp_utc", "pm2_5"]))
    assert empty.empty
    assert set(REGIONAL_FEATURE_COLUMNS) <= set(empty.columns)

    # Single-city DataFrame -> all regional columns filled with NaN
    ts_single = pd.date_range("2026-01-01T00:00Z", periods=10, freq="h")
    single = pd.DataFrame({"city_id": "chiang_mai", "timestamp_utc": ts_single, "pm2_5": np.arange(10.0)})
    single_out = add_causal_regional_features(single)
    assert len(single_out) == len(single)
    for col in REGIONAL_FEATURE_COLUMNS:
        assert single_out[col].isna().all(), col

    # Multi-city with a timestamp gap (skip 03:00 and 04:00, include 00:00, 06:00, 07:00, 12:00)
    # 07:00 has no 01:00 -> lag6 must be NaN (never row-shifted!)
    # 06:00 has exact 00:00 -> lag6 is defined!
    t0 = pd.Timestamp("2026-02-01T00:00Z")
    hours = [0, 6, 7, 12]
    rows = []
    vals_by_hour = {
        0: {"bangkok": 20.0, "chiang_mai": 50.0, "chiang_rai": 70.0},
        6: {"bangkok": 30.0, "chiang_mai": 80.0, "chiang_rai": 100.0},
        7: {"bangkok": 35.0, "chiang_mai": 85.0, "chiang_rai": 95.0},
        12: {"bangkok": 40.0, "chiang_mai": 90.0, "chiang_rai": 110.0},
    }
    for h in hours:
        for cid, val in vals_by_hour[h].items():
            rows.append({"city_id": cid, "timestamp_utc": t0 + pd.Timedelta(hours=h), "pm2_5": val})
    # Deliberately unsorted row order + custom index to verify preservation
    df = pd.DataFrame(rows).iloc[::-1].copy()
    df.index = pd.Index([100 + i for i in range(len(df))])

    out = add_causal_regional_features(df)
    assert out.index.tolist() == df.index.tolist()
    assert out["city_id"].tolist() == df["city_id"].tolist()

    # Check bangkok at t = +6h: other cities are chiang_mai=80, chiang_rai=100 -> mean=90, max=100
    bkk_h6 = out[(out["city_id"] == "bangkok") & (out["timestamp_utc"] == t0 + pd.Timedelta(hours=6))].iloc[0]
    assert bkk_h6["regional_pm25_mean_t"] == pytest.approx(90.0)
    assert bkk_h6["regional_pm25_max_t"] == pytest.approx(100.0)
    assert bkk_h6["pm25_diff_vs_regional_t"] == pytest.approx(30.0 - 90.0)
    assert bkk_h6["north_basin_pm25_t"] == pytest.approx(90.0)
    assert bkk_h6["north_basin_pm25_lag6"] == pytest.approx(60.0)  # (50 + 70) / 2 at t=0
    assert bkk_h6["regional_pm25_change_6h"] == pytest.approx(90.0 - 60.0)

    # Check chiang_mai at t = +6h: leave-one-city-out north_basin uses chiang_rai=100 only!
    cm_h6 = out[(out["city_id"] == "chiang_mai") & (out["timestamp_utc"] == t0 + pd.Timedelta(hours=6))].iloc[0]
    assert cm_h6["regional_pm25_mean_t"] == pytest.approx((30.0 + 100.0) / 2.0)
    assert cm_h6["north_basin_pm25_t"] == pytest.approx(100.0)
    assert cm_h6["north_basin_pm25_lag6"] == pytest.approx(70.0)

    # Check t = +7h: t - 6h = +1h does not exist -> lag6 & change_6h must be NaN
    bkk_h7 = out[(out["city_id"] == "bangkok") & (out["timestamp_utc"] == t0 + pd.Timedelta(hours=7))].iloc[0]
    assert np.isnan(bkk_h7["north_basin_pm25_lag6"])
    assert np.isnan(bkk_h7["regional_pm25_change_6h"])

    # Strict causality: mutating t=+12h cannot alter any feature at t <= +7h
    mutated = df.copy()
    mutated.loc[mutated["timestamp_utc"] == t0 + pd.Timedelta(hours=12), "pm2_5"] = 9999.0
    out_mut = add_causal_regional_features(mutated)
    early_mask = out["timestamp_utc"] <= t0 + pd.Timedelta(hours=7)
    pd.testing.assert_frame_equal(
        out.loc[early_mask, list(REGIONAL_FEATURE_COLUMNS)],
        out_mut.loc[early_mask, list(REGIONAL_FEATURE_COLUMNS)],
    )


def test_ridge_lgbm_hybrid_exact_additivity_and_zero_imputer_warnings(
    feats: pd.DataFrame, tmp_path: Path
) -> None:
    import warnings

    import lightgbm as lgb

    from pm25_ops.modeling.hybrid import RidgeLGBMHybridForecaster

    cols = get_feature_columns(feats, include_cams=True)
    # Add an all-NaN column to verify kept_feature_cols_ drops it with zero sklearn warnings
    train_df = feats.copy()
    train_df["regional_pm25_mean_t"] = np.nan
    all_cols = [*cols, "regional_pm25_mean_t"]

    # Add a clear nonlinear residual signal so shrinkage weight > 0 is selected
    rng = np.random.default_rng(7)
    y_nl = train_df[TARGET_COL].to_numpy(dtype=float) + np.where(
        train_df["pm2_5_current"].to_numpy(dtype=float) > train_df["pm2_5_current"].median(),
        12.0,
        -6.0,
    ) + rng.normal(0.0, 0.2, len(train_df))
    y_nl = np.clip(y_nl, 1.0, None)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", UserWarning)
        hybrid = RidgeLGBMHybridForecaster(
            ridge_alpha=10.0,
            lgbm_params={"n_estimators": 60, "min_child_samples": 10},
            val_fraction=0.2,
            feature_cols=all_cols,
        ).fit(train_df, y_nl)

    imputer_warnings = [w for w in caught if "Skipping features without any observed values" in str(w.message)]
    assert not imputer_warnings, f"Unexpected imputer warnings: {imputer_warnings}"
    assert "regional_pm25_mean_t" not in hybrid.kept_feature_cols_
    assert hybrid.ridge_model_ is not None
    assert hybrid.shrinkage_weight_ > 0.0
    assert hybrid.residual_model_ is not None
    assert hybrid.best_iteration_ is not None and hybrid.best_iteration_ >= 1

    # Export manually into RegistryModel format to test explain_registry_model for ridge_lgbm_hybrid
    pipe = hybrid.ridge_model_.pipeline
    imputer = pipe.named_steps["imputer"]
    scaler = pipe.named_steps["scaler"]
    ridge = pipe.named_steps["ridge"]
    booster_path = tmp_path / "model.lgb.txt"
    hybrid.residual_model_.booster_.save_model(str(booster_path))
    booster = lgb.Booster(model_file=str(booster_path))

    hybrid_meta = {
        "schema_version": 1,
        "champion": "pooled_ridge_lgbm_hybrid",
        "model_kind": "ridge_lgbm_hybrid",
        "feature_columns": list(all_cols),
        "ridge": {
            "columns": list(hybrid.kept_feature_cols_),
            "medians": np.asarray(imputer.statistics_, dtype=float).tolist(),
            "mean": np.asarray(scaler.mean_, dtype=float).tolist(),
            "scale": np.asarray(scaler.scale_, dtype=float).tolist(),
            "coef": np.asarray(ridge.coef_, dtype=float).tolist(),
            "intercept": float(ridge.intercept_),
        },
        "hybrid": {
            "shrinkage_weight": float(hybrid.shrinkage_weight_),
            "has_residual_booster": True,
        },
    }
    reg_model = RegistryModel(hybrid_meta, booster=booster)

    probe = train_df.tail(25).copy()
    probe.iloc[::5, probe.columns.get_indexer(["pm2_5_current"])] = np.nan
    expected_pred = hybrid.predict(probe)

    expl = explain_registry_model(reg_model, probe)
    per_row = expl.groupby("row").agg(
        base=("base_value", "first"),
        contrib=("contribution", "sum"),
        y=("y_pred", "first"),
    )
    np.testing.assert_allclose(per_row["base"] + per_row["contrib"], expected_pred, rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(per_row["y"], expected_pred, rtol=1e-6, atol=1e-6)
    cur = expl[expl["feature"] == "pm2_5_current"]
    assert cur["imputed"].tolist()[::5] == [True] * 5

    # Also test w == 0 / no residual booster fallback path
    zero_meta = {
        **hybrid_meta,
        "hybrid": {"shrinkage_weight": 0.0, "has_residual_booster": False},
    }
    zero_reg = RegistryModel(zero_meta, booster=None)
    expl_zero = explain_registry_model(zero_reg, probe)
    per_row_zero = expl_zero.groupby("row").agg(
        base=("base_value", "first"),
        contrib=("contribution", "sum"),
        y=("y_pred", "first"),
    )
    ridge_expected = hybrid.ridge_model_.predict(probe[hybrid.kept_feature_cols_])
    np.testing.assert_allclose(per_row_zero["base"] + per_row_zero["contrib"], ridge_expected, rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(per_row_zero["y"], ridge_expected, rtol=1e-6, atol=1e-6)
    assert expl_zero["base_value"].iloc[0] == pytest.approx(float(ridge.intercept_))
