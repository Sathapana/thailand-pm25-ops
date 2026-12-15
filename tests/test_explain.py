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
    cols = get_feature_columns(feats, include_cams=True)
    assert all(feature_group(c) != "other" for c in cols), [c for c in cols if feature_group(c) == "other"]
    assert feature_group("fire_upwind_count_200km_24h") == "fires"
    assert feature_group("traj_dx_km_24h") == "fires"
    assert feature_group("cams_no2_current") == "composition"
    assert feature_group("is_rush_hour_target") == "time"
    assert feature_group("boundary_layer_height") == "weather"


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
