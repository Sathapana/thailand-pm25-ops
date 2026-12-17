"""Offline tests for the Round-4 improvement study (``research_lab/src_exp/improve.py``)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from research_lab.src_exp import drive_sync
from research_lab.src_exp.drive_sync import setup_workspace
from research_lab.src_exp.improve import (
    ENSEMBLE_ARMS,
    IMPROVE_DETAIL_COLUMNS,
    IMPROVE_SUMMARY_COLUMNS,
    WeightedPooledRidge,
    _FoldOOF,
    combine_history,
    fit_convex_weights,
    is_level_column,
    recency_weights,
    run_improvement_study,
    summarize_improvement,
)

from pm25_ops.modeling.train import generate_synthetic_bangkok_data


def test_is_level_column() -> None:
    assert is_level_column("pm2_5_current")
    assert is_level_column("pm2_5_lag_24h")
    assert is_level_column("regional_pm25_mean_t")
    assert is_level_column("cams_pm2_5_forecast")
    assert not is_level_column("pm2_5_roll_std_24h")
    assert not is_level_column("station_cams_bias_current")
    assert not is_level_column("pm25_diff_vs_regional_t")
    assert not is_level_column("regional_pm25_change_6h")
    assert not is_level_column("wind_speed_10m")


def test_recency_weights_half_life_and_target_city() -> None:
    ts = pd.Series(pd.date_range("2026-10-01", periods=3, freq="7D", tz="UTC"))
    w = recency_weights(ts, half_life_days=7.0)
    np.testing.assert_allclose(w / w[-1], [0.25, 0.5, 1.0])
    assert w.mean() == pytest.approx(1.0)

    cities = pd.Series(["bangkok", "nan", "nan"])
    w2 = recency_weights(
        ts, half_life_days=None, city_ids=cities, target_city="bangkok", target_city_weight=3.0
    )
    np.testing.assert_allclose(w2 / w2[1], [3.0, 1.0, 1.0])
    assert w2.mean() == pytest.approx(1.0)


def test_fit_convex_weights_recovers_mixture_and_falls_back() -> None:
    rng = np.random.default_rng(0)
    a = rng.normal(30, 8, 400)
    b = rng.normal(30, 8, 400)
    y = 0.7 * a + 0.3 * b
    w = fit_convex_weights(np.column_stack([a, b]), y, shrinkage=0.0)
    np.testing.assert_allclose(w, [0.7, 0.3], atol=1e-6)

    shrunk = fit_convex_weights(np.column_stack([a, b]), y, shrinkage=0.5)
    np.testing.assert_allclose(shrunk, [0.6, 0.4], atol=1e-6)
    assert shrunk.sum() == pytest.approx(1.0)

    # Too little history -> uniform weights
    np.testing.assert_allclose(fit_convex_weights(np.ones((3, 2)), np.ones(3)), [0.5, 0.5])


def test_combine_history_ignores_targets_not_yet_observed() -> None:
    """Rows of earlier folds whose target lands after the new fold starts must be ignored.

    Candidate ``a`` is perfect on rows already observed but wildly wrong on the
    late-target rows; a leaky combiner would pick ``b`` instead of ``a``.
    """
    base = pd.Timestamp("2026-11-01", tz="UTC")

    def hours(start: int, n: int) -> np.ndarray:
        offsets = pd.to_timedelta(np.arange(start, start + n), "h")
        return (base + offsets).tz_convert(None).to_numpy()

    y0 = np.full(20, 30.0)
    fold0 = _FoldOOF(0, y0, None, hours(0, 20), base, {"a": y0 + 9.0, "b": y0 + 10.0})

    y1 = np.full(20, 30.0)
    pred_a1 = y1.copy()
    pred_a1[-6:] += 500.0  # late-target rows: target_time >= fold-2 start
    fold1 = _FoldOOF(
        1, y1, None, hours(20, 20), base + pd.Timedelta(hours=20), {"a": pred_a1, "b": y1 + 2.0}
    )

    y2 = np.full(10, 30.0)
    fold2 = _FoldOOF(
        2, y2, None, hours(40, 10), base + pd.Timedelta(hours=34), {"a": y2 + 1.0, "b": y2 + 5.0}
    )

    preds, weights = combine_history(
        [fold0, fold1, fold2], warmup_folds=2, candidates=["a", "b"], top_k=2, shrinkage=0.0
    )
    np.testing.assert_allclose(preds["online_select"][0], fold2.preds["a"])
    assert {row["fold_id"] for row in weights} == {2}
    assert sum(row["weight"] for row in weights) == pytest.approx(1.0)


def test_weighted_pooled_ridge_log_mode_drops_empty_columns() -> None:
    rng = np.random.default_rng(1)
    n = 300
    lvl = rng.gamma(4.0, 6.0, n)
    X = pd.DataFrame(
        {
            "forecast_issue_time_utc": pd.date_range("2026-10-01", periods=n, freq="h", tz="UTC"),
            "city_id": np.where(np.arange(n) % 2 == 0, "bangkok", "hat_yai"),
            "pm2_5_current": lvl,
            "wind_speed_10m": rng.normal(10, 3, n),
            "fire_count_100km_24h": np.nan,
        }
    )
    y = lvl * 1.05 + rng.normal(0, 1, n)
    model = WeightedPooledRidge(
        feature_cols=["pm2_5_current", "wind_speed_10m", "fire_count_100km_24h"],
        log_target=True,
        half_life_days=7.0,
        target_city="hat_yai",
        target_city_weight=2.0,
    ).fit(X, y)
    assert model.kept_feature_cols_ == ["pm2_5_current", "wind_speed_10m"]
    pred = model.predict(X)
    assert np.all(pred >= 0.0)
    assert float(np.mean(np.abs(pred - y))) < 5.0


def test_run_improvement_study_end_to_end(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("PM25_DRIVE_ROOT", raising=False)
    monkeypatch.setattr(drive_sync, "is_colab", lambda: False)
    paths = setup_workspace(drive_subdir="pm25_improve", local_root=tmp_path)
    for i, city in enumerate(["bangkok", "chiang_mai", "hat_yai"]):
        generate_synthetic_bangkok_data(n_hours=24 * 28, seed=401 + i, city_id=city).to_parquet(
            paths.processed_dir / f"{city}.parquet", index=False
        )
    generate_synthetic_bangkok_data(n_hours=48, seed=499, city_id="tiny_city").to_parquet(
        paths.processed_dir / "tiny_city.parquet", index=False
    )

    res = run_improvement_study(
        paths.processed_dir,
        horizons=(6,),
        n_splits=3,
        warmup_folds=1,
        min_target_hours=24 * 7,
        paths=paths,
        experiment_group="improve_smoke",
    )

    assert list(res.detail.columns) == list(IMPROVE_DETAIL_COLUMNS)
    assert list(res.summary.columns) == list(IMPROVE_SUMMARY_COLUMNS)
    assert set(res.detail["city_id"]) == {"bangkok", "chiang_mai", "hat_yai"}
    assert any("tiny_city" in s for s in res.skipped)
    assert set(ENSEMBLE_ARMS) <= set(res.detail["arm_name"])
    assert "pooled_hybrid_log_recency" in set(res.detail["arm_name"])
    np.testing.assert_allclose(
        res.detail["delta_vs_prod_mae"],
        res.detail["cv_mae"] - res.detail["prod_champ_mae"],
        atol=1e-12,
    )

    # Every ensemble fold's weights are a convex combination.
    sums = res.weights.groupby(["city_id", "horizon_h", "fold_id"])["weight"].sum()
    np.testing.assert_allclose(sums.to_numpy(), 1.0, atol=1e-9)
    assert (res.weights["weight"] >= 0).all()
    # Warm-up fold 0 is never an evaluation fold.
    assert 0 not in set(res.weights["fold_id"]) and 0 not in set(res.oof["fold_id"])

    # OOF table rows match the evaluated rows per city.
    n_eval = res.detail.groupby("city_id")["n_eval_rows"].first()
    np.testing.assert_array_equal(res.oof.groupby("city_id").size().loc[n_eval.index], n_eval)

    for name in (
        "improve_detail.csv",
        "improve_summary.csv",
        "improve_weights.csv",
        "improve_recommendations.csv",
        "improve_oof.parquet",
    ):
        assert (paths.results_dir / name).exists()

    # Summary is reproducible from detail rows.
    pd.testing.assert_frame_equal(res.summary, summarize_improvement(res.detail))
