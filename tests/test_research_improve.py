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
    GPU_ARMS,
    IMPROVE_DETAIL_COLUMNS,
    IMPROVE_SUMMARY_COLUMNS,
    RECOMMENDATION_COLUMNS,
    RidgeXGBBagHybrid,
    WeightedPooledRidge,
    _FoldOOF,
    combine_history,
    decide_verdict,
    fit_convex_weights,
    is_level_column,
    paired_block_bootstrap_pvalue,
    recency_weights,
    recommend_per_city,
    resolve_compute,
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
        include_xgb_bag=True,
        xgb_bags=1,
        use_gpu=False,
        n_jobs=2,
        bootstrap_reps=300,
        paths=paths,
        experiment_group="improve_smoke",
    )
    assert res.compute["n_jobs"] == 2 and res.compute["use_gpu"] is False
    assert res.compute["xgb_bag_arm"] is True
    assert set(GPU_ARMS) <= set(res.detail["arm_name"])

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
    pd.testing.assert_frame_equal(
        res.summary, summarize_improvement(res.detail, res.oof, n_boot=300)
    )
    n_tests = res.detail.groupby(["horizon_h", "arm_name"]).ngroups
    np.testing.assert_allclose(res.summary["p_threshold"], 0.05 / n_tests)
    assert (res.summary["promotion_ready"] == (res.summary["blocked_by"] == "")).all()

    # Per-city recommendations carry the selection-aware evidence.
    assert list(res.recommendations.columns) == list(RECOMMENDATION_COLUMNS)
    assert len(res.recommendations) == 3
    assert (res.recommendations["p_threshold"] < 0.05).all()
    adopted = res.recommendations["recommendation"] != "keep_production"
    assert (res.recommendations.loc[adopted, "confirmed_p_value"] < 0.05 / 6).all()


def test_block_bootstrap_pvalue_respects_sign_and_autocorrelation() -> None:
    rng = np.random.default_rng(1)
    assert paired_block_bootstrap_pvalue(np.full(10, -1.0)) == 1.0
    assert paired_block_bootstrap_pvalue(np.array([1.0])) == 1.0
    assert paired_block_bootstrap_pvalue(1.0 + rng.normal(0, 1, 1000)) < 0.01
    assert paired_block_bootstrap_pvalue(rng.normal(0, 1, 1000) - 0.2) == 1.0

    # A small gain riding on day-long error regimes: hourly i.i.d. resampling is fooled,
    # 24 h blocks are not.
    day_shift = rng.normal(0, 2.0, 40)
    regimes = np.repeat(day_shift - day_shift.mean(), 24)
    d = 0.4 + regimes + rng.normal(0, 0.3, regimes.size)
    p_iid = paired_block_bootstrap_pvalue(d, block_len=1)
    p_block = paired_block_bootstrap_pvalue(d, block_len=24)
    assert p_iid < 0.01 < p_block


def _synthetic_city_tables(
    gains_by_arm: dict[str, np.ndarray], fold_ids: np.ndarray, rng: np.random.Generator
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """OOF + detail tables where ``|err_prod| - |err_arm| == gains_by_arm[arm]`` exactly."""
    n = fold_ids.size
    y = 30.0 + rng.normal(0, 5, n)
    err_prod = 5.0 + rng.uniform(0, 1, n)
    oof = pd.DataFrame(
        {
            "city_id": "bangkok",
            "horizon_h": 6,
            "fold_id": fold_ids,
            "target_time_utc": pd.date_range("2026-11-01", periods=n, freq="h", tz="UTC"),
            "y_true": y,
            "prod_champion": y + err_prod,
        }
    )
    rows = []
    prod_mae = float(err_prod.mean())
    for arm, gain in gains_by_arm.items():
        oof[arm] = y + (err_prod - gain)
        mae = float(np.abs(err_prod - gain).mean())
        rows.append(
            {
                "city_id": "bangkok",
                "horizon_h": 6,
                "arm_name": arm,
                "prod_champ_name": "ridge",
                "prod_champ_mae": prod_mae,
                "cv_mae": mae,
                "delta_vs_prod_mae": mae - prod_mae,
                "delta_vs_prod_f1_37_5": 0.0,
                "aci_coverage_90": 0.9,
            }
        )
    return pd.DataFrame(rows), oof


def test_recommend_per_city_rejects_one_fold_luck_and_keeps_consistent_gain() -> None:
    rng = np.random.default_rng(7)
    fold_ids = np.repeat([1, 2, 3], 240)
    n = fold_ids.size
    gains = {
        # Consistent 0.3 ug/m^3 gain in every fold.
        "steady": 0.3 + rng.normal(0, 0.2, n),
        # Larger average gain, but it all comes from one fold (loses folds 1 and 2).
        "lucky": np.where(fold_ids == 3, 1.5, -0.1) + rng.normal(0, 0.2, n),
        # Clearly worse.
        "bad": -0.5 + rng.normal(0, 0.2, n),
    }
    detail, oof = _synthetic_city_tables(gains, fold_ids, rng)
    recs = recommend_per_city(detail, oof, n_boot=500)

    assert list(recs.columns) == list(RECOMMENDATION_COLUMNS)
    row = recs.iloc[0]
    assert row["n_arms_compared"] == 3
    assert row["p_threshold"] == pytest.approx(0.05 / 3)
    assert row["best_arm"] == "lucky" and row["gain_mae"] > 0.3
    assert row["best_arm_folds_won"] == 1 and "folds 1/3" in row["best_arm_blocked_by"]
    assert row["confirmed_arm"] == "steady"
    assert row["recommendation"] == "steady"
    assert row["confirmed_p_value"] < row["p_threshold"]

    # The same steady gain below the materiality floor is not adopted.
    recs_floor = recommend_per_city(detail, oof, min_gain_mae=0.5, n_boot=500)
    assert recs_floor.iloc[0]["recommendation"] == "keep_production"

    # An F1@37.5 drop beyond the guard blocks adoption.
    detail_f1 = detail.assign(delta_vs_prod_f1_37_5=-0.05)
    recs_f1 = recommend_per_city(detail_f1, oof, n_boot=500)
    assert recs_f1.iloc[0]["recommendation"] == "keep_production"
    assert "dF1" in recs_f1.iloc[0]["best_arm_blocked_by"]


def _summary(ready: dict[int, list[str]]) -> pd.DataFrame:
    rows = [
        {
            "horizon_h": h,
            "arm_name": arm,
            "win_rate_mae": 0.5,
            "mean_delta_mae": 0.1,
            "blocked_by": "" if arm in ready.get(h, []) else "win=3/6",
            "promotion_ready": arm in ready.get(h, []),
        }
        for h in (6, 24)
        for arm in ("a", "b")
    ]
    return pd.DataFrame(rows)


def _recs(gains: list[float], adopted: list[bool]) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "city_id": [f"c{i}" for i in range(len(gains))],
            "horizon_h": 6,
            "gain_mae": gains,
            "recommendation": ["a" if ok else "keep_production" for ok in adopted],
        }
    )


def test_decide_verdict_requires_confirmed_gains_for_per_city() -> None:
    none_ready = _summary({})
    naive_only = _recs([0.12, 0.08, -0.1], [False, False, False])

    v = decide_verdict(none_ready, naive_only, horizons=(6, 24))
    assert v["verdict"] == "NO_GO"
    assert v["n_naive_gains"] == 2 and v["n_confirmed"] == 0
    assert "2 naive per-city best-of-arm gains" in v["reason"]

    v = decide_verdict(none_ready, _recs([0.12, 0.08], [True, False]), horizons=(6, 24))
    assert v["verdict"] == "PER_CITY_ONLY" and len(v["per_city_adopt"]) == 1

    v = decide_verdict(_summary({6: ["a"]}), naive_only, horizons=(6, 24))
    assert v["verdict"] == "CONDITIONAL_GO"
    assert v["promotion_ready_by_horizon"] == {"6": ["a"], "24": []}

    v = decide_verdict(_summary({6: ["a", "b"], 24: ["b"]}), naive_only, horizons=(6, 24))
    assert v["verdict"] == "GO_PROMOTE" and v["recommended_arms_all_horizons"] == ["b"]

    v = decide_verdict(
        _summary({6: ["a"], 24: ["a"]}), naive_only, horizons=(6, 24), synthetic=True
    )
    assert v["verdict"] == "HOLD_SYNTHETIC_DATA"


def test_decide_verdict_reports_bare_win_rate_passes_it_rejected() -> None:
    summary = _summary({})
    summary.loc[(summary["horizon_h"] == 24) & (summary["arm_name"] == "b"), :] = [
        24,
        "b",
        5 / 7,
        -0.02,
        "gain=+0.020<0.05; p=0.200>=0.0036",
        False,
    ]
    v = decide_verdict(summary, _recs([0.01], [False]), horizons=(6, 24))
    assert v["verdict"] == "NO_GO"
    assert v["fleet_rejected"] == ["b +24h (gain=+0.020<0.05; p=0.200>=0.0036)"]
    assert "met the bare win-rate rule" in v["reason"]


def _fleet_tables(
    gains_by_arm: dict[str, dict[str, np.ndarray]], fold_ids: np.ndarray, seed: int = 3
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Detail + OOF tables for several cities from exact per-hour loss gains."""
    rng = np.random.default_rng(seed)
    cities = sorted({c for per_city in gains_by_arm.values() for c in per_city})
    details, oofs = [], []
    for city in cities:
        city_gains = {arm: per_city[city] for arm, per_city in gains_by_arm.items()}
        detail, oof = _synthetic_city_tables(city_gains, fold_ids, rng)
        details.append(detail.assign(city_id=city))
        oofs.append(oof.assign(city_id=city))
    detail = pd.concat(details, ignore_index=True).assign(
        arm_family="test",
        beats_prod_mae=lambda d: d["delta_vs_prod_mae"] < 0,
        exceedance_f1_37_5=0.5,
        aci_mean_width_90=20.0,
    )
    return detail, pd.concat(oofs, ignore_index=True)


def test_fleet_gate_needs_material_consistent_and_significant_gain() -> None:
    rng = np.random.default_rng(11)
    fold_ids = np.repeat([1, 2, 3], 240)
    n = fold_ids.size
    cities = [f"c{i}" for i in range(7)]

    def per_city(mean: float, noise: float = 0.2) -> dict[str, np.ndarray]:
        return {c: mean + rng.normal(0, noise, n) for c in cities}

    gains = {
        "steady": per_city(0.3),
        # Wins every city and fold, but by far less than the 0.05 ug/m^3 floor.
        "tiny": per_city(0.02, noise=0.01),
        # Big average gain that all comes from fold 3.
        "lucky": {c: np.where(fold_ids == 3, 1.5, -0.1) + rng.normal(0, 0.2, n) for c in cities},
    }
    detail, oof = _fleet_tables(gains, fold_ids)
    summary = summarize_improvement(detail, oof, n_boot=500).set_index("arm_name")

    assert summary.loc["steady", "promotion_ready"]
    assert summary.loc["steady", "fleet_folds_won"] == 3
    assert summary.loc["steady", "fleet_p_value"] < summary.loc["steady", "p_threshold"]
    assert summary.loc["steady", "p_threshold"] == pytest.approx(0.05 / 3)

    assert summary.loc["tiny", "win_rate_mae"] == 1.0
    assert not summary.loc["tiny", "promotion_ready"]
    assert "gain=+0.020<0.05" in summary.loc["tiny", "blocked_by"]

    assert summary.loc["lucky", "mean_delta_mae"] < -0.3
    assert not summary.loc["lucky", "promotion_ready"]
    assert "folds 1/3" in summary.loc["lucky", "blocked_by"]

    # Without out-of-fold rows nothing can be promoted.
    assert not summarize_improvement(detail, None)["promotion_ready"].any()


def test_ridge_xgb_bag_hybrid_learns_residual_on_cpu() -> None:
    pytest.importorskip("xgboost")
    rng = np.random.default_rng(5)
    n = 900
    X = pd.DataFrame(
        {
            "forecast_issue_time_utc": pd.date_range("2026-10-01", periods=n, freq="h", tz="UTC"),
            "city_id": "bangkok",
            "pm2_5_current": rng.gamma(4.0, 5.0, n),
            "wind": rng.normal(0, 1, n),
            "fire_count": np.nan,
        }
    )
    y = 0.8 * X["pm2_5_current"].to_numpy() + 6.0 * np.sin(2.0 * X["wind"].to_numpy())
    y = y + rng.normal(0, 1.0, n)
    cols = ["pm2_5_current", "wind", "fire_count"]
    tr, te = slice(0, 700), slice(700, n)

    model = RidgeXGBBagHybrid(
        {"feature_cols": cols, "half_life_days": 21.0}, n_bags=2, use_gpu=False
    ).fit(X.iloc[tr], y[tr])
    ridge = WeightedPooledRidge(feature_cols=cols, half_life_days=21.0).fit(X.iloc[tr], y[tr])

    assert model.device_ == "cpu" and len(model.boosters_) == 2
    assert model.ridge_ is not None and "fire_count" not in model.ridge_.kept_feature_cols_
    assert model.shrinkage_ > 0.0
    pred = model.predict(X.iloc[te])
    assert (pred >= 0).all()
    mae_hybrid = float(np.mean(np.abs(pred - y[te])))
    mae_ridge = float(np.mean(np.abs(ridge.predict(X.iloc[te]) - y[te])))
    assert mae_hybrid < 0.8 * mae_ridge


def test_resolve_compute_respects_overrides() -> None:
    c = resolve_compute(3, False)
    assert c["n_jobs"] == 3 and c["use_gpu"] is False
    assert resolve_compute(-1, False)["n_jobs"] == resolve_compute(None, False)["cpu_count"]
