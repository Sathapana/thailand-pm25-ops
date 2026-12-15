"""Offline tests for baselines, metrics, Bangkok Golden Events, and training smoke CLI."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from pm25_ops.features.pipeline import TARGET_COL, build_features
from pm25_ops.modeling.baselines import (
    PersistenceBaseline,
    RawCamsBaseline,
    RidgeBaseline,
    SeasonalNaive24hBaseline,
    compute_metrics,
)
from pm25_ops.modeling.golden_events import (
    BANGKOK_GOLDEN_EVENTS,
    BANGKOK_GOLDEN_EVENTS_BY_ID,
    evaluate_golden_events,
)
from pm25_ops.modeling.train import generate_synthetic_bangkok_data
from pm25_ops.modeling.train import main as train_main


def test_compute_metrics_overall_peak_and_ss_cams() -> None:
    y_true = np.array([10.0, 20.0, 40.0, 60.0, 80.0])
    y_pred = np.array([12.0, 18.0, 42.0, 56.0, 76.0])  # abs err = [2, 2, 2, 4, 4] -> MAE = 2.8
    y_cams = np.array([15.0, 25.0, 35.0, 50.0, 70.0])  # abs err = [5, 5, 5, 10, 10] -> MAE = 7.0

    m = compute_metrics(y_true, y_pred, y_cams=y_cams)
    assert m["n_samples"] == 5
    assert m["n_peak_37_5"] == 3
    assert m["n_peak_55_4"] == 2
    assert m["mae"] == pytest.approx(2.8, abs=1e-9)
    assert m["rmse"] == pytest.approx(np.sqrt((4 + 4 + 4 + 16 + 16) / 5), abs=1e-9)
    assert m["peak_mae_37_5"] == pytest.approx((2.0 + 4.0 + 4.0) / 3.0, abs=1e-9)
    assert m["peak_mae_55_4"] == pytest.approx((4.0 + 4.0) / 2.0, abs=1e-9)
    assert m["exceedance_f1_37_5"] == pytest.approx(1.0, abs=1e-9)
    assert m["exceedance_f1_55_4"] == pytest.approx(1.0, abs=1e-9)
    assert m["ss_cams"] == pytest.approx(1.0 - 2.8 / 7.0, abs=1e-9)


def test_baselines_fit_predict_non_negative() -> None:
    raw = generate_synthetic_bangkok_data(n_hours=24 * 15, seed=123)
    feat = build_features(raw, horizon_h=6, include_target=True).dropna(subset=[TARGET_COL])
    train_df = feat.iloc[:200]
    val_df = feat.iloc[220:]

    for model in (
        PersistenceBaseline(),
        SeasonalNaive24hBaseline(),
        RawCamsBaseline(),
        RidgeBaseline(alpha=10.0),
    ):
        model.fit(train_df, train_df[TARGET_COL])
        preds = model.predict(val_df)
        assert len(preds) == len(val_df)
        assert np.all(np.isfinite(preds))
        assert np.all(preds >= 0.0)


def test_bangkok_golden_events_registry_exact_ids_and_dates() -> None:
    expected_ids = {1, 3, 5, 7, 8}
    assert {ev.event_id for ev in BANGKOK_GOLDEN_EVENTS} == expected_ids
    assert BANGKOK_GOLDEN_EVENTS_BY_ID[1].start_utc == "2025-01-20T00:00:00Z"
    assert BANGKOK_GOLDEN_EVENTS_BY_ID[3].start_utc == "2024-02-13T00:00:00Z"
    assert BANGKOK_GOLDEN_EVENTS_BY_ID[5].start_utc == "2025-04-12T00:00:00Z"
    assert BANGKOK_GOLDEN_EVENTS_BY_ID[7].start_utc == "2024-12-31T00:00:00Z"
    assert BANGKOK_GOLDEN_EVENTS_BY_ID[8].start_utc == "2025-01-22T00:00:00Z"


def _make_synthetic_bangkok_golden_predictions(degraded: bool = False) -> pd.DataFrame:
    """Build synthetic Bangkok predictions spanning all 5 Level-1 Golden Events (#1,#3,#5,#7,#8)."""
    rng = np.random.default_rng(2025)
    frames: list[pd.DataFrame] = []

    windows = [
        # Event #3: Feb 2024 WFH inversion onset
        ("2024-02-13T00:00:00Z", "2024-02-17T23:00:00Z", 52.0, 12.0),
        # Event #7: New Year holiday trough
        ("2024-12-31T00:00:00Z", "2025-01-02T23:00:00Z", 26.0, 5.0),
        # Event #1 & #8: Jan 2025 smog crisis & CAMS 12h boundary
        ("2025-01-20T00:00:00Z", "2025-01-31T23:00:00Z", 82.0, 14.0),
        # Event #5: Songkran storm washout
        ("2025-04-12T00:00:00Z", "2025-04-15T23:00:00Z", 16.0, 6.0),
    ]

    for start_s, end_s, mean_pm, spread in windows:
        ts = pd.date_range(start=start_s, end=end_s, freq="h", tz="UTC")
        n = len(ts)
        actual = np.clip(mean_pm + rng.normal(0, spread, n), 5.0, 140.0)
        cams = np.clip(actual + rng.normal(-8.0, 6.0, n), 5.0, 130.0)
        persistence = np.clip(actual + rng.normal(-9.0, 7.0, n), 5.0, 130.0)
        seasonal = np.clip(actual + rng.normal(10.0, 6.5, n), 5.0, 130.0)

        if degraded:
            pred = np.clip(actual + rng.normal(25.0, 10.0, n), 0.0, 200.0)
        else:
            pred = np.clip(actual + rng.normal(0.0, 3.0, n), 0.0, 200.0)

        frames.append(
            pd.DataFrame(
                {
                    "city_id": "bangkok",
                    "forecast_issue_time_utc": ts - pd.Timedelta(hours=6),
                    "target_time_utc": ts,
                    "horizon_h": 6,
                    "target_pm2_5": actual,
                    "predicted_pm2_5": pred,
                    "cams_pm2_5_forecast": cams,
                    "persistence_pred": persistence,
                    "seasonal_naive_pred": seasonal,
                }
            )
        )

    return pd.concat(frames, ignore_index=True)


def test_bangkok_golden_events_synthetic_smoke_pass() -> None:
    df_preds = _make_synthetic_bangkok_golden_predictions(degraded=False)
    results = evaluate_golden_events(df_preds)

    for event_id in (1, 3, 5, 7, 8):
        res = results[event_id]
        assert res["n_rows"] > 0
        assert res["status"] == "PASS", f"Event #{event_id} failed: {res}"
        assert res["passed"] is True


def test_bangkok_golden_events_detects_degraded_model() -> None:
    df_preds = _make_synthetic_bangkok_golden_predictions(degraded=True)
    results = evaluate_golden_events(df_preds)
    assert all(results[eid]["status"] == "FAIL" for eid in (1, 3, 5, 7, 8))


def test_train_cli_synthetic_smoke_bangkok(tmp_path: Path) -> None:
    mlruns_dir = tmp_path / "mlruns"
    summary = train_main(
        [
            "--city",
            "bangkok",
            "--horizons",
            "6",
            "24",
            "--n-splits",
            "2",
            "--synthetic-smoke",
            "--mlflow-tracking-uri",
            str(mlruns_dir),
        ]
    )
    assert set(summary.keys()) == {6, 24}
    for h in (6, 24):
        res = summary[h]
        assert res["winner_model"] in {"lgbm_direct", "lgbm_cams_residual"}
        cv = res["cv_results"]
        for expected_model in (
            "persistence",
            "seasonal_naive_24h",
            "raw_cams",
            "ridge",
            "lgbm_direct",
            "lgbm_cams_residual",
        ):
            assert expected_model in cv
            assert np.isfinite(cv[expected_model]["metrics"]["mae"])
    assert mlruns_dir.exists()
