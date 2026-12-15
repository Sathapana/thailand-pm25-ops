"""Offline tests for Level-2 multi-city config, all 8 Golden Events, and multicity CLI."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from pm25_ops.config import load_cities
from pm25_ops.modeling.golden_events import (
    BANGKOK_GOLDEN_EVENTS,
    CHIANG_MAI_GOLDEN_EVENTS,
    GOLDEN_EVENTS,
    GOLDEN_EVENTS_BY_ID,
    evaluate_golden_events,
)
from pm25_ops.modeling.multicity import main as multicity_main


def test_load_cities_level2_active_flags() -> None:
    cities = load_cities()
    assert cities["bangkok"].active is True
    assert cities["chiang_mai"].active is True
    assert cities["khon_kaen"].active is False
    assert cities["hat_yai"].active is False
    assert cities["rayong"].active is False

    active_ids = {cid for cid, cfg in cities.items() if cfg.active}
    assert active_ids == {"bangkok", "chiang_mai"}


def test_all_eight_golden_events_registered_with_exact_dates_and_cities() -> None:
    assert len(GOLDEN_EVENTS) == 8
    assert {ev.event_id for ev in GOLDEN_EVENTS} == {1, 2, 3, 4, 5, 6, 7, 8}
    assert {ev.event_id for ev in BANGKOK_GOLDEN_EVENTS} == {1, 3, 5, 7, 8}
    assert {ev.event_id for ev in CHIANG_MAI_GOLDEN_EVENTS} == {2, 4, 5, 6, 8}

    expected = {
        1: ("2025-01-20T00:00:00Z", "2025-01-31T23:59:59Z", ("bangkok",)),
        2: ("2023-03-25T00:00:00Z", "2023-04-15T23:59:59Z", ("chiang_mai",)),
        3: ("2024-02-13T00:00:00Z", "2024-02-17T23:59:59Z", ("bangkok",)),
        4: ("2024-03-10T00:00:00Z", "2024-03-20T23:59:59Z", ("chiang_mai",)),
        5: ("2025-04-12T00:00:00Z", "2025-04-15T23:59:59Z", ("bangkok", "chiang_mai")),
        6: ("2024-09-07T00:00:00Z", "2024-09-16T23:59:59Z", ("chiang_mai", "bangkok")),
        7: ("2024-12-31T00:00:00Z", "2025-01-02T23:59:59Z", ("bangkok",)),
        8: ("2025-01-22T00:00:00Z", "2025-01-25T23:59:59Z", ("bangkok", "chiang_mai")),
    }
    for event_id, (start_utc, end_utc, expected_cities) in expected.items():
        ev = GOLDEN_EVENTS_BY_ID[event_id]
        assert ev.start_utc == start_utc
        assert ev.end_utc == end_utc
        assert ev.target_cities == expected_cities


def _make_synthetic_all_golden_predictions(degraded: bool = False) -> pd.DataFrame:
    """Build synthetic Bangkok + Chiang Mai predictions spanning all 8 Golden Events."""
    rng = np.random.default_rng(2026)
    frames: list[pd.DataFrame] = []

    windows = [
        # Event #2: Chiang Mai 2023 extreme burning peak
        ("chiang_mai", "2023-03-25T00:00:00Z", "2023-04-15T23:00:00Z", 104.2, 18.0),
        # Event #3: Bangkok Feb 2024 WFH inversion
        ("bangkok", "2024-02-13T00:00:00Z", "2024-02-17T23:00:00Z", 52.0, 12.0),
        # Event #4: Chiang Mai 2024 burning peak recurrence
        ("chiang_mai", "2024-03-10T00:00:00Z", "2024-03-20T23:00:00Z", 92.0, 15.0),
        # Event #6: Typhoon Yagi monsoon washout (Chiang Mai + Bangkok)
        ("chiang_mai", "2024-09-07T00:00:00Z", "2024-09-16T23:00:00Z", 10.5, 3.0),
        ("bangkok", "2024-09-07T00:00:00Z", "2024-09-16T23:00:00Z", 12.0, 3.5),
        # Event #7: Bangkok New Year holiday trough
        ("bangkok", "2024-12-31T00:00:00Z", "2025-01-02T23:00:00Z", 26.0, 5.0),
        # Event #1 & #8: Bangkok Jan 2025 smog crisis & CAMS 12h boundary
        ("bangkok", "2025-01-20T00:00:00Z", "2025-01-31T23:00:00Z", 82.0, 14.0),
        ("chiang_mai", "2025-01-22T00:00:00Z", "2025-01-25T23:00:00Z", 48.0, 10.0),
        # Event #5: Songkran storm washout (Bangkok + Chiang Mai)
        ("bangkok", "2025-04-12T00:00:00Z", "2025-04-15T23:00:00Z", 16.0, 5.0),
        ("chiang_mai", "2025-04-12T00:00:00Z", "2025-04-15T23:00:00Z", 22.0, 6.0),
    ]

    for city_id, start_s, end_s, mean_pm, spread in windows:
        ts = pd.date_range(start=start_s, end=end_s, freq="h", tz="UTC")
        n = len(ts)
        actual = np.clip(mean_pm + rng.normal(0, spread, n), 4.0, 180.0)
        cams = np.clip(actual + rng.normal(-9.0, 6.5, n), 4.0, 170.0)
        persistence = np.clip(actual + rng.normal(-10.0, 7.0, n), 4.0, 170.0)
        seasonal = np.clip(actual + rng.normal(10.5, 6.5, n), 4.0, 170.0)

        if degraded:
            pred = np.clip(actual + rng.normal(28.0, 10.0, n), 0.0, 220.0)
        else:
            pred = np.clip(actual + rng.normal(0.0, 2.8, n), 0.0, 220.0)

        frames.append(
            pd.DataFrame(
                {
                    "city_id": city_id,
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


def test_all_eight_golden_events_replay_pass_and_fail() -> None:
    good_preds = _make_synthetic_all_golden_predictions(degraded=False)
    good_results = evaluate_golden_events(good_preds, events=GOLDEN_EVENTS)
    assert set(good_results.keys()) == {1, 2, 3, 4, 5, 6, 7, 8}
    for eid in range(1, 9):
        res = good_results[eid]
        assert res["n_rows"] > 0
        assert res["status"] == "PASS", f"Event #{eid} failed: {res}"
        assert res["passed"] is True

    bad_preds = _make_synthetic_all_golden_predictions(degraded=True)
    bad_results = evaluate_golden_events(bad_preds, events=GOLDEN_EVENTS)
    assert all(bad_results[eid]["status"] == "FAIL" for eid in range(1, 9))


def test_multicity_cli_synthetic_smoke_bangkok_and_chiang_mai(tmp_path: Path) -> None:
    mlruns_dir = tmp_path / "mlruns"
    summary = multicity_main(
        [
            "--cities",
            "bangkok",
            "chiang_mai",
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
    for horizon_h in (6, 24):
        res = summary[horizon_h]
        assert res["cities"] == ["bangkok", "chiang_mai"]
        assert res["modes"] == ["direct", "cams_residual"]
        assert res["winner_strategy"] in {"global_lgbm", "fleet_lgbm"}
        assert res["winner_mode"] in {"direct", "cams_residual"}

        for strategy in ("global_lgbm", "fleet_lgbm"):
            strat_res = res[strategy]
            assert strat_res["best_mode"] in {"direct", "cams_residual"}
            assert np.isfinite(strat_res["pooled_metrics"]["mae"])
            for mode in ("direct", "cams_residual"):
                mode_res = strat_res["by_mode"][mode]
                assert np.isfinite(mode_res["pooled_metrics"]["mae"])
                for city_id in ("bangkok", "chiang_mai"):
                    city_m = mode_res["per_city_metrics"][city_id]
                    assert city_m["n_samples"] > 0
                    assert np.isfinite(city_m["mae"])
                    assert np.isfinite(city_m["rmse"])
                    assert city_m["ss_cams"] is not None
                    assert np.isfinite(city_m["ss_cams"])

    assert mlruns_dir.exists()
    assert (mlruns_dir / "mlflow.db").exists() or (mlruns_dir / "local_fallback").exists()
