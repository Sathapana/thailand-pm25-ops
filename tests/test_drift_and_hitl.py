"""Offline unit tests for Level 3 dual-gate drift, HITL qualification store, and L3 clients."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import httpx
import numpy as np
import pandas as pd
import pytest

from pm25_ops.ingestion.openaq_air4thai import (
    Air4ThaiClient,
    OpenAQv3Client,
    build_openaq_s3_archive_uri,
)
from pm25_ops.monitoring.drift import (
    compute_psi,
    compute_wasserstein,
    evaluate_dual_gate,
    generate_evidently_report,
    load_registry_mae_baselines,
    tag_meteorological_regime,
)
from pm25_ops.monitoring.hitl import VALID_QUALIFICATION_TAGS, HITLQualificationStore


def _make_dry_reference(n_hours: int = 168, seed: int = 10) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    ts = pd.date_range("2025-01-10T00:00:00Z", periods=n_hours, freq="h", tz="UTC")
    pm = np.clip(rng.normal(52.0, 7.0, n_hours), 15.0, 120.0)
    return pd.DataFrame(
        {
            "city_id": "bangkok",
            "target_time_utc": ts,
            "boundary_layer_height": np.clip(rng.normal(380.0, 70.0, n_hours), 120.0, 900.0),
            "precipitation": np.zeros(n_hours, dtype=float),
            "wind_speed_10m": np.clip(rng.normal(1.4, 0.4, n_hours), 0.2, 4.0),
            "is_thai_holiday": False,
            "pm2_5": pm,
            "y_actual": pm,
            "y_pred": np.clip(pm + rng.normal(0.0, 2.0, n_hours), 0.0, None),
            "cams_pm2_5_forecast": np.clip(pm + rng.normal(0.0, 5.0, n_hours), 0.0, None),
        }
    )


def test_tag_meteorological_regime_precedence_and_defaults() -> None:
    df = pd.DataFrame(
        {
            "precipitation": [5.0, 0.0, 0.0, 0.0],
            "wind_speed_10m": [1.0, 1.2, 1.0, 4.5],
            "boundary_layer_height": [300.0, 350.0, 320.0, 950.0],
            "is_thai_holiday": [True, True, False, False],
        }
    )
    tagged = tag_meteorological_regime(df)
    assert list(tagged["regime"]) == [
        "rain-washout",
        "public-holiday",
        "dry-stagnant",
        "normal",
    ]

    # Missing optional columns safely default to "normal"
    minimal = pd.DataFrame({"y_actual": [20.0, 25.0], "y_pred": [19.0, 24.0]})
    tagged_min = tag_meteorological_regime(minimal)
    assert list(tagged_min["regime"]) == ["normal", "normal"]


def test_psi_and_wasserstein_detect_shift() -> None:
    rng = np.random.default_rng(7)
    ref = rng.normal(50.0, 5.0, 300)
    same = rng.normal(50.0, 5.0, 300)
    shifted = rng.normal(12.0, 2.0, 300)

    assert compute_psi(ref, same) < 0.15
    assert compute_psi(ref, shifted) > 0.50
    assert compute_wasserstein(ref, same) < 2.0
    assert compute_wasserstein(ref, shifted) > 30.0

    # Constant dry-season precipitation -> monsoon rain edge case
    dry_precip = np.zeros(120)
    monsoon_precip = np.full(120, 8.5)
    assert compute_psi(dry_precip, dry_precip) == 0.0
    assert compute_psi(dry_precip, monsoon_precip) > 1.0


def test_benign_typhoon_yagi_washout_no_retrain() -> None:
    """ADR-3 invariant: large covariate shift with small residuals -> informational only."""
    ref_df = _make_dry_reference(n_hours=168, seed=11)
    rng = np.random.default_rng(22)
    n_hours = 168
    ts = pd.date_range("2024-09-07T00:00:00Z", periods=n_hours, freq="h", tz="UTC")
    pm_washout = np.clip(rng.normal(10.0, 2.0, n_hours), 3.0, 20.0)

    yagi_df = pd.DataFrame(
        {
            "city_id": "chiang_mai",
            "target_time_utc": ts,
            "boundary_layer_height": np.clip(rng.normal(1050.0, 140.0, n_hours), 500.0, 2000.0),
            "precipitation": rng.uniform(3.0, 18.0, n_hours),
            "wind_speed_10m": np.clip(rng.normal(6.5, 1.2, n_hours), 2.5, 14.0),
            "is_thai_holiday": False,
            "pm2_5": pm_washout,
            "y_actual": pm_washout,
            "y_pred": np.clip(pm_washout + rng.normal(0.0, 1.2, n_hours), 0.0, None),
            "cams_pm2_5_forecast": np.clip(pm_washout + rng.normal(0.0, 4.5, n_hours), 0.0, None),
        }
    )

    result = evaluate_dual_gate(
        yagi_df,
        validation_mae_baseline=4.5,
        mae_ratio_threshold=1.25,
        ss_cams_negative_hours=72,
        covariate_psi_threshold=0.25,
        reference_df=ref_df,
    )

    assert result["informational_regime_shift"] is True
    assert result["should_retrain"] is False
    assert result["trigger_reasons"] == []
    assert result["mae_ratio"] < 1.0
    assert result["consecutive_negative_ss_cams_hours"] < 72
    assert "rain-washout" in result["regime_residuals"]
    assert result["covariate_drift"]["precipitation"]["shifted"] is True
    assert result["covariate_drift"]["pm2_5"]["shifted"] is True


def test_true_degradation_triggers_retrain_on_mae_ratio() -> None:
    """7-day rolling MAE > 1.25x validation baseline must trigger retrain."""
    ref_df = _make_dry_reference(n_hours=168, seed=31)
    n_hours = 168
    ts = pd.date_range("2025-02-01T00:00:00Z", periods=n_hours, freq="h", tz="UTC")
    y_actual = np.full(n_hours, 50.0)
    # Constant error of 8.0 ug/m3 vs baseline 5.0 -> ratio 1.60 > 1.25
    y_pred = np.full(n_hours, 42.0)
    cams = np.full(n_hours, 40.0)  # Model still beats CAMS, so only MAE ratio fires

    degraded = pd.DataFrame(
        {
            "city_id": "bangkok",
            "target_time_utc": ts,
            "boundary_layer_height": np.full(n_hours, 380.0),
            "precipitation": np.zeros(n_hours),
            "wind_speed_10m": np.full(n_hours, 1.4),
            "is_thai_holiday": False,
            "pm2_5": y_actual,
            "y_actual": y_actual,
            "y_pred": y_pred,
            "cams_pm2_5_forecast": cams,
        }
    )

    result = evaluate_dual_gate(
        degraded,
        validation_mae_baseline=5.0,
        mae_ratio_threshold=1.25,
        ss_cams_negative_hours=72,
        reference_df=ref_df,
    )

    assert result["should_retrain"] is True
    assert result["mae_ratio"] == pytest.approx(1.6, rel=1e-3)
    assert result["consecutive_negative_ss_cams_hours"] == 0
    assert any("rolling_7d_mae_ratio_breach" in r for r in result["trigger_reasons"])


def test_true_degradation_triggers_retrain_on_72h_negative_ss_cams() -> None:
    """72+ consecutive hours of SS_CAMS < 0 must trigger retrain even if MAE ratio <= 1.25."""
    n_hours = 120
    ts = pd.date_range("2025-02-10T00:00:00Z", periods=n_hours, freq="h", tz="UTC")
    y_actual = np.full(n_hours, 40.0)
    # First 40h: model beats CAMS; last 80h: model error=4.0 > CAMS error=1.5 (SS_CAMS < 0)
    y_pred = np.concatenate([np.full(40, 39.0), np.full(80, 36.0)])
    cams = np.concatenate([np.full(40, 35.0), np.full(80, 38.5)])

    df = pd.DataFrame(
        {
            "city_id": "bangkok",
            "target_time_utc": ts,
            "y_actual": y_actual,
            "y_pred": y_pred,
            "cams_pm2_5_forecast": cams,
        }
    )

    result = evaluate_dual_gate(
        df,
        validation_mae_baseline=5.0,  # rolling MAE = 3.0 -> ratio 0.60 <= 1.25
        mae_ratio_threshold=1.25,
        ss_cams_negative_hours=72,
    )

    assert result["mae_ratio"] <= 1.25
    assert result["consecutive_negative_ss_cams_hours"] == 80
    assert result["should_retrain"] is True
    assert any("ss_cams_negative_streak" in r for r in result["trigger_reasons"])


def test_generate_evidently_report_and_cli_synthetic_smoke(tmp_path: Path) -> None:
    ref_df = _make_dry_reference(n_hours=72, seed=5)
    cur_df = _make_dry_reference(n_hours=72, seed=6)
    summary = evaluate_dual_gate(cur_df, validation_mae_baseline=5.0, reference_df=ref_df)
    html_out = tmp_path / "manual_report.html"
    written = generate_evidently_report(ref_df, cur_df, html_out, dual_gate_summary=summary)
    assert written == html_out
    assert html_out.exists()
    content = html_out.read_text(encoding="utf-8")
    assert "<html" in content.lower()
    assert "dual-gate" in content.lower() or "evidently" in content.lower()

    # CLI --synthetic-smoke end-to-end
    out_dir = tmp_path / "reports"
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "pm25_ops.monitoring.drift",
            "--ledger-dir",
            str(tmp_path / "unused_ledgers"),
            "--output-dir",
            str(out_dir),
            "--synthetic-smoke",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"CLI failed: {proc.stderr}"

    status_path = out_dir / "drift_status.json"
    report_path = out_dir / "evidently_report.html"
    assert status_path.exists()
    assert report_path.exists()
    assert report_path.stat().st_size > 200

    status_data = json.loads(status_path.read_text(encoding="utf-8"))
    expected_keys = {
        "informational_regime_shift",
        "should_retrain",
        "trigger_reasons",
        "rolling_7d_mae",
        "validation_mae_baseline",
        "mae_ratio",
        "mae_ratio_threshold",
        "consecutive_negative_ss_cams_hours",
        "ss_cams_negative_hours_threshold",
        "covariate_psi_threshold",
        "regime_residuals",
        "covariate_drift",
        "evaluated_rows",
        "evaluated_at_utc",
    }
    assert expected_keys.issubset(status_data.keys())
    assert status_data["informational_regime_shift"] is True
    assert status_data["should_retrain"] is False


def test_stratified_dual_gate_uses_registry_cv_mae_per_city_horizon(tmp_path: Path) -> None:
    """Dual-gate evaluation stratifies per (city_id, horizon_h) using registry.json cv_mae."""
    registry_path = tmp_path / "registry.json"
    registry_payload = {
        "schema_version": 1,
        "models": {
            "bangkok": {"6": {"cv_mae": 6.0}, "24": {"cv_mae": 7.0}},
            "chiang_mai": {"6": {"cv_mae": 3.5}},
        },
    }
    registry_path.write_text(json.dumps(registry_payload), encoding="utf-8")

    baselines = load_registry_mae_baselines(registry_path)
    assert baselines == {("bangkok", 6): 6.0, ("bangkok", 24): 7.0, ("chiang_mai", 6): 3.5}
    assert load_registry_mae_baselines(tmp_path / "missing.json") == {}

    n_hours = 72
    ts = pd.date_range("2025-02-01T00:00:00Z", periods=n_hours, freq="h", tz="UTC")
    # Bangkok h=6 has MAE=5.0 vs baseline 6.0 (ratio 0.83 -> nominal)
    bkk_h6 = pd.DataFrame(
        {
            "city_id": "bangkok",
            "horizon_h": 6,
            "target_time_utc": ts,
            "y_actual": np.full(n_hours, 40.0),
            "y_pred": np.full(n_hours, 35.0),
            "cams_pm2_5_forecast": np.full(n_hours, 30.0),
            "precipitation": np.zeros(n_hours),
            "wind_speed_10m": np.full(n_hours, 1.5),
            "boundary_layer_height": np.full(n_hours, 350.0),
        }
    )
    # Chiang Mai h=6 has MAE=5.0 vs tighter baseline 3.5 (ratio 1.43 > 1.25 -> breach!)
    cnx_h6 = pd.DataFrame(
        {
            "city_id": "chiang_mai",
            "horizon_h": 6,
            "target_time_utc": ts,
            "y_actual": np.full(n_hours, 30.0),
            "y_pred": np.full(n_hours, 25.0),
            "cams_pm2_5_forecast": np.full(n_hours, 20.0),
            "precipitation": np.full(n_hours, 5.0),
            "wind_speed_10m": np.full(n_hours, 4.0),
            "boundary_layer_height": np.full(n_hours, 900.0),
        }
    )
    combined = pd.concat([bkk_h6, cnx_h6], ignore_index=True)

    result = evaluate_dual_gate(
        combined,
        validation_mae_baseline=5.0,
        mae_ratio_threshold=1.25,
        registry_path=registry_path,
    )

    assert set(result["slices"].keys()) == {"bangkok:h6", "chiang_mai:h6"}
    assert result["slices"]["bangkok:h6"]["validation_mae_baseline"] == pytest.approx(6.0)
    assert result["slices"]["bangkok:h6"]["should_retrain"] is False
    assert result["slices"]["chiang_mai:h6"]["validation_mae_baseline"] == pytest.approx(3.5)
    assert result["slices"]["chiang_mai:h6"]["should_retrain"] is True
    assert result["should_retrain"] is True
    assert any("[chiang_mai:h6]" in r for r in result["trigger_reasons"])
    # Weather context produces non-normal regimes
    assert "dry-stagnant" in result["regime_residuals"]
    assert "rain-washout" in result["regime_residuals"]


def test_tag_meteorological_regime_infers_thai_holiday_from_timestamp() -> None:
    """When is_thai_holiday is absent, tag_meteorological_regime infers it from target_time_utc."""
    df = pd.DataFrame(
        {
            "target_time_utc": [
                pd.Timestamp("2025-04-13T05:00:00Z"),  # Songkran
                pd.Timestamp("2025-02-11T05:00:00Z"),  # regular day
            ],
            "precipitation": [0.0, 0.0],
            "wind_speed_10m": [4.0, 4.0],
            "boundary_layer_height": [900.0, 900.0],
        }
    )
    tagged = tag_meteorological_regime(df)
    assert list(tagged["regime"]) == ["public-holiday", "normal"]


def test_hitl_qualification_store_upsert_and_query(tmp_path: Path) -> None:
    db_path = tmp_path / "hitl.duckdb"
    with HITLQualificationStore(db_path) as store:
        rec1 = store.record_qualification(
            incident_id="inc-2024-09-yagi",
            city_id="chiang_mai",
            qualification_tag="benign_regime_shift",
            operator="alice",
            notes="Typhoon Yagi heavy rain washout",
            window_start_utc="2024-09-07T00:00:00Z",
            window_end_utc="2024-09-16T00:00:00Z",
        )
        assert rec1["incident_id"] == "inc-2024-09-yagi"
        assert rec1["qualification_tag"] == "benign_regime_shift"

        # Idempotent upsert updates tag & notes while preserving single row
        rec1_updated = store.record_qualification(
            incident_id="inc-2024-09-yagi",
            city_id="chiang_mai",
            qualification_tag="policy_shock",
            operator="bob",
            notes="Reclassified after audit",
            window_start_utc="2024-09-07T00:00:00Z",
            window_end_utc="2024-09-16T00:00:00Z",
        )
        assert rec1_updated["qualification_tag"] == "policy_shock"
        assert rec1_updated["operator"] == "bob"
        assert rec1_updated["created_at_utc"] == rec1["created_at_utc"]

        store.record_qualification(
            incident_id="inc-2025-01-cams",
            city_id="bangkok",
            qualification_tag="upstream_cams_artifact",
            operator="alice",
            notes="12h CAMS boundary step",
        )

        all_df = store.list_qualifications()
        assert len(all_df) == 2

        bkk_df = store.list_qualifications(city_id="bangkok")
        assert len(bkk_df) == 1
        assert bkk_df.iloc[0]["incident_id"] == "inc-2025-01-cams"

        counts = store.summary_counts()
        assert set(counts.keys()) == set(VALID_QUALIFICATION_TAGS)
        assert counts["policy_shock"] == 1
        assert counts["upstream_cams_artifact"] == 1
        assert counts["benign_regime_shift"] == 0

        with pytest.raises(ValueError, match="Invalid qualification_tag"):
            store.record_qualification(
                incident_id="inc-bad",
                city_id="bangkok",
                qualification_tag="not_a_real_tag",
            )


def test_air4thai_client_coerces_sentinel_and_handles_timeout() -> None:
    payload = {
        "stations": [
            {
                "stationID": "02t",
                "nameEN": "Bansomdejchaopraya Rajabhat University",
                "areaEN": "Thon Buri, Bangkok",
                "lat": "13.732846",
                "long": "100.487662",
                "AQILast": {
                    "date": "2025-01-24",
                    "time": "14:00",
                    "PM25": {"value": "48.5"},
                    "PM10": {"value": "-1"},
                    "CO": {"value": -1},
                    "NO2": {"value": "19.2"},
                    "O3": {"value": "-1"},
                    "AQI": {"aqi": "124"},
                },
            }
        ]
    }

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=payload)

    transport = httpx.MockTransport(handler)
    with Air4ThaiClient(transport=transport) as client:
        df = client.fetch_current_stations()

    assert len(df) == 1
    row = df.iloc[0]
    assert row["station_id"] == "02t"
    assert row["pm2_5"] == pytest.approx(48.5)
    assert pd.isna(row["pm10"])
    assert pd.isna(row["carbon_monoxide"])
    assert pd.isna(row["ozone"])
    assert row["nitrogen_dioxide"] == pytest.approx(19.2)
    # 14:00 Asia/Bangkok (UTC+7) -> 07:00 UTC
    assert row["timestamp_utc"] == pd.Timestamp("2025-01-24T07:00:00Z")

    # Timeout resilience in non-blocking mode
    def timeout_handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("simulated timeout", request=request)

    with Air4ThaiClient(transport=httpx.MockTransport(timeout_handler)) as client:
        empty_df = client.fetch_current_stations(non_blocking=True)
    assert empty_df.empty


def test_openaq_v3_client_headers_ratelimit_and_s3_uri(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OPENAQ_API_KEY", "test-openaq-secret-key")
    seen_headers: dict[str, str] = {}
    seen_params: dict[str, str] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen_headers.update(dict(request.headers))
        seen_params.update(dict(request.url.params))
        return httpx.Response(
            200,
            headers={
                "x-ratelimit-remaining": "58",
                "x-ratelimit-reset": "42",
                "x-ratelimit-used": "2",
            },
            json={
                "results": [
                    {
                        "locationsId": 2178,
                        "sensorsId": 9901,
                        "datetime": {"utc": "2025-01-24T07:00:00Z"},
                        "value": 51.3,
                    }
                ]
            },
        )

    transport = httpx.MockTransport(handler)
    with OpenAQv3Client(transport=transport) as client:
        df = client.fetch_latest_measurements(2178, limit=5000)
        rate = client.last_rate_limit
        s3_uri = client.build_openaq_s3_archive_uri(2178, 2024)

    assert seen_headers.get("x-api-key") == "test-openaq-secret-key"
    assert seen_params.get("limit") == "1000"  # capped at OpenAQ v3 max limit
    assert rate is not None
    assert rate.remaining == 58
    assert rate.reset_seconds == 42
    assert rate.used == 2
    assert len(df) == 1
    assert df.iloc[0]["pm2_5"] == pytest.approx(51.3)
    assert df.iloc[0]["timestamp_utc"] == pd.Timestamp("2025-01-24T07:00:00Z")
    assert s3_uri == "s3://openaq-data-archive/records/csv.gz/locationid=2178/year=2024/"
    assert build_openaq_s3_archive_uri(2178, 2024) == s3_uri
