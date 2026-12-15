"""Offline unit and integration tests for alert hysteresis and hourly live scoring."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest
import yaml

from pm25_ops.monitoring.alerts import ALERT_COLUMNS, AlertEngine, evaluate_alert_episodes
from pm25_ops.scoring.hourly_job import compute_quota_status, run_hourly_job
from pm25_ops.scoring.hourly_job import main as hourly_job_main


def _hourly_series(
    values: list[float],
    *,
    start_utc: str = "2025-01-23T01:00:00Z",
    city_id: str = "bangkok",
) -> pd.DataFrame:
    ts = pd.date_range(start=start_utc, periods=len(values), freq="h", tz="UTC")
    return pd.DataFrame(
        {
            "city_id": city_id,
            "timestamp_utc": ts,
            "pm2_5": values,
        }
    )


class TestAlertHysteresisEngine:
    def test_single_hour_transient_spike_does_not_fire_alert(self) -> None:
        # 1-hour spike to 48.0 ug/m3 at 04:00 UTC (non-boundary) surrounded by clean air
        df = _hourly_series([20.0, 22.0, 24.0, 48.0, 21.0, 19.0, 18.0])
        episodes = evaluate_alert_episodes(df, persistence_hours=2, cooldown_hours=6)

        assert list(episodes.columns) == list(ALERT_COLUMNS)
        assert episodes.empty

    def test_sustained_breach_fires_one_episode_and_short_dip_deduplicates(self) -> None:
        # Breach for 3h (hours 1-3), brief 3h dip (< cooldown_hours=6), then breach for 2h (hours 7-8)
        values = [
            20.0,  # 01:00
            42.0,  # 02:00 breach
            58.5,  # 03:00 breach (US EPA Unhealthy)
            45.0,  # 04:00 breach
            28.0,  # 05:00 dip (1h)
            26.0,  # 06:00 dip (2h)
            29.0,  # 07:00 dip (3h)
            78.0,  # 08:00 breach (Thai PCD Red)
            62.0,  # 09:00 breach
            22.0,  # 10:00 clean
        ]
        df = _hourly_series(values, start_utc="2025-01-23T01:00:00Z", city_id="bangkok")
        episodes = evaluate_alert_episodes(df, persistence_hours=2, cooldown_hours=6)

        assert len(episodes) == 1
        ep = episodes.iloc[0]
        assert ep["city_id"] == "bangkok"
        assert ep["severity"] == "thai_pcd_red"
        assert ep["start_utc"] == pd.Timestamp("2025-01-23T02:00:00Z")
        assert ep["end_utc"] == pd.Timestamp("2025-01-23T09:00:00Z")
        assert ep["peak_pm2_5"] == pytest.approx(78.0)
        assert ep["status"] == "active"

    def test_episodes_separated_beyond_cooldown_fire_distinct_records(self) -> None:
        # Episode 1: hours 1-2, followed by 7 clean hours (> 6h cooldown), then Episode 2: hours 10-11
        values = [
            18.0,  # 01:00
            41.0,  # 02:00 ep1
            44.0,  # 03:00 ep1
            20.0,  # 04:00 clean 1
            19.0,  # 05:00 clean 2
            18.0,  # 06:00 clean 3
            17.0,  # 07:00 clean 4
            18.0,  # 08:00 clean 5
            19.0,  # 09:00 clean 6
            20.0,  # 10:00 clean 7 (> 6h gap from 03:00 -> 11:00 is 8h)
            60.0,  # 11:00 ep2
            63.0,  # 12:00 ep2
        ]
        df = _hourly_series(values, start_utc="2025-01-23T01:00:00Z", city_id="chiang_mai")
        episodes = evaluate_alert_episodes(df, persistence_hours=2, cooldown_hours=6)

        assert len(episodes) == 2
        assert episodes.iloc[0]["severity"] == "thai_pcd_orange"
        assert episodes.iloc[0]["status"] == "closed"
        assert episodes.iloc[1]["severity"] == "us_epa_unhealthy"
        assert episodes.iloc[1]["status"] == "active"

    def test_cams_12h_boundary_single_step_spike_is_suppressed(self) -> None:
        # Single-hour spikes strictly at 00:00 UTC and 12:00 UTC, followed by a sustained breach at 15:00-16:00 UTC
        values = [
            20.0,  # 23:00
            52.0,  # 00:00 UTC -> CAMS boundary spike #1 (suppressed)
            21.0,  # 01:00
            20.0, 20.0, 20.0, 20.0, 20.0, 20.0, 20.0, 20.0, 20.0, 20.0,  # 02:00..11:00
            61.0,  # 12:00 UTC -> CAMS boundary spike #2 (suppressed)
            22.0,  # 13:00
            22.0,  # 14:00
            45.0,  # 15:00 sustained breach
            49.0,  # 16:00 sustained breach
            20.0,  # 17:00
        ]
        df = _hourly_series(values, start_utc="2025-01-22T23:00:00Z", city_id="bangkok")

        # Even with persistence_hours=1, single-step CAMS boundary spikes must be suppressed
        engine = AlertEngine(persistence_hours=2, cooldown_hours=6)
        episodes = engine.evaluate(df)

        assert len(episodes) == 1
        assert episodes.iloc[0]["start_utc"] == pd.Timestamp("2025-01-23T15:00:00Z")
        assert episodes.iloc[0]["suppressed_boundary_spikes"] == 2
        assert engine.suppressed_boundary_spikes_by_city["bangkok"] == 2

    def test_cams_boundary_only_spike_produces_zero_episodes_even_with_persistence_1(self) -> None:
        df = _hourly_series(
            [18.0, 55.0, 19.0],
            start_utc="2025-01-22T23:00:00Z",
            city_id="bangkok",
        )
        engine = AlertEngine(persistence_hours=1, cooldown_hours=6)
        episodes = engine.evaluate(df)

        assert episodes.empty
        assert engine.suppressed_boundary_spikes_by_city["bangkok"] == 1

    def test_evaluate_alert_episodes_as_dicts_returns_list_of_dicts(self) -> None:
        df = _hourly_series([20.0, 45.0, 48.0, 20.0], start_utc="2025-01-23T02:00:00Z")
        records = evaluate_alert_episodes(df, as_dicts=True)
        assert isinstance(records, list)
        assert len(records) == 1
        assert set(records[0].keys()) == set(ALERT_COLUMNS)


class TestHourlyScoringJob:
    def test_quota_status_matches_two_city_budget_gate(self) -> None:
        status = compute_quota_status(
            cities=["bangkok", "chiang_mai"],
            mode="live",
            as_of_utc=pd.Timestamp("2025-01-24T12:00:00Z"),
            weighted_calls_this_run=4.0,
        )
        assert status["estimated_hourly_weighted_calls"] == pytest.approx(4.0)
        assert status["estimated_daily_weighted_calls"] == pytest.approx(96.0)
        assert status["daily_quota_pct"] == pytest.approx(0.96)
        assert status["within_budget_gate"] is True

    def test_synthetic_smoke_end_to_end_and_idempotent(self, tmp_path: Path) -> None:
        duckdb_path = tmp_path / "pm25_ops.duckdb"
        ledger_dir = tmp_path / "ledgers"

        result_1 = run_hourly_job(
            cities=["bangkok", "chiang_mai"],
            horizons=[6, 24],
            duckdb_path=duckdb_path,
            ledger_dir=ledger_dir,
            synthetic_smoke=True,
        )

        preds_path = ledger_dir / "predictions.parquet"
        reconciled_path = ledger_dir / "reconciled.parquet"
        alerts_path = ledger_dir / "alerts.parquet"
        quota_path = ledger_dir / "quota_status.json"

        for p in (duckdb_path, preds_path, reconciled_path, alerts_path, quota_path):
            assert p.exists(), f"Expected artifact {p} to exist"

        preds_1 = pd.read_parquet(preds_path)
        reconciled_1 = pd.read_parquet(reconciled_path)
        alerts_1 = pd.read_parquet(alerts_path)
        quota_1 = json.loads(quota_path.read_text(encoding="utf-8"))

        assert not preds_1.empty
        assert not reconciled_1.empty
        assert not alerts_1.empty
        assert set(preds_1["city_id"].unique()) == {"bangkok", "chiang_mai"}
        assert set(preds_1["horizon_h"].unique()) == {6, 24}
        assert set(reconciled_1["city_id"].unique()) == {"bangkok", "chiang_mai"}
        assert set(reconciled_1["horizon_h"].unique()) == {6, 24}
        assert {"y_pred", "y_actual", "residual", "cams_pm2_5_forecast"}.issubset(
            set(reconciled_1.columns)
        )
        assert (reconciled_1["forecast_issue_time_utc"] < reconciled_1["target_time_utc"]).all()
        assert list(alerts_1.columns) == list(ALERT_COLUMNS)
        assert (alerts_1["suppressed_boundary_spikes"] >= 1).any()
        assert quota_1["mode"] == "synthetic_smoke"
        assert quota_1["daily_quota_pct"] == pytest.approx(0.96)
        assert quota_1["within_budget_gate"] is True

        # Run a second time against the same DuckDB & ledger dir -> must be strictly idempotent
        result_2 = run_hourly_job(
            cities=["bangkok", "chiang_mai"],
            horizons=[6, 24],
            duckdb_path=duckdb_path,
            ledger_dir=ledger_dir,
            synthetic_smoke=True,
        )

        preds_2 = pd.read_parquet(preds_path)
        reconciled_2 = pd.read_parquet(reconciled_path)
        alerts_2 = pd.read_parquet(alerts_path)

        assert len(preds_2) == len(preds_1)
        assert len(reconciled_2) == len(reconciled_1)
        assert len(alerts_2) == len(alerts_1)
        assert result_2.reconciled_rows == result_1.reconciled_rows
        assert result_2.alert_episodes == result_1.alert_episodes

    def test_hourly_job_cli_synthetic_smoke(self, tmp_path: Path) -> None:
        exit_code = hourly_job_main(
            [
                "--cities",
                "bangkok",
                "chiang_mai",
                "--horizons",
                "6",
                "24",
                "--duckdb-path",
                str(tmp_path / "cli.duckdb"),
                "--ledger-dir",
                str(tmp_path / "cli_ledgers"),
                "--synthetic-smoke",
            ]
        )
        assert exit_code == 0
        assert (tmp_path / "cli_ledgers" / "predictions.parquet").exists()
        assert (tmp_path / "cli_ledgers" / "reconciled.parquet").exists()
        assert (tmp_path / "cli_ledgers" / "alerts.parquet").exists()
        assert (tmp_path / "cli_ledgers" / "quota_status.json").exists()

    def test_hourly_score_workflow_yaml_contract(self) -> None:
        wf_path = Path(".github/workflows/hourly_score.yml")
        assert wf_path.exists()
        raw = yaml.safe_load(wf_path.read_text(encoding="utf-8"))
        # PyYAML parses bare `on` key as boolean True in YAML 1.1
        triggers = raw.get("on", raw.get(True))
        assert isinstance(triggers, dict)
        assert triggers["schedule"] == [{"cron": "15 * * * *"}]
        assert "workflow_dispatch" in triggers
        steps = raw["jobs"]["hourly-score"]["steps"]
        rendered = "\n".join(str(s.get("run", "")) for s in steps)
        assert "pm25_ops.scoring.hourly_job" in rendered
        assert "HF_DATASET_REPO" in "\n".join(str(s.get("env", "")) for s in steps)
