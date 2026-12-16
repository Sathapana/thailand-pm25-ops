"""Offline unit and integration tests for alert hysteresis and hourly live scoring."""

from __future__ import annotations

import json
import logging
import ssl
from datetime import date
from pathlib import Path

import httpx
import pandas as pd
import pytest
import yaml

from pm25_ops.config import active_city_ids, load_cities
from pm25_ops.ingestion.open_meteo import DEFAULT_CITIES, load_city_coordinates
from pm25_ops.ingestion.openaq_air4thai import (
    AIR4THAI_CA_BUNDLE_ENV,
    Air4ThaiClient,
)
from pm25_ops.monitoring.alerts import ALERT_COLUMNS, AlertEngine, evaluate_alert_episodes
from pm25_ops.scoring.hourly_job import (
    _build_city_predictions,
    compute_quota_status,
    generate_synthetic_live_window,
    run_hourly_job,
)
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

    def test_quota_status_includes_aerosol_variables(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """AQ variable weighting includes AEROSOL_VARIABLES, matching research/quota_check.py."""
        import pm25_ops.scoring.hourly_job as hj

        assert len(hj.AIR_QUALITY_VARIABLES) + len(hj.AEROSOL_VARIABLES) == 9
        # Adding extra aerosol variables pushes AQ vars above the 10-var baseline (7 + 5 = 12 -> 1.2x).
        monkeypatch.setattr(
            hj,
            "AEROSOL_VARIABLES",
            ("aerosol_optical_depth", "dust", "extra_1", "extra_2", "extra_3"),
        )
        status = compute_quota_status(
            cities=["bangkok", "chiang_mai"],
            mode="live",
            as_of_utc=pd.Timestamp("2025-01-24T12:00:00Z"),
            weighted_calls_this_run=4.4,
        )
        # 2 cities * (1.2 AQ + 1.0 WX) = 4.4 calls/hour -> 105.6 calls/day
        assert status["estimated_hourly_weighted_calls"] == pytest.approx(4.4)
        assert status["estimated_daily_weighted_calls"] == pytest.approx(105.6)
        assert status["daily_quota_pct"] == pytest.approx(1.056)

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

    def test_run_hourly_job_defaults_cities_to_active_city_ids(self, tmp_path: Path) -> None:
        custom_cfg = tmp_path / "cities.yaml"
        custom_cfg.write_text(
            yaml.safe_dump(
                {
                    "cities": {
                        "bangkok": {
                            "name": "Bangkok",
                            "latitude": 13.7563,
                            "longitude": 100.5018,
                            "active": True,
                        },
                        "hat_yai": {
                            "name": "Hat Yai",
                            "latitude": 7.0086,
                            "longitude": 100.4747,
                            "active": False,
                        },
                    }
                }
            ),
            encoding="utf-8",
        )
        result = run_hourly_job(
            horizons=[6],
            duckdb_path=tmp_path / "default_cities.duckdb",
            ledger_dir=tmp_path / "default_ledgers",
            config_path=custom_cfg,
            synthetic_smoke=True,
        )
        assert result.cities == tuple(active_city_ids(custom_cfg)) == ("bangkok",)

    def test_zero_hotspots_vs_failed_firms_fetch(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        as_of = pd.Timestamp("2025-01-24T12:00:00Z")
        aq_df, wx_df, cams_df = generate_synthetic_live_window(
            "bangkok", as_of_utc=as_of, past_hours=120, forecast_hours=24
        )
        aq_actuals = aq_df[aq_df["timestamp_utc"] <= as_of].copy()
        cams_lookup = cams_df.set_index("timestamp_utc")["cams_pm2_5_forecast"]

        # 1. Explicit coverage_start_utc with 0 hotspots produces 0.0 fire features (not NaN)
        expl_zero: list[pd.DataFrame] = []
        _build_city_predictions(
            city_id="bangkok",
            aq_actuals=aq_actuals,
            wx_df=wx_df,
            cams_lookup=cams_lookup,
            horizons=(6,),
            as_of_utc=as_of,
            model_dir=None,
            hotspots=pd.DataFrame(),
            fire_coverage_start_utc=as_of - pd.Timedelta(days=7),
            city_latlon=(13.7563, 100.5018),
            explanations_out=expl_zero,
        )
        zero_df = pd.concat(expl_zero, ignore_index=True)
        fire_rows = zero_df[zero_df["feature"] == "fire_count_200km_24h"]
        assert not fire_rows.empty
        assert float(fire_rows["feature_value"].iloc[0]) == pytest.approx(0.0)

        # 2. Missing coverage_start_utc (e.g. failed FIRMS) does not fabricate 0.0 fire features
        expl_missing: list[pd.DataFrame] = []
        _build_city_predictions(
            city_id="bangkok",
            aq_actuals=aq_actuals,
            wx_df=wx_df,
            cams_lookup=cams_lookup,
            horizons=(6,),
            as_of_utc=as_of,
            model_dir=None,
            hotspots=None,
            fire_coverage_start_utc=None,
            city_latlon=(13.7563, 100.5018),
            explanations_out=expl_missing,
        )
        missing_df = pd.concat(expl_missing, ignore_index=True)
        assert missing_df[missing_df["feature"] == "fire_count_200km_24h"].empty

        # 3. End-to-end live mode when FIRMS raises logs warning and keeps scoring alive
        import pm25_ops.scoring.hourly_job as hj

        class _FailingFirms:
            def __enter__(self) -> _FailingFirms:
                return self

            def __exit__(self, *exc: object) -> None:
                return None

            def fetch_recent(self) -> pd.DataFrame:
                raise httpx.ConnectError("FIRMS unavailable")

        class _StubOpenMeteo:
            def __init__(self, **kwargs: object) -> None:
                pass

            def fetch_live_window(self, **kwargs: object) -> tuple[pd.DataFrame, pd.DataFrame]:
                return aq_df.copy(), wx_df.copy()

            def close(self) -> None:
                return None

        monkeypatch.setattr(hj, "FirmsClient", _FailingFirms)
        monkeypatch.setattr(hj, "OpenMeteoClient", _StubOpenMeteo)
        with caplog.at_level(logging.WARNING, logger="pm25_ops.scoring.hourly_job"):
            res = run_hourly_job(
                cities=["bangkok"],
                horizons=[6],
                duckdb_path=tmp_path / "firms_fail.duckdb",
                ledger_dir=tmp_path / "firms_fail_ledgers",
                model_dir=None,
                as_of_utc=as_of,
                target_source="cams",
                synthetic_smoke=False,
            )
        assert res.fire_hotspots_upserted == 0
        assert res.predictions_upserted > 0
        assert any("FIRMS fetch failed" in rec.message for rec in caplog.records)

    def test_multicity_run_attaches_causal_regional_features_and_city_indicators(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        import numpy as np

        import pm25_ops.scoring.hourly_job as hj
        from pm25_ops.features.regional import REGIONAL_FEATURE_COLUMNS
        from pm25_ops.modeling.hub_registry import RegistryModel

        cities = ["bangkok", "chiang_mai", "chiang_rai"]
        city_indicator_cols = [f"city_is_{c}" for c in cities]
        feature_cols = ["pm2_5_current", *REGIONAL_FEATURE_COLUMNS, *city_indicator_cols]
        n_feat = len(feature_cols)

        observed_frames: dict[str, pd.DataFrame] = {}

        class _PooledRidgeProbeModel(RegistryModel):
            def predict(self, df: pd.DataFrame) -> np.ndarray:
                cid = str(self.metadata["city_id"])
                if cid not in observed_frames or len(df) > len(observed_frames[cid]):
                    observed_frames[cid] = df.copy()
                return super().predict(df)

        def _make_probe_model(
            model_dir: Path | None, city_id: str, horizon_h: int
        ) -> RegistryModel:
            meta = {
                "schema_version": 1,
                "city_id": city_id,
                "horizon_h": int(horizon_h),
                "champion": "pooled_ridge_plus_regional",
                "model_kind": "ridge",
                "trained_at_utc": "2026-12-16T00:00:00+00:00",
                "feature_columns": feature_cols,
                "required_columns": ["pm2_5_current"],
                "ridge": {
                    "columns": feature_cols,
                    "medians": [30.0] * n_feat,
                    "mean": [0.0] * n_feat,
                    "scale": [1.0] * n_feat,
                    "coef": [0.5, 0.1, 0.05, 0.02, 0.05, 0.02, 0.01, 1.0, 2.0, 3.0],
                    "intercept": 10.0,
                },
                "conformal": {"q80": 4.0, "q90": 6.0, "n_calib": 50},
            }
            return _PooledRidgeProbeModel(meta)

        monkeypatch.setattr(hj, "load_registry_model", _make_probe_model)

        ledger_dir = tmp_path / "regional_ledgers"
        result = run_hourly_job(
            cities=cities,
            horizons=[6],
            duckdb_path=tmp_path / "regional.duckdb",
            ledger_dir=ledger_dir,
            model_dir=tmp_path / "models",
            synthetic_smoke=True,
        )

        assert result.predictions_upserted > 0
        assert set(observed_frames.keys()) == set(cities)

        for cid in cities:
            scored = observed_frames[cid]
            for reg_col in REGIONAL_FEATURE_COLUMNS:
                assert reg_col in scored.columns
                assert scored[reg_col].notna().all(), f"{cid} had NaN in {reg_col}"
            for ind_col in city_indicator_cols:
                expected_val = 1.0 if ind_col == f"city_is_{cid}" else 0.0
                assert (scored[ind_col] == expected_val).all()

        # Verify explanations saw exact regional & city_is_* features and sum to y_pred
        expl = pd.read_parquet(ledger_dir / "explanations.parquet")
        for cid in cities:
            sub = expl[(expl["city_id"] == cid) & (expl["horizon_h"] == 6) & expl["in_model"]]
            assert set(REGIONAL_FEATURE_COLUMNS).issubset(set(sub["feature"]))
            assert set(city_indicator_cols).issubset(set(sub["feature"]))
            assert not sub["imputed"].any()
            total = float(sub["base_value"].iloc[0]) + float(sub["contribution"].sum())
            assert total == pytest.approx(float(sub["y_pred"].iloc[0]), abs=1e-6)
            ind_row = sub[sub["feature"] == f"city_is_{cid}"].iloc[0]
            assert float(ind_row["feature_value"]) == pytest.approx(1.0)
            other_ind = sub[
                sub["feature"].isin([c for c in city_indicator_cols if c != f"city_is_{cid}"])
            ]
            assert (other_ind["feature_value"] == 0.0).all()

    def test_online_aci_widens_intervals_when_reconciled_residuals_grow(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        import numpy as np

        import pm25_ops.scoring.hourly_job as hj
        from pm25_ops.modeling.conformal import AdaptiveConformalInterval
        from pm25_ops.modeling.hub_registry import RegistryModel

        as_of = pd.Timestamp("2025-01-24T12:00:00Z")
        aq_df, wx_df, cams_df = generate_synthetic_live_window(
            "bangkok", as_of_utc=as_of, past_hours=72, forecast_hours=24
        )
        aq_actuals = aq_df[aq_df["timestamp_utc"] <= as_of].copy()
        cams_lookup = cams_df.set_index("timestamp_utc")["cams_pm2_5_forecast"]

        cal_residuals = [1.5, 2.0, 2.2, 2.5, 2.8, 3.0] * 10  # small initial calibration errors

        class _AciRegistryModel(RegistryModel):
            def effective_interval_halfwidths(
                self,
                recent_true: np.ndarray | None = None,
                recent_pred: np.ndarray | None = None,
            ) -> tuple[float, float]:
                conf = self.metadata["conformal"]
                if recent_true is None or recent_pred is None or len(recent_true) == 0:
                    return float(conf["q80"]), float(conf["q90"])
                aci80 = AdaptiveConformalInterval(alpha=0.20, gamma=0.05, window=168)
                aci90 = AdaptiveConformalInterval(alpha=0.10, gamma=0.05, window=168)
                aci80.residuals_.extend(cal_residuals)
                aci90.residuals_.extend(cal_residuals)
                for yt, yp in zip(recent_true, recent_pred, strict=True):
                    aci80.update(float(yt), float(yp))
                    aci90.update(float(yt), float(yp))
                return float(aci80.current_radius()), float(aci90.current_radius())

        aci_meta = {
            "schema_version": 1,
            "city_id": "bangkok",
            "horizon_h": 6,
            "champion": "persistence",
            "model_kind": "column",
            "source_columns": ["pm2_5_current"],
            "feature_columns": ["pm2_5_current"],
            "required_columns": ["pm2_5_current"],
            "trained_at_utc": "2026-12-16T00:00:00+00:00",
            "conformal": {
                "q80": 2.5,
                "q90": 3.0,
                "n_calib": len(cal_residuals),
                "aci": {"enabled": True, "gamma": 0.05, "cal_residuals": cal_residuals},
            },
        }
        model_instance = _AciRegistryModel(aci_meta)
        monkeypatch.setattr(
            hj, "load_registry_model", lambda model_dir, city_id, horizon_h: model_instance
        )

        # 1. Baseline without reconciled history -> static conformal halfwidth (2.5)
        preds_static = _build_city_predictions(
            city_id="bangkok",
            aq_actuals=aq_actuals,
            wx_df=wx_df,
            cams_lookup=cams_lookup,
            horizons=(6,),
            as_of_utc=as_of,
            model_dir=tmp_path,
            recent_reconciled=None,
        )
        static_halfwidth = (preds_static["y_pred_upper"] - preds_static["y_pred"]).median()
        assert static_halfwidth == pytest.approx(2.5)

        # 2. Growing reconciled residuals (<= as_of) -> online ACI widens intervals cleanly
        ts_recent = pd.date_range(end=as_of, periods=30, freq="h", tz="UTC")
        growing_reconciled = pd.DataFrame(
            {
                "city_id": "bangkok",
                "horizon_h": 6,
                "forecast_issue_time_utc": ts_recent - pd.Timedelta(hours=6),
                "target_time_utc": ts_recent,
                "y_pred": np.full(30, 30.0),
                "y_actual": np.linspace(45.0, 75.0, 30),  # residuals grow from 15 to 45
            }
        )
        preds_adapted = _build_city_predictions(
            city_id="bangkok",
            aq_actuals=aq_actuals,
            wx_df=wx_df,
            cams_lookup=cams_lookup,
            horizons=(6,),
            as_of_utc=as_of,
            model_dir=tmp_path,
            recent_reconciled=growing_reconciled,
        )
        adapted_halfwidth = (preds_adapted["y_pred_upper"] - preds_adapted["y_pred"]).median()
        assert adapted_halfwidth > static_halfwidth * 3.0
        assert (preds_adapted["y_pred_lower"] >= 0.0).all()
        assert (preds_adapted["y_pred_lower"] <= preds_adapted["y_pred"]).all()
        assert (preds_adapted["y_pred"] <= preds_adapted["y_pred_upper"]).all()

        # 3. Future reconciled rows (> as_of) must be strictly ignored (causality)
        future_only = growing_reconciled.copy()
        future_only["target_time_utc"] = pd.date_range(
            start=as_of + pd.Timedelta(hours=1), periods=30, freq="h", tz="UTC"
        )
        preds_future_ignored = _build_city_predictions(
            city_id="bangkok",
            aq_actuals=aq_actuals,
            wx_df=wx_df,
            cams_lookup=cams_lookup,
            horizons=(6,),
            as_of_utc=as_of,
            model_dir=tmp_path,
            recent_reconciled=future_only,
        )
        future_halfwidth = (
            preds_future_ignored["y_pred_upper"] - preds_future_ignored["y_pred"]
        ).median()
        assert future_halfwidth == pytest.approx(static_halfwidth)


class TestCityConfigAndAir4ThaiTLS:
    def test_open_meteo_reuses_config_load_cities(self, tmp_path: Path) -> None:
        cfg_cities = load_cities()
        expected = {cid.lower(): (c.latitude, c.longitude) for cid, c in cfg_cities.items()}
        assert DEFAULT_CITIES == expected
        assert load_city_coordinates() == expected
        # Nonexistent config path falls back to DEFAULT_CITIES
        assert load_city_coordinates(tmp_path / "missing.yaml") == DEFAULT_CITIES

    def test_air4thai_ca_bundle_env_var(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        missing_bundle = tmp_path / "missing_ca.pem"
        monkeypatch.setenv(AIR4THAI_CA_BUNDLE_ENV, str(missing_bundle))
        with pytest.raises(FileNotFoundError, match=AIR4THAI_CA_BUNDLE_ENV):
            Air4ThaiClient()

        ca_file = tmp_path / "custom_ca.pem"
        ca_file.write_text("dummy-pem", encoding="utf-8")
        sentinel_ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
        captured: dict[str, object] = {}

        def _fake_create_ctx(*, cafile: str | None = None, capath: str | None = None) -> ssl.SSLContext:
            captured["cafile"] = cafile
            captured["capath"] = capath
            return sentinel_ctx

        monkeypatch.setenv(AIR4THAI_CA_BUNDLE_ENV, str(ca_file))
        monkeypatch.setattr(ssl, "create_default_context", _fake_create_ctx)
        with Air4ThaiClient() as client:
            assert client.ca_bundle == str(ca_file)
            assert captured["cafile"] == str(ca_file)

    def test_air4thai_tls_fallback_logs_warning(
        self, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
    ) -> None:
        class _FailingTLSClient:
            def get(self, url: str, **kwargs: object) -> httpx.Response:
                raise httpx.ConnectError("SSL: CERTIFICATE_VERIFY_FAILED")

            def close(self) -> None:
                return None

        fallback_verify_args: list[object] = []

        class _StubFallbackClient:
            def __init__(self, *, timeout: float, verify: object = True) -> None:
                fallback_verify_args.append(verify)

            def __enter__(self) -> _StubFallbackClient:
                return self

            def __exit__(self, *exc: object) -> None:
                return None

            def get(self, url: str, **kwargs: object) -> httpx.Response:
                if "getHistoryData" in url:
                    return httpx.Response(
                        200,
                        json={"result": "OK", "stations": []},
                        request=httpx.Request("GET", url),
                    )
                return httpx.Response(
                    200,
                    json={"stations": []},
                    request=httpx.Request("GET", url),
                )

            def close(self) -> None:
                return None

        monkeypatch.setattr(httpx, "Client", _StubFallbackClient)
        with caplog.at_level(logging.WARNING, logger="pm25_ops.ingestion.openaq_air4thai"):
            client = Air4ThaiClient(client=_FailingTLSClient(), allow_tls_fallback=True)  # type: ignore[arg-type]
            snap = client.fetch_current_stations(non_blocking=False)
            hist = client.fetch_history(["02t"], date(2026, 3, 1), date(2026, 3, 2), non_blocking=False)

        assert snap.empty
        assert hist.empty
        assert fallback_verify_args == [False, False]
        warning_msgs = [rec.message for rec in caplog.records if rec.levelno == logging.WARNING]
        assert any("verify=False" in m and AIR4THAI_CA_BUNDLE_ENV in m for m in warning_msgs)
        assert any("history TLS verification failed" in m for m in warning_msgs)
