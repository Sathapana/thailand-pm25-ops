"""Offline unit tests for the Level 2 Streamlit dashboard helpers and Docker/observability configs."""

from __future__ import annotations

import json
import tomllib
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pandas as pd
import pytest
import yaml
from app.dashboard import (
    THAI_PCD_ORANGE,
    build_demo_ledgers,
    compute_dashboard_kpis,
    extract_quota_pct,
    get_dual_gate_badge,
    load_drift_artifacts,
    load_ledger_data,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_build_demo_ledgers_structure() -> None:
    demo = build_demo_ledgers(hours=48)
    assert demo["is_demo"] is True
    assert demo["source"] == "demo"
    reconciled = demo["reconciled"]
    predictions = demo["predictions"]
    alerts = demo["alerts"]

    assert not reconciled.empty
    assert not predictions.empty
    assert not alerts.empty
    assert set(reconciled["city_id"].unique()) == {"bangkok", "chiang_mai"}
    assert set(reconciled["horizon_h"].unique()) == {6, 24}
    assert extract_quota_pct(demo["quota_status"]) == pytest.approx(0.96)


def test_load_ledger_data_falls_back_to_demo_on_empty_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("HF_DATASET_REPO", raising=False)
    data = load_ledger_data(tmp_path)
    assert data["is_demo"] is True
    assert not data["reconciled"].empty
    assert set(data["reconciled"]["city_id"].unique()) == {"bangkok", "chiang_mai"}


def test_load_ledger_data_reads_real_parquet_ledgers(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("HF_DATASET_REPO", raising=False)
    base_ts = datetime(2025, 1, 23, 0, 0, tzinfo=UTC)

    reconciled = pd.DataFrame(
        [
            {
                "city_id": "bangkok",
                "forecast_issue_time_utc": base_ts - timedelta(hours=6),
                "target_time_utc": base_ts,
                "horizon_h": 6,
                "model_name": "lightgbm_cams_residual",
                "y_pred": 42.0,
                "cams_pm2_5_forecast": 48.0,
                "y_actual": 40.0,
                "residual": -2.0,
            },
            {
                "city_id": "chiang_mai",
                "forecast_issue_time_utc": base_ts - timedelta(hours=6),
                "target_time_utc": base_ts,
                "horizon_h": 6,
                "model_name": "lightgbm_cams_residual",
                "y_pred": 82.0,
                "cams_pm2_5_forecast": 70.0,
                "y_actual": 80.0,
                "residual": -2.0,
            },
        ]
    )
    predictions = reconciled.drop(columns=["y_actual", "residual"]).copy()
    predictions["created_at_utc"] = base_ts - timedelta(hours=6)

    alerts = pd.DataFrame(
        [
            {
                "city_id": "chiang_mai",
                "severity": "thai_pcd_red",
                "start_utc": base_ts - timedelta(hours=3),
                "end_utc": base_ts,
                "peak_pm2_5": 80.0,
                "status": "active",
                "suppressed_boundary_spikes": 1,
            }
        ]
    )

    reconciled.to_parquet(tmp_path / "reconciled.parquet", index=False)
    predictions.to_parquet(tmp_path / "predictions.parquet", index=False)
    alerts.to_parquet(tmp_path / "alerts.parquet", index=False)
    (tmp_path / "quota_status.json").write_text(
        json.dumps({"weighted_calls_per_day": 96.0, "daily_cap": 10000.0, "daily_quota_pct": 0.96}),
        encoding="utf-8",
    )

    loaded = load_ledger_data(tmp_path)
    assert loaded["is_demo"] is False
    assert len(loaded["reconciled"]) == 2
    assert len(loaded["predictions"]) == 2
    assert len(loaded["alerts"]) == 1
    assert extract_quota_pct(loaded["quota_status"]) == pytest.approx(0.96)


def test_compute_dashboard_kpis_exact_metrics() -> None:
    base_ts = datetime(2025, 1, 24, 0, 0, tzinfo=UTC)
    df = pd.DataFrame(
        [
            {
                "city_id": "bangkok",
                "target_time_utc": base_ts,
                "horizon_h": 6,
                "y_actual": 20.0,
                "y_pred": 22.0,  # abs err = 2.0, sq err = 4.0
                "cams_pm2_5_forecast": 24.0,  # cams abs err = 4.0
            },
            {
                "city_id": "bangkok",
                "target_time_utc": base_ts + timedelta(hours=1),
                "horizon_h": 6,
                "y_actual": 50.0,  # > 37.5 peak
                "y_pred": 46.0,  # abs err = 4.0, sq err = 16.0
                "cams_pm2_5_forecast": 42.0,  # cams abs err = 8.0
            },
            {
                "city_id": "chiang_mai",
                "target_time_utc": base_ts + timedelta(hours=1),
                "horizon_h": 24,
                "y_actual": 90.0,
                "y_pred": 85.0,
                "cams_pm2_5_forecast": 75.0,
            },
        ]
    )

    kpis = compute_dashboard_kpis(df, city_id="bangkok", horizon_h=6, peak_threshold=THAI_PCD_ORANGE)
    assert kpis["n_samples"] == 2
    assert kpis["mae"] == pytest.approx(3.0, abs=1e-3)
    assert kpis["rmse"] == pytest.approx((10.0) ** 0.5, abs=1e-3)
    assert kpis["peak_samples"] == 1
    assert kpis["peak_mae_37_5"] == pytest.approx(4.0, abs=1e-3)
    assert kpis["cams_mae"] == pytest.approx(6.0, abs=1e-3)
    # SS_CAMS = 1 - (3.0 / 6.0) = 0.5
    assert kpis["ss_cams"] == pytest.approx(0.5, abs=1e-4)

    empty_kpis = compute_dashboard_kpis(pd.DataFrame())
    assert empty_kpis["n_samples"] == 0
    assert empty_kpis["mae"] is None
    assert empty_kpis["ss_cams"] is None


def test_dockerfile_space_contract() -> None:
    dockerfile = (REPO_ROOT / "docker" / "Dockerfile.space").read_text(encoding="utf-8")
    assert "FROM python:3.11-slim" in dockerfile
    assert "useradd -m -u 1000 user" in dockerfile
    assert "USER user" in dockerfile
    assert "EXPOSE 7860" in dockerfile
    assert "streamlit" in dockerfile
    assert "app/dashboard.py" in dockerfile
    assert "--server.port=7860" in dockerfile
    assert "--server.address=0.0.0.0" in dockerfile
    assert "--server.headless=true" in dockerfile


def test_docker_compose_and_observability_configs() -> None:
    compose = yaml.safe_load((REPO_ROOT / "docker" / "docker-compose.yml").read_text(encoding="utf-8"))
    services = compose["services"]
    assert {"mlflow", "api", "streamlit"}.issubset(services.keys())
    assert any("8501" in str(p) for p in services["streamlit"]["ports"])

    obs_raw = (REPO_ROOT / "docker" / "docker-compose.observability.yml").read_text(encoding="utf-8")
    assert "AGPL-3.0-only" in obs_raw
    assert "local-only" in obs_raw.lower()
    obs = yaml.safe_load(obs_raw)
    obs_services = obs["services"]
    assert {"prometheus", "grafana"}.issubset(obs_services.keys())
    assert any("9090" in str(p) for p in obs_services["prometheus"]["ports"])
    assert any("3000" in str(p) for p in obs_services["grafana"]["ports"])

    prom = yaml.safe_load((REPO_ROOT / "docker" / "prometheus.yml").read_text(encoding="utf-8"))
    assert prom["global"]["scrape_interval"] == "15s"
    scrape_jobs = prom["scrape_configs"]
    assert len(scrape_jobs) >= 1
    api_job = scrape_jobs[0]
    assert api_job["metrics_path"] == "/metrics"
    targets = [t for cfg in api_job["static_configs"] for t in cfg["targets"]]
    assert "api:8000" in targets


def test_load_drift_artifacts_missing_dir_fallback(tmp_path: Path) -> None:
    missing_dir = tmp_path / "does_not_exist"
    artifacts = load_drift_artifacts(missing_dir)

    assert artifacts["available"] is False
    assert artifacts["should_retrain"] is False
    assert artifacts["informational_regime_shift"] is False
    assert artifacts["html"] is None
    assert artifacts["trigger_reasons"] == []
    assert artifacts["covariate_drift"] == {}
    assert artifacts["regime_residuals"] == {}
    assert get_dual_gate_badge(artifacts) == ("Healthy", "success")


def test_load_drift_artifacts_reads_real_status_and_html(tmp_path: Path) -> None:
    status_payload = {
        "informational_regime_shift": True,
        "should_retrain": False,
        "trigger_reasons": ["Covariate PSI elevated during rain-washout; residuals healthy"],
        "rolling_7d_mae": 4.2,
        "mae_ratio": 0.95,
        "consecutive_negative_ss_cams_hours": 0,
        "regime_residuals": {
            "rain-washout": {"mae": 3.1, "count": 48},
            "normal": {"mae": 4.5, "count": 120},
        },
        "covariate_drift": {
            "precipitation": {"psi": 0.42, "wasserstein": 3.8},
            "boundary_layer_height": {"psi": 0.18, "wasserstein": 42.0},
        },
    }
    html_payload = "<html><body><h1>Evidently Drift Report</h1></body></html>"

    (tmp_path / "drift_status.json").write_text(json.dumps(status_payload), encoding="utf-8")
    (tmp_path / "evidently_report.html").write_text(html_payload, encoding="utf-8")

    artifacts = load_drift_artifacts(tmp_path)
    assert artifacts["available"] is True
    assert artifacts["informational_regime_shift"] is True
    assert artifacts["should_retrain"] is False
    assert artifacts["rolling_7d_mae"] == pytest.approx(4.2)
    assert artifacts["mae_ratio"] == pytest.approx(0.95)
    assert artifacts["consecutive_negative_ss_cams_hours"] == 0
    assert "rain-washout" in artifacts["regime_residuals"]
    assert "precipitation" in artifacts["covariate_drift"]
    assert artifacts["html"] == html_payload
    assert get_dual_gate_badge(artifacts) == (
        "Informational Regime Shift — No Retrain",
        "warning",
    )

    degraded = {**artifacts, "should_retrain": True}
    assert get_dual_gate_badge(degraded) == (
        "Model Degradation — Retraining Triggered",
        "error",
    )


def test_pyproject_monitoring_optional_group() -> None:
    pyproject_path = REPO_ROOT / "pyproject.toml"
    parsed = tomllib.loads(pyproject_path.read_text(encoding="utf-8"))
    optional_deps = parsed["project"]["optional-dependencies"]
    assert "monitoring" in optional_deps
    assert any(dep.startswith("evidently") for dep in optional_deps["monitoring"])


def test_build_static_site_and_free_deploy_configs(tmp_path: Path) -> None:
    from app.build_static import build_static_site

    report_dir = tmp_path / "reports"
    report_dir.mkdir(parents=True, exist_ok=True)
    (report_dir / "evidently_report.html").write_text(
        "<html><body>Evidently Report</body></html>",
        encoding="utf-8",
    )
    (report_dir / "drift_status.json").write_text(
        json.dumps({"informational_regime_shift": True, "should_retrain": False}),
        encoding="utf-8",
    )

    out_dir = tmp_path / "site"
    summary = build_static_site(
        ledger_dir=tmp_path / "missing_ledgers",
        report_dir=report_dir,
        output_dir=out_dir,
    )
    assert summary["is_demo"] is True
    assert summary["has_evidently"] is True
    assert (out_dir / "index.html").exists()
    assert (out_dir / "evidently_report.html").exists()
    space_readme = (out_dir / "README.md").read_text(encoding="utf-8")
    assert "sdk: static" in space_readme
    assert "app_file: index.html" in space_readme

    req_lines = [
        line.strip()
        for line in (REPO_ROOT / "requirements.txt").read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.lstrip().startswith("#")
    ]
    assert any(line.startswith("streamlit") for line in req_lines)
    assert not any(line.startswith("-e") for line in req_lines)

    pages_wf = yaml.safe_load(
        (REPO_ROOT / ".github" / "workflows" / "deploy_pages.yml").read_text(encoding="utf-8")
    )
    assert "build-and-deploy" in pages_wf["jobs"]
    assert pages_wf["jobs"]["build-and-deploy"].get("timeout-minutes") is not None


def test_dashboard_nan_y_pred_guards() -> None:
    from app.dashboard import _format_pm25_level, _peak_forecast_row, build_forecast_table

    ts = pd.Timestamp("2026-12-15T12:00Z")
    all_nan = pd.DataFrame(
        [
            {
                "target_time_utc": ts,
                "y_pred": float("nan"),
                "lower": float("nan"),
                "upper": float("nan"),
                "horizon_h": 6,
            }
        ]
    )
    assert _peak_forecast_row(all_nan) is None
    assert _format_pm25_level(float("nan"), "en") == "-"
    assert _format_pm25_level(None, "th") == "-"

    mixed = pd.DataFrame(
        [
            {
                "target_time_utc": ts,
                "y_pred": float("nan"),
                "lower": float("nan"),
                "upper": float("nan"),
                "horizon_h": 6,
            },
            {
                "target_time_utc": ts + pd.Timedelta(hours=1),
                "y_pred": 42.0,
                "lower": 36.0,
                "upper": 48.0,
                "horizon_h": 6,
            },
        ]
    )
    peak = _peak_forecast_row(mixed)
    assert peak is not None
    assert peak["y_pred"] == pytest.approx(42.0)

    table = build_forecast_table(mixed, "en")
    assert table["level"].iloc[0] == "-"
    assert table["level"].iloc[1] != "-"


def test_merge_calendar_cycles_handles_tz_naive_and_nat() -> None:
    from app.dashboard import _merge_calendar_cycles

    base_rows = [
        {
            "feature": "month_bkk_sin",
            "group": "time",
            "feature_value": -0.5,
            "imputed": False,
            "contribution": 1.5,
            "in_model": True,
        },
        {
            "feature": "month_bkk_cos",
            "group": "time",
            "feature_value": 0.87,
            "imputed": False,
            "contribution": 0.5,
            "in_model": True,
        },
    ]

    naive_df = pd.DataFrame(
        [{**r, "target_time_utc": pd.Timestamp("2026-12-15 18:00:00")} for r in base_rows]
    )
    merged_naive = _merge_calendar_cycles(naive_df)
    assert len(merged_naive) == 1
    assert merged_naive["feature"].iloc[0] == "month_bkk"
    assert merged_naive["feature_value"].iloc[0] == pytest.approx(12.0)
    assert merged_naive["contribution"].iloc[0] == pytest.approx(2.0)

    nat_df = pd.DataFrame([{**r, "target_time_utc": pd.NaT} for r in base_rows])
    merged_nat = _merge_calendar_cycles(nat_df)
    assert len(merged_nat) == 1
    assert merged_nat["feature"].iloc[0] == "month_bkk"
    assert pd.isna(merged_nat["feature_value"].iloc[0])
    assert merged_nat["contribution"].iloc[0] == pytest.approx(2.0)


def test_format_feature_value_bounds_and_invalid_inputs() -> None:
    from app.dashboard import format_feature_value

    for bad_month in (0, 13, -1, 99):
        assert format_feature_value("month_bkk", bad_month, "th") == "-"
        assert format_feature_value("month_bkk", bad_month, "en") == "-"

    for bad_dow in (-1, 7, 100):
        assert format_feature_value("dow_bkk", bad_dow, "th") == "-"
        assert format_feature_value("dow_bkk", bad_dow, "en") == "-"

    for bad_hour in (-1, 24, 99):
        assert format_feature_value("hour_bkk", bad_hour, "th") == "-"
        assert format_feature_value("hour_bkk", bad_hour, "en") == "-"

    for bad_val in ("not-a-number", None, pd.NA, float("nan"), float("inf"), float("-inf")):
        assert format_feature_value("pm2_5_current", bad_val, "en") == "-"
        assert format_feature_value("month_bkk", bad_val, "en") == "-"

    assert format_feature_value("month_bkk", 12, "en") == "December"
    assert format_feature_value("dow_bkk", 0, "en") == "Monday"
    assert format_feature_value("hour_bkk", 8, "en") == "08:00"


def test_docker_and_ci_hardening_contracts() -> None:
    dockerignore = (REPO_ROOT / ".dockerignore").read_text(encoding="utf-8")
    for pattern in (".git/", ".venv/", "data/", "mlruns/", "artifacts/", "site/", ".env*"):
        assert pattern in dockerignore

    api_df = (REPO_ROOT / "docker" / "Dockerfile.api").read_text(encoding="utf-8")
    assert "USER " in api_df and "USER root" not in api_df

    space_df = (REPO_ROOT / "docker" / "Dockerfile.space").read_text(encoding="utf-8")
    assert "-r requirements.txt" in space_df
    assert ".[dashboard]" not in space_df

    ct_wf = yaml.safe_load(
        (REPO_ROOT / ".github" / "workflows" / "continuous_train.yml").read_text(encoding="utf-8")
    )
    assert ct_wf.get("permissions", {}).get("contents") == "read"
    ct_raw = (REPO_ROOT / ".github" / "workflows" / "continuous_train.yml").read_text(encoding="utf-8")
    assert ".[monitoring]" in ct_raw
    assert "active_city_ids" in ct_raw
    assert "HF_DATASET_REPO" in ct_raw

    pages_raw = (REPO_ROOT / ".github" / "workflows" / "deploy_pages.yml").read_text(encoding="utf-8")
    assert "hourly_job" not in pages_raw
    assert "pip install --quiet huggingface_hub" not in pages_raw
