"""Contract and latency SLA tests for the FastAPI PM2.5 serving API."""

from __future__ import annotations

import math
import time
from collections.abc import Iterator
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from pm25_ops.config import active_city_ids
from pm25_ops.modeling.baselines import PersistenceBaseline
from pm25_ops.modeling.hub_registry import ChampionResult, export_champion
from pm25_ops.serving import api
from pm25_ops.serving.api import ModelService, app, classify_thai_pcd_aqi

SAMPLE_FEATURES: dict[str, float] = {
    "pm2_5_lag_1h": 42.5,
    "pm2_5_lag_24h": 38.0,
    "cams_pm2_5_forecast": 46.2,
    "temperature_2m": 31.4,
    "relative_humidity_2m": 62.0,
    "precipitation": 0.0,
    "wind_speed_10m": 2.4,
    "boundary_layer_height": 260.0,
}


@pytest.fixture
def client() -> Iterator[TestClient]:
    """Exercise FastAPI lifespan cleanly for every API test."""
    with TestClient(app) as tc:
        yield tc


def test_health_endpoint_returns_required_metadata(client: TestClient) -> None:
    response = client.get("/health")
    assert response.status_code == 200

    body = response.json()
    expected_keys = {
        "status",
        "model_version",
        "mlflow_run_id",
        "model_source",
        "latest_data_utc",
        "active_cities",
    }
    assert expected_keys.issubset(body.keys())
    assert body["status"] == "ok"
    assert isinstance(body["model_version"], str) and body["model_version"]
    assert body["mlflow_run_id"] is None or isinstance(body["mlflow_run_id"], str)
    assert body["model_source"] in {"mlflow", "hub_registry", "fallback_baseline"}
    assert isinstance(body["active_cities"], list) and len(body["active_cities"]) >= 1
    assert set(active_city_ids()).issubset(set(body["active_cities"]))

    parsed_ts = datetime.fromisoformat(body["latest_data_utc"].replace("Z", "+00:00"))
    assert parsed_ts.tzinfo is not None


@pytest.mark.parametrize("horizon_h", [6, 24])
def test_predict_valid_horizons_schema_and_target_time(
    client: TestClient, horizon_h: int
) -> None:
    issue_time = datetime(2025, 1, 23, 6, 0, 0, tzinfo=UTC)
    payload = {
        "city_id": "bangkok",
        "horizon_h": horizon_h,
        "forecast_issue_time_utc": issue_time.isoformat(),
        "features": SAMPLE_FEATURES,
    }

    response = client.post("/predict", json=payload)
    assert response.status_code == 200

    body = response.json()
    assert body["city_id"] == "bangkok"
    assert body["horizon_h"] == horizon_h

    returned_issue = datetime.fromisoformat(
        body["forecast_issue_time_utc"].replace("Z", "+00:00")
    )
    returned_target = datetime.fromisoformat(body["target_time_utc"].replace("Z", "+00:00"))
    assert returned_issue == issue_time
    assert returned_target == issue_time + timedelta(hours=horizon_h)

    assert isinstance(body["predicted_pm2_5"], (int, float))
    assert body["predicted_pm2_5"] >= 0.0
    assert body["aqi_category_th"] == classify_thai_pcd_aqi(body["predicted_pm2_5"])
    assert isinstance(body["model_version"], str) and body["model_version"]
    assert body["mlflow_run_id"] is None or isinstance(body["mlflow_run_id"], str)
    assert isinstance(body["latency_ms"], (int, float)) and body["latency_ms"] >= 0.0


def test_predict_rejects_invalid_horizon_with_422(client: TestClient) -> None:
    payload = {
        "city_id": "bangkok",
        "horizon_h": 12,
        "features": SAMPLE_FEATURES,
    }
    response = client.post("/predict", json=payload)
    assert response.status_code == 422


@pytest.mark.parametrize(
    "bad_features",
    [
        {},
        {**SAMPLE_FEATURES, "pm2_5_lag_1h": -5.0},
        {**SAMPLE_FEATURES, "pm2_5_current": -1.0},
        {**SAMPLE_FEATURES, "cams_aod_current": -0.1},
        {**SAMPLE_FEATURES, "cams_no2_current": -2.0},
        {**SAMPLE_FEATURES, "cams_co_current": -3.0},
        {**SAMPLE_FEATURES, "cams_dust_current": -0.5},
        {**SAMPLE_FEATURES, "fire_count_50km_24h": -1.0},
        {**SAMPLE_FEATURES, "fire_frp_200km_24h": -10.0},
        {**SAMPLE_FEATURES, "relative_humidity_2m": 120.0},
        {**SAMPLE_FEATURES, "precipitation": -1.2},
        {"completely_unknown_key": 42.0},
    ],
)
def test_predict_rejects_invalid_features_with_422(
    client: TestClient, bad_features: dict[str, float]
) -> None:
    payload = {
        "city_id": "bangkok",
        "horizon_h": 6,
        "features": bad_features,
    }
    response = client.post("/predict", json=payload)
    assert response.status_code == 422


@pytest.mark.parametrize("bad_city", ["", "   ", "atlantis", "unknown_city"])
def test_predict_rejects_unknown_or_empty_city_with_422(
    client: TestClient, bad_city: str
) -> None:
    payload = {
        "city_id": bad_city,
        "horizon_h": 6,
        "features": SAMPLE_FEATURES,
    }
    response = client.post("/predict", json=payload)
    assert response.status_code == 422


@pytest.mark.parametrize(
    ("pm2_5", "expected_band"),
    [
        (0.0, "Very Good"),
        (15.0, "Very Good"),
        (15.1, "Good"),
        (25.0, "Good"),
        (25.1, "Moderate"),
        (37.5, "Moderate"),
        (37.6, "Unhealthy for Sensitive Groups"),
        (75.0, "Unhealthy for Sensitive Groups"),
        (75.05, "Unhealthy for Sensitive Groups"),
        (75.1, "Unhealthy"),
    ],
)
def test_thai_pcd_aqi_bands(pm2_5: float, expected_band: str) -> None:
    assert classify_thai_pcd_aqi(pm2_5) == expected_band


def test_metrics_endpoint_exposes_prometheus_format(client: TestClient) -> None:
    # Ensure at least one /health and one /predict call have been recorded.
    assert client.get("/health").status_code == 200
    assert (
        client.post(
            "/predict",
            json={"city_id": "bangkok", "horizon_h": 6, "features": SAMPLE_FEATURES},
        ).status_code
        == 200
    )

    response = client.get("/metrics")
    assert response.status_code == 200
    assert "text/plain" in response.headers["content-type"]

    text = response.text
    assert "pm25_api_requests_total" in text
    assert "pm25_api_predict_latency_ms" in text
    assert "pm25_api_predict_latency_ms_count" in text


def test_predict_latency_sla_p95_under_250ms(client: TestClient) -> None:
    """Run 50 sequential POST /predict calls and assert p95 < 250 ms local SLA."""
    latencies_ms: list[float] = []
    payload = {
        "city_id": "bangkok",
        "horizon_h": 24,
        "forecast_issue_time_utc": "2025-01-24T00:00:00Z",
        "features": SAMPLE_FEATURES,
    }

    for _ in range(50):
        t0 = time.perf_counter()
        response = client.post("/predict", json=payload)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        assert response.status_code == 200
        assert response.json()["predicted_pm2_5"] >= 0.0
        latencies_ms.append(elapsed_ms)

    latencies_ms.sort()
    p95_index = min(len(latencies_ms) - 1, int(math.ceil(0.95 * len(latencies_ms))) - 1)
    p95_ms = latencies_ms[p95_index]
    assert p95_ms < 250.0, f"Local POST /predict p95 latency SLA breached: {p95_ms:.2f} ms >= 250 ms"


def test_predict_reports_fallback_provenance_when_mlflow_raises(
    client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """When MLflow inference fails and falls back, provenance must not lie about MLflow."""

    class FailingMLflowModel:
        def predict(self, _df):
            raise RuntimeError("simulated mlflow inference crash")

    svc = ModelService(model_dir=Path("nonexistent_model_dir_for_test"))
    svc._mlflow_model = FailingMLflowModel()
    svc.model_source = "mlflow"
    svc.model_version = "models:/pm25_bangkok_h6@Champion"
    svc.mlflow_run_id = "run-that-failed-123"
    monkeypatch.setattr(api, "_model_service", svc)

    resp = client.post(
        "/predict",
        json={"city_id": "bangkok", "horizon_h": 6, "features": SAMPLE_FEATURES},
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["model_version"].startswith("fallback-")
    assert body["mlflow_run_id"] is None


def test_predict_uses_per_city_horizon_registry_model(
    client: TestClient,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """ModelService loads and serves per-(city_id, horizon_h) RegistryModel artifacts."""
    meta = {
        "schema_version": 1,
        "city_id": "chiang_mai",
        "horizon_h": 6,
        "champion": "persistence",
        "conformal": {"q80": 2.0, "q90": 3.0, "n_calib": 20},
        "trained_at_utc": "2026-12-15T00:00:00+00:00",
    }
    export_champion(
        ChampionResult("chiang_mai", 6, "persistence", PersistenceBaseline(), [], meta),
        tmp_path,
    )
    svc = ModelService(model_dir=tmp_path)
    assert svc.model_source == "hub_registry"
    monkeypatch.setattr(api, "_model_service", svc)

    resp = client.post(
        "/predict",
        json={
            "city_id": "chiang_mai",
            "horizon_h": 6,
            "features": {**SAMPLE_FEATURES, "pm2_5_current": 77.5},
        },
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["predicted_pm2_5"] == pytest.approx(77.5)
    assert body["model_version"].startswith("persistence@2026-12-15")
    assert body["mlflow_run_id"] is None


def test_lifespan_and_metrics_middleware_record_422_and_404(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Lifespan initializes app.state.model_service and middleware tracks 422/404 status codes."""
    monkeypatch.setattr(api, "_model_service", None)
    with TestClient(app) as tc:
        assert hasattr(app.state, "model_service")
        assert isinstance(app.state.model_service, ModelService)

        r404 = tc.get("/does-not-exist")
        assert r404.status_code == 404

        r422 = tc.post(
            "/predict",
            json={"city_id": "bangkok", "horizon_h": 12, "features": SAMPLE_FEATURES},
        )
        assert r422.status_code == 422

        metrics_text = tc.get("/metrics").text
        assert 'endpoint="/does-not-exist",method="GET",status="404"' in metrics_text
        assert 'endpoint="/predict",method="POST",status="422"' in metrics_text
