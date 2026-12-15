"""Contract and latency SLA tests for the FastAPI PM2.5 serving API."""

from __future__ import annotations

import math
import time
from datetime import UTC, datetime, timedelta

import pytest
from fastapi.testclient import TestClient

from pm25_ops.serving.api import app, classify_thai_pcd_aqi

client = TestClient(app)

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


def test_health_endpoint_returns_required_metadata() -> None:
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
    assert isinstance(body["mlflow_run_id"], str) and body["mlflow_run_id"]
    assert body["model_source"] in {"mlflow", "fallback_baseline"}
    assert isinstance(body["active_cities"], list) and len(body["active_cities"]) >= 1

    parsed_ts = datetime.fromisoformat(body["latest_data_utc"].replace("Z", "+00:00"))
    assert parsed_ts.tzinfo is not None


@pytest.mark.parametrize("horizon_h", [6, 24])
def test_predict_valid_horizons_schema_and_target_time(horizon_h: int) -> None:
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
    assert isinstance(body["mlflow_run_id"], str) and body["mlflow_run_id"]
    assert isinstance(body["latency_ms"], (int, float)) and body["latency_ms"] >= 0.0


def test_predict_rejects_invalid_horizon_with_422() -> None:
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
        {**SAMPLE_FEATURES, "relative_humidity_2m": 120.0},
        {**SAMPLE_FEATURES, "precipitation": -1.2},
    ],
)
def test_predict_rejects_invalid_features_with_422(bad_features: dict[str, float]) -> None:
    payload = {
        "city_id": "bangkok",
        "horizon_h": 6,
        "features": bad_features,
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
        (75.1, "Unhealthy"),
    ],
)
def test_thai_pcd_aqi_bands(pm2_5: float, expected_band: str) -> None:
    assert classify_thai_pcd_aqi(pm2_5) == expected_band


def test_metrics_endpoint_exposes_prometheus_format() -> None:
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


def test_predict_latency_sla_p95_under_250ms() -> None:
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
