"""FastAPI inference service for hourly PM2.5 forecasting (+6h and +24h).

Endpoints:
- GET /health: Service health, active cities, latest data UTC, and model/MLflow metadata.
- POST /predict: Validated PM2.5 forecast with non-negative clamp, Thai PCD AQI band, and latency.
- GET /metrics: Lightweight Prometheus text exposition format metrics.
"""

from __future__ import annotations

import logging
import math
import os
import threading
import time
from collections import defaultdict, deque
from datetime import UTC, datetime, timedelta
from typing import Any, Literal

from fastapi import FastAPI, HTTPException, Response
from pydantic import BaseModel, ConfigDict, Field, field_validator

logger = logging.getLogger(__name__)

# Feature keys subject to non-negative physical constraints (Pandera contract parity).
_NON_NEGATIVE_FEATURES: frozenset[str] = frozenset(
    {
        "pm2_5",
        "pm2_5_lag_1h",
        "pm2_5_lag_3h",
        "pm2_5_lag_6h",
        "pm2_5_lag_24h",
        "pm2_5_lag_48h",
        "pm2_5_lag_168h",
        "pm2_5_roll_mean_24h",
        "cams_pm2_5_forecast",
        "pm10",
        "carbon_monoxide",
        "nitrogen_dioxide",
        "ozone",
        "us_aqi",
        "european_aqi",
        "precipitation",
        "wind_speed_10m",
        "boundary_layer_height",
        "surface_pressure",
    }
)

ThaiPCDAQICategory = Literal[
    "Very Good",
    "Good",
    "Moderate",
    "Unhealthy for Sensitive Groups",
    "Unhealthy",
]


def classify_thai_pcd_aqi(pm2_5: float) -> ThaiPCDAQICategory:
    """Classify PM2.5 (ug/m3) into official Thai PCD AQI bands (effective June 2023).

    Bands:
    - <= 15.0: Very Good (Blue)
    - <= 25.0: Good (Green)
    - <= 37.5: Moderate (Yellow)
    - <= 75.0: Unhealthy for Sensitive Groups (Orange)
    - > 75.0: Unhealthy (Red)
    """
    if pm2_5 <= 15.0:
        return "Very Good"
    if pm2_5 <= 25.0:
        return "Good"
    if pm2_5 <= 37.5:
        return "Moderate"
    if pm2_5 <= 75.0:
        return "Unhealthy for Sensitive Groups"
    return "Unhealthy"


class HealthResponse(BaseModel):
    """Response schema for GET /health."""

    model_config = ConfigDict(extra="forbid")

    status: Literal["ok", "degraded"] = "ok"
    model_version: str
    mlflow_run_id: str
    model_source: Literal["mlflow", "fallback_baseline"]
    latest_data_utc: datetime
    active_cities: list[str]


class PredictRequest(BaseModel):
    """Request schema for POST /predict."""

    model_config = ConfigDict(extra="forbid")

    city_id: str = Field(default="bangkok", min_length=1, max_length=64)
    horizon_h: Literal[6, 24]
    forecast_issue_time_utc: datetime | None = Field(
        default=None,
        description="ISO-8601 UTC timestamp when the forecast is issued. Defaults to current UTC time.",
    )
    features: dict[str, float] = Field(
        ...,
        description=(
            "Numeric current and forecast features (e.g. pm2_5_lag_1h, pm2_5_lag_24h, "
            "cams_pm2_5_forecast, temperature_2m, relative_humidity_2m, precipitation, "
            "wind_speed_10m, boundary_layer_height)."
        ),
    )

    @field_validator("city_id")
    @classmethod
    def _normalize_city_id(cls, value: str) -> str:
        normalized = value.strip().lower()
        if not normalized:
            raise ValueError("city_id must be a non-empty string")
        return normalized

    @field_validator("forecast_issue_time_utc")
    @classmethod
    def _ensure_utc(cls, value: datetime | None) -> datetime | None:
        if value is None:
            return None
        if value.tzinfo is None:
            return value.replace(tzinfo=UTC)
        return value.astimezone(UTC)

    @field_validator("features")
    @classmethod
    def _validate_features(cls, value: dict[str, float]) -> dict[str, float]:
        if not value:
            raise ValueError("features must contain at least one numeric feature")

        for key, raw_val in value.items():
            if not math.isfinite(raw_val):
                raise ValueError(f"feature '{key}' must be a finite number")
            if key in _NON_NEGATIVE_FEATURES and raw_val < 0.0:
                raise ValueError(f"feature '{key}' must be >= 0 (got {raw_val})")
            if key == "relative_humidity_2m" and not (0.0 <= raw_val <= 100.0):
                raise ValueError(
                    f"feature 'relative_humidity_2m' must be in [0, 100] (got {raw_val})"
                )
            if key == "wind_direction_10m" and not (0.0 <= raw_val <= 360.0):
                raise ValueError(
                    f"feature 'wind_direction_10m' must be in [0, 360] (got {raw_val})"
                )
        return value


class PredictResponse(BaseModel):
    """Response schema for POST /predict."""

    model_config = ConfigDict(extra="forbid")

    city_id: str
    horizon_h: Literal[6, 24]
    forecast_issue_time_utc: datetime
    target_time_utc: datetime
    predicted_pm2_5: float = Field(..., ge=0.0)
    aqi_category_th: ThaiPCDAQICategory
    model_version: str
    mlflow_run_id: str
    latency_ms: float = Field(..., ge=0.0)


class _MetricsRegistry:
    """Lightweight thread-safe Prometheus metrics collector."""

    def __init__(self, max_samples: int = 1000) -> None:
        self._lock = threading.Lock()
        self._request_counts: dict[tuple[str, str, int], int] = defaultdict(int)
        self._predict_latencies: deque[float] = deque(maxlen=max_samples)
        self._predict_latency_count: int = 0
        self._predict_latency_sum: float = 0.0

    def record_request(self, endpoint: str, method: str, status: int) -> None:
        with self._lock:
            self._request_counts[(endpoint, method, status)] += 1

    def record_predict_latency(self, latency_ms: float) -> None:
        with self._lock:
            self._predict_latencies.append(latency_ms)
            self._predict_latency_count += 1
            self._predict_latency_sum += latency_ms

    @staticmethod
    def _quantile(sorted_vals: list[float], q: float) -> float:
        if not sorted_vals:
            return 0.0
        idx = min(len(sorted_vals) - 1, max(0, int(math.ceil(q * len(sorted_vals))) - 1))
        return sorted_vals[idx]

    def render_prometheus(self) -> str:
        with self._lock:
            counts_snapshot = dict(self._request_counts)
            latencies = sorted(self._predict_latencies)
            lat_count = self._predict_latency_count
            lat_sum = self._predict_latency_sum

        lines: list[str] = [
            "# HELP pm25_api_requests_total Total HTTP requests handled by the PM2.5 API.",
            "# TYPE pm25_api_requests_total counter",
        ]
        for (endpoint, method, status), count in sorted(counts_snapshot.items()):
            lines.append(
                f'pm25_api_requests_total{{endpoint="{endpoint}",method="{method}",status="{status}"}} {count}'
            )

        lines.extend(
            [
                "# HELP pm25_api_predict_latency_ms Prediction latency in milliseconds.",
                "# TYPE pm25_api_predict_latency_ms summary",
                f'pm25_api_predict_latency_ms{{quantile="0.5"}} {self._quantile(latencies, 0.5):.4f}',
                f'pm25_api_predict_latency_ms{{quantile="0.95"}} {self._quantile(latencies, 0.95):.4f}',
                f'pm25_api_predict_latency_ms{{quantile="0.99"}} {self._quantile(latencies, 0.99):.4f}',
                f"pm25_api_predict_latency_ms_sum {lat_sum:.4f}",
                f"pm25_api_predict_latency_ms_count {lat_count}",
            ]
        )
        return "\n".join(lines) + "\n"


class ModelService:
    """Manages MLflow model loading with a deterministic CAMS/persistence fallback."""

    def __init__(self) -> None:
        self._mlflow_model: Any | None = None
        self.model_source: Literal["mlflow", "fallback_baseline"] = "fallback_baseline"
        self.model_version: str = os.getenv("MODEL_VERSION", "baseline-cams-persistence-v0.1")
        self.mlflow_run_id: str = os.getenv("MLFLOW_RUN_ID", "local-fallback-baseline")
        self.active_cities: list[str] = self._parse_active_cities()
        self.latest_data_utc: datetime = self._parse_latest_data_utc()
        self.load_from_env()

    @staticmethod
    def _parse_active_cities() -> list[str]:
        raw = os.getenv("ACTIVE_CITIES", "bangkok")
        cities = [c.strip().lower() for c in raw.split(",") if c.strip()]
        return cities or ["bangkok"]

    @staticmethod
    def _parse_latest_data_utc() -> datetime:
        raw = os.getenv("LATEST_DATA_UTC")
        if raw:
            try:
                parsed = datetime.fromisoformat(raw.replace("Z", "+00:00"))
                if parsed.tzinfo is None:
                    return parsed.replace(tzinfo=UTC)
                return parsed.astimezone(UTC)
            except ValueError:
                logger.warning("Invalid LATEST_DATA_UTC=%r; defaulting to current UTC hour.", raw)
        return datetime.now(UTC).replace(minute=0, second=0, microsecond=0)

    def load_from_env(self) -> None:
        """Attempt to load an MLflow pyfunc model if MLFLOW_MODEL_URI is set."""
        model_uri = os.getenv("MLFLOW_MODEL_URI", "").strip()
        if not model_uri:
            self._set_fallback()
            return

        try:
            import mlflow.pyfunc  # type: ignore[import-not-found]

            tracking_uri = os.getenv("MLFLOW_TRACKING_URI", "").strip()
            if tracking_uri:
                mlflow.set_tracking_uri(tracking_uri)

            loaded = mlflow.pyfunc.load_model(model_uri)
            self._mlflow_model = loaded
            self.model_source = "mlflow"

            metadata = getattr(loaded, "metadata", None)
            run_id = getattr(metadata, "run_id", None) if metadata is not None else None
            self.mlflow_run_id = str(run_id or os.getenv("MLFLOW_RUN_ID", "mlflow-run-unknown"))
            self.model_version = os.getenv("MODEL_VERSION", model_uri)
            logger.info(
                "Loaded MLflow model from %s (run_id=%s, version=%s)",
                model_uri,
                self.mlflow_run_id,
                self.model_version,
            )
        except Exception as exc:  # pragma: no cover - defensive fallback for cold start
            logger.warning(
                "Failed to load MLflow model from %r (%s); falling back to deterministic baseline.",
                model_uri,
                exc,
            )
            self._set_fallback()

    def _set_fallback(self) -> None:
        self._mlflow_model = None
        self.model_source = "fallback_baseline"
        self.model_version = os.getenv("MODEL_VERSION", "baseline-cams-persistence-v0.1")
        self.mlflow_run_id = os.getenv("MLFLOW_RUN_ID", "local-fallback-baseline")

    @staticmethod
    def _predict_fallback(horizon_h: Literal[6, 24], features: dict[str, float]) -> float:
        """Deterministic CAMS/persistence blend with bounded meteorological adjustment."""
        cams = features.get("cams_pm2_5_forecast")
        lag_1h = features.get("pm2_5_lag_1h", features.get("pm2_5"))
        lag_24h = features.get("pm2_5_lag_24h")
        roll_24h = features.get("pm2_5_roll_mean_24h")

        # Assemble weighted anchor from available pollution signals.
        if horizon_h == 6:
            weights = [
                (cams, 0.55),
                (lag_1h, 0.35),
                (lag_24h if lag_24h is not None else roll_24h, 0.10),
            ]
        else:
            weights = [
                (cams, 0.65),
                (lag_24h if lag_24h is not None else roll_24h, 0.25),
                (lag_1h, 0.10),
            ]

        weighted_sum = 0.0
        total_weight = 0.0
        for val, weight in weights:
            if val is not None:
                weighted_sum += val * weight
                total_weight += weight

        base_pred = weighted_sum / total_weight if total_weight > 0.0 else 15.0

        # Apply small, physically grounded meteorological adjustments (washout / dispersion).
        precip = features.get("precipitation", 0.0)
        wind = features.get("wind_speed_10m")
        blh = features.get("boundary_layer_height")

        multiplier = 1.0
        if precip > 0.0:
            # Rain washout attenuates PM2.5 up to 35% during heavy tropical storms.
            multiplier *= max(0.65, 1.0 - 0.04 * precip)
        if wind is not None and wind > 8.0:
            # Strong dispersion modestly lowers concentration.
            multiplier *= max(0.85, 1.0 - 0.015 * (wind - 8.0))
        if blh is not None and blh < 300.0:
            # Shallow nocturnal thermal inversion modestly traps particulates.
            multiplier *= min(1.15, 1.0 + 0.0005 * (300.0 - blh))

        return max(0.0, round(base_pred * multiplier, 4))

    def predict(
        self,
        city_id: str,
        horizon_h: Literal[6, 24],
        forecast_issue_time_utc: datetime,
        features: dict[str, float],
    ) -> float:
        """Return non-negative PM2.5 forecast (ug/m3) from MLflow model or fallback baseline."""
        if self._mlflow_model is not None:
            try:
                import pandas as pd  # type: ignore[import-not-found]

                row: dict[str, Any] = {
                    "city_id": city_id,
                    "horizon_h": horizon_h,
                    "forecast_issue_time_utc": forecast_issue_time_utc.isoformat(),
                    **features,
                }
                df = pd.DataFrame([row])
                raw_out = self._mlflow_model.predict(df)
                pred_val = float(raw_out[0])
                if not math.isfinite(pred_val):
                    raise ValueError(f"Non-finite prediction returned by MLflow model: {pred_val}")
                return max(0.0, round(pred_val, 4))
            except Exception as exc:  # pragma: no cover - defensive runtime fallback
                logger.warning(
                    "MLflow model prediction failed (%s); using deterministic fallback baseline.",
                    exc,
                )

        return self._predict_fallback(horizon_h=horizon_h, features=features)


app = FastAPI(title="PM2.5 Forecast & Drift Ops API", version="0.1.0")

_model_service = ModelService()
_metrics = _MetricsRegistry()


@app.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    """Return service health and active model/MLflow metadata."""
    _metrics.record_request(endpoint="/health", method="GET", status=200)
    return HealthResponse(
        status="ok",
        model_version=_model_service.model_version,
        mlflow_run_id=_model_service.mlflow_run_id,
        model_source=_model_service.model_source,
        latest_data_utc=_model_service.latest_data_utc,
        active_cities=_model_service.active_cities,
    )


@app.post("/predict", response_model=PredictResponse)
def predict(payload: PredictRequest) -> PredictResponse:
    """Generate a validated +6h or +24h PM2.5 forecast with latency tracking."""
    t0 = time.perf_counter()
    issue_time = (
        payload.forecast_issue_time_utc
        if payload.forecast_issue_time_utc is not None
        else datetime.now(UTC).replace(microsecond=0)
    )
    target_time = issue_time + timedelta(hours=payload.horizon_h)

    try:
        pred_pm2_5 = _model_service.predict(
            city_id=payload.city_id,
            horizon_h=payload.horizon_h,
            forecast_issue_time_utc=issue_time,
            features=payload.features,
        )
    except Exception as exc:  # pragma: no cover - unexpected inference failure
        _metrics.record_request(endpoint="/predict", method="POST", status=500)
        raise HTTPException(status_code=500, detail=f"Inference error: {exc}") from exc

    # Enforce strict non-negative clamp before classification and serialization.
    pred_pm2_5 = max(0.0, float(pred_pm2_5))
    latency_ms = round((time.perf_counter() - t0) * 1000.0, 4)

    _metrics.record_request(endpoint="/predict", method="POST", status=200)
    _metrics.record_predict_latency(latency_ms)

    return PredictResponse(
        city_id=payload.city_id,
        horizon_h=payload.horizon_h,
        forecast_issue_time_utc=issue_time,
        target_time_utc=target_time,
        predicted_pm2_5=pred_pm2_5,
        aqi_category_th=classify_thai_pcd_aqi(pred_pm2_5),
        model_version=_model_service.model_version,
        mlflow_run_id=_model_service.mlflow_run_id,
        latency_ms=latency_ms,
    )


@app.get("/metrics")
def metrics() -> Response:
    """Expose lightweight Prometheus text exposition metrics."""
    _metrics.record_request(endpoint="/metrics", method="GET", status=200)
    return Response(
        content=_metrics.render_prometheus(),
        media_type="text/plain; version=0.0.4; charset=utf-8",
    )
