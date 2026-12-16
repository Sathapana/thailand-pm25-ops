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
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any, Literal

from fastapi import FastAPI, HTTPException, Request, Response
from pydantic import BaseModel, ConfigDict, Field, field_validator

from pm25_ops.config import active_city_ids, load_thresholds
from pm25_ops.features.fire import FIRE_FEATURE_COLUMNS
from pm25_ops.features.pipeline import (
    CAMS_COMPOSITION_SOURCES,
    CORE_FEATURE_COLUMNS,
    STATION_CAMS_FEATURE_COLUMNS,
    TRAFFIC_PROXY_FEATURE_COLUMNS,
)
from pm25_ops.modeling.hub_registry import (
    DEFAULT_MODEL_DIR,
    RegistryModel,
    load_registry_model,
)

logger = logging.getLogger(__name__)

# Feature keys subject to non-negative physical constraints (Pandera contract parity).
_NON_NEGATIVE_FEATURES: frozenset[str] = frozenset(
    {
        "pm2_5",
        "pm2_5_current",
        "pm2_5_lag_1h",
        "pm2_5_lag_3h",
        "pm2_5_lag_6h",
        "pm2_5_lag_12h",
        "pm2_5_lag_24h",
        "pm2_5_lag_48h",
        "pm2_5_lag_168h",
        "pm2_5_roll_mean_6h",
        "pm2_5_roll_mean_24h",
        "pm2_5_roll_std_6h",
        "pm2_5_roll_std_24h",
        "cams_pm2_5_forecast",
        "cams_pm2_5_current",
        "cams_aod_current",
        "cams_no2_current",
        "cams_co_current",
        "cams_dust_current",
        "fire_count_50km_24h",
        "fire_count_100km_24h",
        "fire_count_200km_24h",
        "fire_frp_200km_24h",
        "fire_upwind_count_200km_24h",
        "fire_upwind_frp_200km_24h",
        "traj_fire_count_48h",
        "traj_fire_frp_48h",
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

_NON_NEGATIVE_PREFIXES: tuple[str, ...] = ("fire_count_", "fire_frp_")

_KNOWN_FEATURES: frozenset[str] = frozenset(
    {
        *_NON_NEGATIVE_FEATURES,
        *CORE_FEATURE_COLUMNS,
        *STATION_CAMS_FEATURE_COLUMNS,
        *TRAFFIC_PROXY_FEATURE_COLUMNS,
        *FIRE_FEATURE_COLUMNS,
        *CAMS_COMPOSITION_SOURCES.keys(),
        "pm2_5_seasonal_naive_24h",
        "cams_pm2_5",
        "aerosol_optical_depth",
        "dust",
    }
)

ThaiPCDAQICategory = Literal[
    "Very Good",
    "Good",
    "Moderate",
    "Unhealthy for Sensitive Groups",
    "Unhealthy",
]


def _load_thai_pcd_boundaries() -> tuple[float, float]:
    """Load Thai PCD Orange/Red boundaries from ``configs/thresholds.yaml`` with safe defaults."""
    try:
        cfg = load_thresholds()
        return float(cfg.thai_pcd_orange), float(cfg.thai_pcd_red)
    except Exception:  # pragma: no cover - defensive fallback if config missing
        return 37.5, 75.1


_THAI_PCD_ORANGE, _THAI_PCD_RED = _load_thai_pcd_boundaries()


def classify_thai_pcd_aqi(pm2_5: float) -> ThaiPCDAQICategory:
    """Classify PM2.5 (ug/m3) into official Thai PCD AQI bands (effective June 2023).

    Bands (aligned with ``configs/thresholds.yaml`` and ``monitoring/alerts.py``):
    - <= 15.0: Very Good (Blue)
    - <= 25.0: Good (Green)
    - <= 37.5 (thai_pcd_orange): Moderate (Yellow)
    - < 75.1 (thai_pcd_red): Unhealthy for Sensitive Groups (Orange)
    - >= 75.1 (thai_pcd_red): Unhealthy (Red)
    """
    if pm2_5 <= 15.0:
        return "Very Good"
    if pm2_5 <= 25.0:
        return "Good"
    if pm2_5 <= _THAI_PCD_ORANGE:
        return "Moderate"
    if pm2_5 < _THAI_PCD_RED:
        return "Unhealthy for Sensitive Groups"
    return "Unhealthy"


class HealthResponse(BaseModel):
    """Response schema for GET /health."""

    model_config = ConfigDict(extra="forbid")

    status: Literal["ok", "degraded"] = "ok"
    model_version: str
    mlflow_run_id: str | None = None
    model_source: Literal["mlflow", "hub_registry", "fallback_baseline"]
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

        has_known = False
        for key, raw_val in value.items():
            if not math.isfinite(raw_val):
                raise ValueError(f"feature '{key}' must be a finite number")
            if (key in _NON_NEGATIVE_FEATURES or key.startswith(_NON_NEGATIVE_PREFIXES)) and (
                raw_val < 0.0
            ):
                raise ValueError(f"feature '{key}' must be >= 0 (got {raw_val})")
            if key == "relative_humidity_2m" and not (0.0 <= raw_val <= 100.0):
                raise ValueError(
                    f"feature 'relative_humidity_2m' must be in [0, 100] (got {raw_val})"
                )
            if key == "wind_direction_10m" and not (0.0 <= raw_val <= 360.0):
                raise ValueError(
                    f"feature 'wind_direction_10m' must be in [0, 360] (got {raw_val})"
                )
            if key in _KNOWN_FEATURES or key.startswith(_NON_NEGATIVE_PREFIXES):
                has_known = True

        if not has_known:
            raise ValueError("features must include at least one recognized feature key")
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
    mlflow_run_id: str | None = None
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
    """Manages MLflow / Hub Registry model loading with a deterministic CAMS/persistence fallback."""

    def __init__(self, model_dir: str | Path | None = None) -> None:
        self._mlflow_model: Any | None = None
        self._model_dir: Path = (
            Path(model_dir)
            if model_dir is not None
            else Path(os.getenv("MODEL_REGISTRY_DIR", str(DEFAULT_MODEL_DIR)))
        )
        self._registry_models: dict[tuple[str, int], RegistryModel] = {}
        self._fallback_version: str = os.getenv(
            "FALLBACK_MODEL_VERSION", "fallback-baseline-cams-persistence-v0.1"
        )
        self.model_source: Literal["mlflow", "hub_registry", "fallback_baseline"] = (
            "fallback_baseline"
        )
        self.model_version: str = os.getenv("MODEL_VERSION", self._fallback_version)
        self.mlflow_run_id: str | None = os.getenv("MLFLOW_RUN_ID") or None
        self.active_cities: list[str] = self._parse_active_cities()
        self.latest_data_utc: datetime = self._parse_latest_data_utc()
        self.load_from_env()

    @staticmethod
    def _parse_active_cities() -> list[str]:
        raw = os.getenv("ACTIVE_CITIES", "").strip()
        if raw:
            cities = [c.strip().lower() for c in raw.split(",") if c.strip()]
            if cities:
                return cities
        try:
            configured = [c.strip().lower() for c in active_city_ids() if c.strip()]
            if configured:
                return configured
        except Exception as exc:  # pragma: no cover - defensive fallback if config missing
            logger.warning(
                "Failed to load active cities from configs/cities.yaml (%s); defaulting to ['bangkok'].",
                exc,
            )
        return ["bangkok"]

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

    def _load_registry_models(self) -> None:
        """Preload available pickle-free RegistryModels from ``self._model_dir``."""
        self._registry_models.clear()
        if not self._model_dir.exists():
            return
        for city in self.active_cities:
            for horizon_h in (6, 24):
                try:
                    loaded = load_registry_model(self._model_dir, city, horizon_h)
                except Exception as exc:  # pragma: no cover - defensive against corrupt artifact
                    logger.warning(
                        "Failed to load registry model for %s +%dh from %s (%s).",
                        city,
                        horizon_h,
                        self._model_dir,
                        exc,
                    )
                    continue
                if loaded is not None:
                    self._registry_models[(city, horizon_h)] = loaded

    def _get_registry_model(self, city_id: str, horizon_h: int) -> RegistryModel | None:
        key = (city_id, int(horizon_h))
        if key in self._registry_models:
            return self._registry_models[key]
        if not self._model_dir.exists():
            return None
        try:
            loaded = load_registry_model(self._model_dir, city_id, int(horizon_h))
        except Exception as exc:  # pragma: no cover - defensive
            logger.warning(
                "Failed to load registry model for %s +%dh (%s).", city_id, horizon_h, exc
            )
            return None
        if loaded is not None:
            self._registry_models[key] = loaded
        return loaded

    def load_from_env(self) -> None:
        """Load MLflow model if MLFLOW_MODEL_URI is set, else Hub Registry models, else fallback."""
        self._load_registry_models()
        model_uri = os.getenv("MLFLOW_MODEL_URI", "").strip()
        if not model_uri:
            if self._registry_models:
                self._mlflow_model = None
                self.model_source = "hub_registry"
                first_model = next(iter(self._registry_models.values()))
                self.model_version = os.getenv("MODEL_VERSION", first_model.name)
                self.mlflow_run_id = first_model.metadata.get("mlflow_run_id") or None
            else:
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
            if self._registry_models:
                self._mlflow_model = None
                self.model_source = "hub_registry"
                first_model = next(iter(self._registry_models.values()))
                self.model_version = os.getenv("MODEL_VERSION", first_model.name)
                self.mlflow_run_id = first_model.metadata.get("mlflow_run_id") or None
            else:
                self._set_fallback()

    def _set_fallback(self) -> None:
        self._mlflow_model = None
        self.model_source = "fallback_baseline"
        self.model_version = os.getenv("MODEL_VERSION", self._fallback_version)
        self.mlflow_run_id = os.getenv("MLFLOW_RUN_ID") or None

    @staticmethod
    def _predict_fallback(horizon_h: Literal[6, 24], features: dict[str, float]) -> float:
        """Deterministic CAMS/persistence blend with bounded meteorological adjustment."""
        cams = features.get("cams_pm2_5_forecast")
        lag_1h = features.get(
            "pm2_5_current", features.get("pm2_5_lag_1h", features.get("pm2_5"))
        )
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

    def predict_with_metadata(
        self,
        city_id: str,
        horizon_h: Literal[6, 24],
        forecast_issue_time_utc: datetime,
        features: dict[str, float],
    ) -> tuple[float, str, str | None]:
        """Return ``(predicted_pm2_5, model_version, mlflow_run_id)`` with honest provenance."""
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
                return max(0.0, round(pred_val, 4)), self.model_version, self.mlflow_run_id
            except Exception as exc:
                logger.warning(
                    "MLflow model prediction failed (%s); using deterministic fallback baseline.",
                    exc,
                )
                return (
                    self._predict_fallback(horizon_h=horizon_h, features=features),
                    self._fallback_version,
                    None,
                )

        reg_model = self._get_registry_model(city_id, horizon_h)
        if reg_model is not None:
            try:
                import pandas as pd  # type: ignore[import-not-found]

                df = pd.DataFrame([features])
                raw_out = reg_model.predict(df)
                pred_val = float(raw_out[0])
                if not math.isfinite(pred_val):
                    raise ValueError(
                        f"Non-finite prediction returned by registry model {reg_model.name}: {pred_val}"
                    )
                reg_run_id = reg_model.metadata.get("mlflow_run_id")
                return (
                    max(0.0, round(pred_val, 4)),
                    reg_model.name,
                    str(reg_run_id) if reg_run_id else None,
                )
            except Exception as exc:
                logger.warning(
                    "Registry model %s prediction failed (%s); using deterministic fallback baseline.",
                    reg_model.name,
                    exc,
                )
                return (
                    self._predict_fallback(horizon_h=horizon_h, features=features),
                    self._fallback_version,
                    None,
                )

        fallback_pred = self._predict_fallback(horizon_h=horizon_h, features=features)
        if self.model_source == "fallback_baseline":
            return fallback_pred, self.model_version, self.mlflow_run_id
        return fallback_pred, self._fallback_version, None

    def predict(
        self,
        city_id: str,
        horizon_h: Literal[6, 24],
        forecast_issue_time_utc: datetime,
        features: dict[str, float],
    ) -> float:
        """Return non-negative PM2.5 forecast (ug/m3) from MLflow, registry, or fallback baseline."""
        pred, _, _ = self.predict_with_metadata(
            city_id=city_id,
            horizon_h=horizon_h,
            forecast_issue_time_utc=forecast_issue_time_utc,
            features=features,
        )
        return pred


_model_service: ModelService | None = None
_metrics = _MetricsRegistry()


def _get_model_service() -> ModelService:
    """Return the active ModelService, initializing lazily if lifespan has not run."""
    global _model_service
    if _model_service is None:
        _model_service = ModelService()
        app.state.model_service = _model_service
    return _model_service


@asynccontextmanager
async def lifespan(application: FastAPI) -> AsyncIterator[None]:
    """Initialize ModelService at FastAPI startup without side effects at module import time."""
    global _model_service
    if _model_service is None:
        _model_service = ModelService()
    application.state.model_service = _model_service
    yield


app = FastAPI(title="PM2.5 Forecast & Drift Ops API", version="0.1.0", lifespan=lifespan)


@app.middleware("http")
async def _metrics_middleware(
    request: Request,
    call_next: Callable[[Request], Awaitable[Response]],
) -> Response:
    """Record HTTP status counts for all endpoints, including 404 and 422 responses."""
    response = await call_next(request)
    _metrics.record_request(
        endpoint=request.url.path,
        method=request.method,
        status=response.status_code,
    )
    return response


@app.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    """Return service health and active model/MLflow metadata."""
    service = _get_model_service()
    return HealthResponse(
        status="ok",
        model_version=service.model_version,
        mlflow_run_id=service.mlflow_run_id,
        model_source=service.model_source,
        latest_data_utc=service.latest_data_utc,
        active_cities=service.active_cities,
    )


@app.post("/predict", response_model=PredictResponse)
def predict(payload: PredictRequest) -> PredictResponse:
    """Generate a validated +6h or +24h PM2.5 forecast with latency tracking."""
    service = _get_model_service()
    if payload.city_id not in service.active_cities:
        raise HTTPException(
            status_code=422,
            detail=(
                f"Unsupported city_id {payload.city_id!r}; "
                f"active cities: {service.active_cities}"
            ),
        )

    t0 = time.perf_counter()
    issue_time = (
        payload.forecast_issue_time_utc
        if payload.forecast_issue_time_utc is not None
        else datetime.now(UTC).replace(microsecond=0)
    )
    target_time = issue_time + timedelta(hours=payload.horizon_h)

    try:
        pred_pm2_5, model_version, mlflow_run_id = service.predict_with_metadata(
            city_id=payload.city_id,
            horizon_h=payload.horizon_h,
            forecast_issue_time_utc=issue_time,
            features=payload.features,
        )
    except Exception as exc:  # pragma: no cover - unexpected inference failure
        raise HTTPException(status_code=500, detail=f"Inference error: {exc}") from exc

    # Enforce strict non-negative clamp before classification and serialization.
    pred_pm2_5 = max(0.0, float(pred_pm2_5))
    latency_ms = round((time.perf_counter() - t0) * 1000.0, 4)

    _metrics.record_predict_latency(latency_ms)

    return PredictResponse(
        city_id=payload.city_id,
        horizon_h=payload.horizon_h,
        forecast_issue_time_utc=issue_time,
        target_time_utc=target_time,
        predicted_pm2_5=pred_pm2_5,
        aqi_category_th=classify_thai_pcd_aqi(pred_pm2_5),
        model_version=model_version,
        mlflow_run_id=mlflow_run_id,
        latency_ms=latency_ms,
    )


@app.get("/metrics")
def metrics() -> Response:
    """Expose lightweight Prometheus text exposition metrics."""
    return Response(
        content=_metrics.render_prometheus(),
        media_type="text/plain; version=0.0.4; charset=utf-8",
    )
