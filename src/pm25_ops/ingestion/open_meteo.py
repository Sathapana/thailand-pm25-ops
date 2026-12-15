"""Keyless Open-Meteo HTTPX client with quarterly chunking, 1 req/s pacing,
exponential backoff on HTTP 429/5xx, and CLI for historical backfill or live polling.
"""

from __future__ import annotations

import argparse
import logging
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import TYPE_CHECKING, Any

import httpx
import pandas as pd

if TYPE_CHECKING:
    from pm25_ops.storage.duckdb_store import DuckDBStore

logger = logging.getLogger(__name__)

# Canonical variable lists (mirrored from pm25_ops.ingestion.schemas so this module
# remains importable for chunking/HTTP tests even when optional Pandera is absent).
AIR_QUALITY_VARIABLES: tuple[str, ...] = (
    "pm2_5",
    "pm10",
    "carbon_monoxide",
    "nitrogen_dioxide",
    "ozone",
    "us_aqi",
    "european_aqi",
)

AEROSOL_VARIABLES: tuple[str, ...] = (
    "aerosol_optical_depth",
    "dust",
)

WEATHER_VARIABLES: tuple[str, ...] = (
    "temperature_2m",
    "relative_humidity_2m",
    "precipitation",
    "wind_speed_10m",
    "wind_direction_10m",
    "boundary_layer_height",
    "surface_pressure",
)

# Verified keyless Open-Meteo endpoints (Section 2.1 of framing-dossier.md)
AIR_QUALITY_URL = "https://air-quality-api.open-meteo.com/v1/air-quality"
WEATHER_FORECAST_URL = "https://api.open-meteo.com/v1/forecast"
HISTORICAL_FORECAST_URL = "https://historical-forecast-api.open-meteo.com/v1/forecast"
ERA5_ARCHIVE_URL = "https://archive-api.open-meteo.com/v1/archive"

# Canonical city coordinates (Section 2.2 of framing-dossier.md)
DEFAULT_CITIES: dict[str, tuple[float, float]] = {
    "bangkok": (13.7563, 100.5018),
    "chiang_mai": (18.7883, 98.9853),
    "chiang_rai": (19.9105, 99.8406),
    "nan": (18.7756, 100.7730),
    "khon_kaen": (16.4322, 102.8236),
    "hat_yai": (7.0086, 100.4747),
    "rayong": (12.6814, 101.2816),
}

RETRYABLE_STATUS_CODES: frozenset[int] = frozenset({429, 500, 502, 503, 504})


def load_city_coordinates(config_path: str | Path | None = None) -> dict[str, tuple[float, float]]:
    """Load city coordinates from ``configs/cities.yaml`` if available, else defaults."""
    cities = dict(DEFAULT_CITIES)
    path = Path(config_path) if config_path is not None else Path("configs/cities.yaml")
    if not path.exists():
        return cities
    try:
        import yaml  # type: ignore[import-untyped]
    except ImportError:
        return cities

    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    entries = raw.get("cities", raw) if isinstance(raw, dict) else {}
    if isinstance(entries, dict):
        for city_id, meta in entries.items():
            if isinstance(meta, dict):
                lat = meta.get("lat", meta.get("latitude"))
                lon = meta.get("lon", meta.get("longitude"))
                if lat is not None and lon is not None:
                    cities[str(city_id).lower()] = (float(lat), float(lon))
    elif isinstance(entries, list):
        for meta in entries:
            if isinstance(meta, dict) and "id" in meta:
                lat = meta.get("lat", meta.get("latitude"))
                lon = meta.get("lon", meta.get("longitude"))
                if lat is not None and lon is not None:
                    cities[str(meta["id"]).lower()] = (float(lat), float(lon))
    return cities


def build_quarterly_chunks(
    end_date: date,
    total_days: int = 730,
) -> list[tuple[date, date]]:
    """Split *total_days* ending on *end_date* (inclusive) into contiguous chunks.

    For the standard 2-year backfill (``total_days=730``), returns exactly 8
    quarterly chunks of lengths ``[91, 91, 91, 91, 91, 91, 92, 92]`` days
    (``6 x 91 + 2 x 92 = 730``), matching ``research/quota_check.py``.
    """
    if total_days <= 0:
        raise ValueError("total_days must be a positive integer.")

    if total_days == 730:
        lengths = [91, 91, 91, 91, 91, 91, 92, 92]
    elif total_days <= 92:
        lengths = [total_days]
    else:
        n_chunks = max(1, round(total_days / 91.25))
        base, rem = divmod(total_days, n_chunks)
        lengths = [base] * (n_chunks - rem) + [base + 1] * rem

    start_cursor = end_date - timedelta(days=total_days - 1)
    chunks: list[tuple[date, date]] = []
    for length in lengths:
        chunk_end = start_cursor + timedelta(days=length - 1)
        chunks.append((start_cursor, chunk_end))
        start_cursor = chunk_end + timedelta(days=1)
    return chunks


@dataclass
class BackfillResult:
    city_id: str
    air_quality: pd.DataFrame
    historical_forecast: pd.DataFrame
    era5_archive: pd.DataFrame | None = None


class OpenMeteoClient:
    """Keyless HTTPX client for Open-Meteo AQ, Forecast, Historical Forecast, and ERA5."""

    def __init__(
        self,
        *,
        pace_sec: float = 1.0,
        max_retries: int = 5,
        backoff_base_sec: float = 1.0,
        timeout_sec: float = 30.0,
        transport: httpx.BaseTransport | None = None,
        client: httpx.Client | None = None,
        sleep_fn: Callable[[float], None] = time.sleep,
        monotonic_fn: Callable[[], float] = time.monotonic,
    ) -> None:
        self.pace_sec = max(0.0, float(pace_sec))
        self.max_retries = max(0, int(max_retries))
        self.backoff_base_sec = max(0.0, float(backoff_base_sec))
        self._sleep = sleep_fn
        self._monotonic = monotonic_fn
        self._last_request_ts: float | None = None
        self._owns_client = client is None
        self._client = (
            client
            if client is not None
            else httpx.Client(timeout=timeout_sec, transport=transport)
        )

    def __enter__(self) -> OpenMeteoClient:
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()

    def close(self) -> None:
        if self._owns_client and self._client is not None:
            self._client.close()

    def _pace(self) -> None:
        if self.pace_sec <= 0.0:
            self._last_request_ts = self._monotonic()
            return
        now = self._monotonic()
        if self._last_request_ts is not None:
            elapsed = now - self._last_request_ts
            remaining = self.pace_sec - elapsed
            if remaining > 0.0:
                self._sleep(remaining)
        self._last_request_ts = self._monotonic()

    def _get_json(self, url: str, params: Mapping[str, Any]) -> dict[str, Any]:
        attempt = 0
        while True:
            self._pace()
            try:
                response = self._client.get(url, params=params)
            except httpx.TransportError as exc:
                if attempt >= self.max_retries:
                    raise
                delay = self.backoff_base_sec * (2**attempt)
                logger.warning(
                    "Transport error on %s (%s); retrying in %.2fs (attempt %d/%d)",
                    url,
                    exc,
                    delay,
                    attempt + 1,
                    self.max_retries,
                )
                self._sleep(delay)
                attempt += 1
                continue

            if response.status_code in RETRYABLE_STATUS_CODES:
                if attempt >= self.max_retries:
                    response.raise_for_status()
                retry_after = response.headers.get("Retry-After")
                if retry_after is not None:
                    try:
                        delay = max(0.0, float(retry_after))
                    except ValueError:
                        delay = self.backoff_base_sec * (2**attempt)
                else:
                    delay = self.backoff_base_sec * (2**attempt)
                logger.warning(
                    "HTTP %d from %s; retrying in %.2fs (attempt %d/%d)",
                    response.status_code,
                    url,
                    delay,
                    attempt + 1,
                    self.max_retries,
                )
                self._sleep(delay)
                attempt += 1
                continue

            response.raise_for_status()
            return response.json()

    @staticmethod
    def _parse_hourly_payload(
        payload: Mapping[str, Any],
        *,
        city_id: str,
        source: str,
        variables: tuple[str, ...],
    ) -> pd.DataFrame:
        hourly = payload.get("hourly")
        if not isinstance(hourly, Mapping) or "time" not in hourly:
            raise ValueError(f"Open-Meteo response missing 'hourly.time' for {city_id} ({source}).")

        times = hourly["time"]
        data: dict[str, Any] = {
            "city_id": [city_id] * len(times),
            "source": [source] * len(times),
            "timestamp_utc": pd.to_datetime(times, utc=True),
        }
        for var in variables:
            values = hourly.get(var, [None] * len(times))
            data[var] = pd.to_numeric(pd.Series(values, dtype="object"), errors="coerce")
        return pd.DataFrame(data)

    def fetch_air_quality(
        self,
        *,
        city_id: str,
        lat: float,
        lon: float,
        start_date: date | None = None,
        end_date: date | None = None,
        past_days: int | None = None,
        forecast_days: int | None = None,
        domains: str = "cams_global",
        validate: bool = True,
    ) -> pd.DataFrame:
        params: dict[str, Any] = {
            "latitude": lat,
            "longitude": lon,
            "hourly": ",".join((*AIR_QUALITY_VARIABLES, *AEROSOL_VARIABLES)),
            "timezone": "UTC",
            "domains": domains,
        }
        if start_date is not None and end_date is not None:
            params["start_date"] = start_date.isoformat()
            params["end_date"] = end_date.isoformat()
        else:
            params["past_days"] = 2 if past_days is None else past_days
            params["forecast_days"] = 2 if forecast_days is None else forecast_days

        payload = self._get_json(AIR_QUALITY_URL, params)
        df = self._parse_hourly_payload(
            payload,
            city_id=city_id,
            source="open_meteo_aq",
            variables=(*AIR_QUALITY_VARIABLES, *AEROSOL_VARIABLES),
        )
        if validate:
            from pm25_ops.ingestion.schemas import AirQualitySchema

            return AirQualitySchema.validate(df)
        return df

    def fetch_weather_forecast(
        self,
        *,
        city_id: str,
        lat: float,
        lon: float,
        past_days: int = 2,
        forecast_days: int = 2,
        validate: bool = True,
    ) -> pd.DataFrame:
        params: dict[str, Any] = {
            "latitude": lat,
            "longitude": lon,
            "hourly": ",".join(WEATHER_VARIABLES),
            "timezone": "UTC",
            "past_days": past_days,
            "forecast_days": forecast_days,
        }
        payload = self._get_json(WEATHER_FORECAST_URL, params)
        df = self._parse_hourly_payload(
            payload,
            city_id=city_id,
            source="open_meteo_forecast",
            variables=WEATHER_VARIABLES,
        )
        if validate:
            from pm25_ops.ingestion.schemas import WeatherSchema

            return WeatherSchema.validate(df)
        return df

    def fetch_historical_forecast(
        self,
        *,
        city_id: str,
        lat: float,
        lon: float,
        start_date: date,
        end_date: date,
        validate: bool = True,
    ) -> pd.DataFrame:
        params: dict[str, Any] = {
            "latitude": lat,
            "longitude": lon,
            "hourly": ",".join(WEATHER_VARIABLES),
            "timezone": "UTC",
            "start_date": start_date.isoformat(),
            "end_date": end_date.isoformat(),
        }
        payload = self._get_json(HISTORICAL_FORECAST_URL, params)
        df = self._parse_hourly_payload(
            payload,
            city_id=city_id,
            source="open_meteo_historical_forecast",
            variables=WEATHER_VARIABLES,
        )
        if validate:
            from pm25_ops.ingestion.schemas import WeatherSchema

            return WeatherSchema.validate(df)
        return df

    def fetch_era5_archive(
        self,
        *,
        city_id: str,
        lat: float,
        lon: float,
        start_date: date,
        end_date: date,
        validate: bool = True,
    ) -> pd.DataFrame:
        params: dict[str, Any] = {
            "latitude": lat,
            "longitude": lon,
            "hourly": ",".join(WEATHER_VARIABLES),
            "timezone": "UTC",
            "start_date": start_date.isoformat(),
            "end_date": end_date.isoformat(),
        }
        payload = self._get_json(ERA5_ARCHIVE_URL, params)
        df = self._parse_hourly_payload(
            payload,
            city_id=city_id,
            source="open_meteo_era5",
            variables=WEATHER_VARIABLES,
        )
        if validate:
            from pm25_ops.ingestion.schemas import WeatherSchema

            return WeatherSchema.validate(df)
        return df

    def fetch_live_window(
        self,
        *,
        city_id: str,
        lat: float,
        lon: float,
        past_days: int = 2,
        forecast_days: int = 2,
        validate: bool = True,
    ) -> tuple[pd.DataFrame, pd.DataFrame]:
        """Fetch live 4-day rolling window (1.0 weighted call per endpoint)."""
        aq_df = self.fetch_air_quality(
            city_id=city_id,
            lat=lat,
            lon=lon,
            past_days=past_days,
            forecast_days=forecast_days,
            validate=validate,
        )
        wx_df = self.fetch_weather_forecast(
            city_id=city_id,
            lat=lat,
            lon=lon,
            past_days=past_days,
            forecast_days=forecast_days,
            validate=validate,
        )
        return aq_df, wx_df

    def backfill_city(
        self,
        *,
        city_id: str,
        lat: float,
        lon: float,
        days: int = 730,
        end_date: date | None = None,
        include_era5: bool = True,
        era5_lag_days: int = 6,
        store: DuckDBStore | None = None,
        parquet_dir: str | Path | None = None,
    ) -> BackfillResult:
        """Execute chunked historical backfill for AQ, Historical Forecast, and optional ERA5."""
        resolved_end = end_date or (datetime.now(UTC).date() - timedelta(days=1))
        chunks = build_quarterly_chunks(resolved_end, total_days=days)

        aq_frames: list[pd.DataFrame] = []
        hf_frames: list[pd.DataFrame] = []
        era5_frames: list[pd.DataFrame] = []

        # Respect ERA5 ~5-day publication lag on the most recent tail.
        era5_cutoff = datetime.now(UTC).date() - timedelta(days=era5_lag_days)

        for chunk_start, chunk_end in chunks:
            logger.info(
                "Backfilling %s chunk %s -> %s",
                city_id,
                chunk_start.isoformat(),
                chunk_end.isoformat(),
            )
            aq_frames.append(
                self.fetch_air_quality(
                    city_id=city_id,
                    lat=lat,
                    lon=lon,
                    start_date=chunk_start,
                    end_date=chunk_end,
                    validate=False,
                )
            )
            hf_frames.append(
                self.fetch_historical_forecast(
                    city_id=city_id,
                    lat=lat,
                    lon=lon,
                    start_date=chunk_start,
                    end_date=chunk_end,
                    validate=False,
                )
            )
            if include_era5 and chunk_start <= era5_cutoff:
                era5_end = min(chunk_end, era5_cutoff)
                era5_frames.append(
                    self.fetch_era5_archive(
                        city_id=city_id,
                        lat=lat,
                        lon=lon,
                        start_date=chunk_start,
                        end_date=era5_end,
                        validate=False,
                    )
                )

        from pm25_ops.ingestion.schemas import AirQualitySchema, WeatherSchema

        aq_df = (
            pd.concat(aq_frames, ignore_index=True)
            .drop_duplicates(subset=["city_id", "source", "timestamp_utc"], keep="last")
            .sort_values("timestamp_utc")
            .reset_index(drop=True)
        )
        aq_df = AirQualitySchema.validate(aq_df)

        hf_df = (
            pd.concat(hf_frames, ignore_index=True)
            .drop_duplicates(subset=["city_id", "source", "timestamp_utc"], keep="last")
            .sort_values("timestamp_utc")
            .reset_index(drop=True)
        )
        hf_df = WeatherSchema.validate(hf_df)

        era5_df: pd.DataFrame | None = None
        if include_era5 and era5_frames:
            era5_df = (
                pd.concat(era5_frames, ignore_index=True)
                .drop_duplicates(subset=["city_id", "source", "timestamp_utc"], keep="last")
                .sort_values("timestamp_utc")
                .reset_index(drop=True)
            )
            era5_df = WeatherSchema.validate(era5_df)

        if store is not None:
            store.upsert_air_quality(aq_df, validate=False)
            store.upsert_weather(hf_df, validate=False)
            if era5_df is not None:
                store.upsert_weather(era5_df, validate=False)
            if parquet_dir is not None:
                store.export_partitioned_parquet("air_quality_hourly", parquet_dir)
                store.export_partitioned_parquet("weather_hourly", parquet_dir)

        return BackfillResult(
            city_id=city_id,
            air_quality=aq_df,
            historical_forecast=hf_df,
            era5_archive=era5_df,
        )


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m pm25_ops.ingestion.open_meteo",
        description="Keyless Open-Meteo AQ + Weather backfill and live polling CLI.",
    )
    parser.add_argument(
        "--city",
        default="bangkok",
        help="City identifier (e.g. bangkok, chiang_mai) defined in configs/cities.yaml.",
    )
    parser.add_argument(
        "--days",
        type=int,
        default=730,
        help="Number of days for historical backfill (default: 730 = 6x91 + 2x92).",
    )
    parser.add_argument(
        "--pace-sec",
        type=float,
        default=1.0,
        help="Minimum seconds between HTTP requests (default: 1.0 req/s).",
    )
    parser.add_argument(
        "--mode",
        choices=("backfill", "live"),
        default="backfill",
        help="Run a chunked historical backfill or a 4-day live polling window.",
    )
    parser.add_argument(
        "--db-path",
        default="data/pm25_ops.duckdb",
        help="Path to DuckDB database file (default: data/pm25_ops.duckdb).",
    )
    parser.add_argument(
        "--parquet-dir",
        default="data/parquet",
        help="Output directory for Hive-partitioned Parquet export.",
    )
    parser.add_argument(
        "--config",
        default="configs/cities.yaml",
        help="Optional path to cities YAML configuration.",
    )
    parser.add_argument(
        "--skip-era5",
        action="store_true",
        help="Skip diagnostic ERA5 Archive backfill.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    args = _build_arg_parser().parse_args(argv)
    cities = load_city_coordinates(args.config)
    city_key = args.city.lower()
    if city_key not in cities:
        raise SystemExit(
            f"Unknown city '{args.city}'. Available cities: {sorted(cities)}."
        )
    lat, lon = cities[city_key]

    from pm25_ops.storage.duckdb_store import DuckDBStore

    with OpenMeteoClient(pace_sec=args.pace_sec) as client, DuckDBStore(args.db_path) as store:
        if args.mode == "live":
            aq_df, wx_df = client.fetch_live_window(city_id=city_key, lat=lat, lon=lon)
            aq_n = store.upsert_air_quality(aq_df, validate=False)
            wx_n = store.upsert_weather(wx_df, validate=False)
            store.export_partitioned_parquet("air_quality_hourly", args.parquet_dir)
            store.export_partitioned_parquet("weather_hourly", args.parquet_dir)
            logger.info(
                "Live window persisted for %s: aq=%d rows, weather_forecast=%d rows",
                city_key,
                aq_n,
                wx_n,
            )
        else:
            result = client.backfill_city(
                city_id=city_key,
                lat=lat,
                lon=lon,
                days=args.days,
                include_era5=not args.skip_era5,
                store=store,
                parquet_dir=args.parquet_dir,
            )
            logger.info(
                "Backfill complete for %s: aq=%d rows, historical_forecast=%d rows, era5=%d rows",
                city_key,
                len(result.air_quality),
                len(result.historical_forecast),
                0 if result.era5_archive is None else len(result.era5_archive),
            )
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
