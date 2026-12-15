"""Optional non-blocking Level 3 ground-station calibration clients.

Provides:
- ``OpenAQv3Client``: queries OpenAQ API v3 using ``OPENAQ_API_KEY`` via ``X-API-Key``
  header, parses ``x-ratelimit-remaining`` / ``x-ratelimit-reset`` / ``x-ratelimit-used``
  headers, and constructs keyless AWS Open Data Archive URIs
  (``s3://openaq-data-archive/records/csv.gz/locationid={id}/year={year}/``).
- ``Air4ThaiClient``: fetches keyless Thai PCD Air4Thai hourly snapshots with timeout
  and TLS resilience, applying ``coerce_air4thai_sentinel`` (``-1 -> NaN``) so missing
  pollutant sentinels never corrupt calibration metrics.
"""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass
from typing import Any

import httpx
import numpy as np
import pandas as pd

from pm25_ops.ingestion.schemas import coerce_air4thai_sentinel

logger = logging.getLogger(__name__)

OPENAQ_V3_BASE_URL: str = "https://api.openaq.org/v3"
OPENAQ_V3_MAX_LIMIT: int = 1000
AIR4THAI_ENDPOINT_URL: str = "http://air4thai.pcd.go.th/services/getNewAQI_JSON.php"


@dataclass(frozen=True)
class RateLimitInfo:
    """Parsed OpenAQ API v3 rate-limit response headers."""

    remaining: int | None = None
    reset_seconds: int | None = None
    used: int | None = None


def build_openaq_s3_archive_uri(location_id: int | str, year: int) -> str:
    """Return the keyless OpenAQ AWS Open Data Archive S3 prefix URI."""
    loc = str(location_id).strip()
    if not loc:
        raise ValueError("location_id must be non-empty.")
    yr = int(year)
    if yr < 2000 or yr > 2100:
        raise ValueError(f"Invalid archive year: {year}")
    return f"s3://openaq-data-archive/records/csv.gz/locationid={loc}/year={yr}/"


def _parse_optional_int(value: str | None) -> int | None:
    if value is None:
        return None
    try:
        return int(float(value.strip()))
    except (ValueError, AttributeError):
        return None


def _empty_openaq_df() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "location_id": pd.Series(dtype="object"),
            "sensor_id": pd.Series(dtype="object"),
            "timestamp_utc": pd.Series(dtype="datetime64[ns, UTC]"),
            "pm2_5": pd.Series(dtype="float64"),
            "source": pd.Series(dtype="object"),
        }
    )


def _empty_air4thai_df() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "station_id": pd.Series(dtype="object"),
            "station_name": pd.Series(dtype="object"),
            "area": pd.Series(dtype="object"),
            "latitude": pd.Series(dtype="float64"),
            "longitude": pd.Series(dtype="float64"),
            "timestamp_utc": pd.Series(dtype="datetime64[ns, UTC]"),
            "pm2_5": pd.Series(dtype="float64"),
            "pm10": pd.Series(dtype="float64"),
            "carbon_monoxide": pd.Series(dtype="float64"),
            "nitrogen_dioxide": pd.Series(dtype="float64"),
            "ozone": pd.Series(dtype="float64"),
            "us_aqi": pd.Series(dtype="float64"),
            "source": pd.Series(dtype="object"),
        }
    )


class OpenAQv3Client:
    """Optional Level 3 OpenAQ API v3 client with X-API-Key auth and rate-limit awareness."""

    def __init__(
        self,
        *,
        api_key: str | None = None,
        base_url: str = OPENAQ_V3_BASE_URL,
        timeout_sec: float = 15.0,
        transport: httpx.BaseTransport | None = None,
        client: httpx.Client | None = None,
    ) -> None:
        self.api_key = api_key if api_key is not None else os.environ.get("OPENAQ_API_KEY", "").strip()
        self.base_url = base_url.rstrip("/")
        self.timeout_sec = float(timeout_sec)
        self.last_rate_limit: RateLimitInfo | None = None
        self._owns_client = client is None
        self._client = (
            client
            if client is not None
            else httpx.Client(timeout=self.timeout_sec, transport=transport)
        )

    def __enter__(self) -> OpenAQv3Client:
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.close()

    def close(self) -> None:
        if self._owns_client and self._client is not None:
            self._client.close()

    @staticmethod
    def build_openaq_s3_archive_uri(location_id: int | str, year: int) -> str:
        """Build keyless ``s3://openaq-data-archive/`` URI for bulk historical downloads."""
        return build_openaq_s3_archive_uri(location_id=location_id, year=year)

    def _headers(self) -> dict[str, str]:
        headers = {"Accept": "application/json"}
        if self.api_key:
            headers["X-API-Key"] = self.api_key
        return headers

    def _record_rate_limit(self, headers: httpx.Headers) -> RateLimitInfo:
        info = RateLimitInfo(
            remaining=_parse_optional_int(headers.get("x-ratelimit-remaining")),
            reset_seconds=_parse_optional_int(headers.get("x-ratelimit-reset")),
            used=_parse_optional_int(headers.get("x-ratelimit-used")),
        )
        self.last_rate_limit = info
        return info

    def fetch_latest_measurements(
        self,
        location_id: int | str,
        *,
        limit: int = OPENAQ_V3_MAX_LIMIT,
        non_blocking: bool = True,
    ) -> pd.DataFrame:
        """Fetch latest hourly PM2.5 readings for an OpenAQ v3 location.

        When ``non_blocking=True`` (default), missing API keys, HTTP errors, or timeouts
        log a warning and return an empty DataFrame so Level 3 calibration never blocks
        the core Open-Meteo pipeline.
        """
        if not self.api_key:
            msg = "OPENAQ_API_KEY is not set; skipping OpenAQ v3 request."
            if non_blocking:
                logger.warning(msg)
                return _empty_openaq_df()
            raise ValueError(msg)

        capped_limit = max(1, min(int(limit), OPENAQ_V3_MAX_LIMIT))
        url = f"{self.base_url}/locations/{location_id}/latest"

        try:
            response = self._client.get(
                url,
                headers=self._headers(),
                params={"limit": capped_limit},
            )
            rate_info = self._record_rate_limit(response.headers)
            if rate_info.remaining is not None and rate_info.remaining <= 0:
                logger.warning(
                    "OpenAQ v3 rate limit exhausted (reset in %ss).",
                    rate_info.reset_seconds,
                )
            response.raise_for_status()
            payload = response.json()
        except (httpx.HTTPError, ValueError) as exc:
            if non_blocking:
                logger.warning("OpenAQ v3 fetch failed for location %s: %s", location_id, exc)
                return _empty_openaq_df()
            raise

        results = payload.get("results", []) if isinstance(payload, dict) else []
        rows: list[dict[str, Any]] = []
        for item in results:
            if not isinstance(item, dict):
                continue
            dt_block = item.get("datetime")
            ts_raw = dt_block.get("utc") if isinstance(dt_block, dict) else dt_block
            val = item.get("value")
            if ts_raw is None:
                continue
            rows.append(
                {
                    "location_id": str(item.get("locationsId", location_id)),
                    "sensor_id": str(item.get("sensorsId", "")),
                    "timestamp_utc": pd.to_datetime(ts_raw, utc=True, errors="coerce"),
                    "pm2_5": float(val) if val is not None else np.nan,
                    "source": "openaq_v3",
                }
            )

        if not rows:
            return _empty_openaq_df()

        df = pd.DataFrame(rows)
        df = df.dropna(subset=["timestamp_utc"]).reset_index(drop=True)
        df["timestamp_utc"] = pd.to_datetime(df["timestamp_utc"], utc=True)
        return df


class Air4ThaiClient:
    """Optional keyless Thai PCD Air4Thai client with TLS/timeout resilience and -1 -> NaN coercion."""

    def __init__(
        self,
        *,
        endpoint_url: str = AIR4THAI_ENDPOINT_URL,
        timeout_sec: float = 15.0,
        verify_tls: bool = True,
        allow_tls_fallback: bool = True,
        transport: httpx.BaseTransport | None = None,
        client: httpx.Client | None = None,
    ) -> None:
        self.endpoint_url = endpoint_url
        self.timeout_sec = float(timeout_sec)
        self.verify_tls = bool(verify_tls)
        self.allow_tls_fallback = bool(allow_tls_fallback)
        self._transport = transport
        self._owns_client = client is None
        self._client = (
            client
            if client is not None
            else httpx.Client(
                timeout=self.timeout_sec,
                verify=self.verify_tls,
                transport=transport,
            )
        )

    def __enter__(self) -> Air4ThaiClient:
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.close()

    def close(self) -> None:
        if self._owns_client and self._client is not None:
            self._client.close()

    def _get_json(self) -> dict[str, Any]:
        try:
            response = self._client.get(self.endpoint_url)
            response.raise_for_status()
            data = response.json()
            return data if isinstance(data, dict) else {}
        except httpx.ConnectError as exc:
            if (
                self.allow_tls_fallback
                and self.verify_tls
                and self._transport is None
                and "ssl" in str(exc).lower()
            ):
                logger.warning(
                    "Air4Thai TLS verification failed (%s); retrying with verify=False.",
                    exc,
                )
                with httpx.Client(timeout=self.timeout_sec, verify=False) as fallback_client:
                    response = fallback_client.get(self.endpoint_url)
                    response.raise_for_status()
                    data = response.json()
                    return data if isinstance(data, dict) else {}
            raise

    def fetch_current_stations(
        self,
        *,
        non_blocking: bool = True,
    ) -> pd.DataFrame:
        """Fetch current Air4Thai station readings and coerce ``-1`` sentinels to ``NaN``."""
        try:
            payload = self._get_json()
        except (httpx.HTTPError, ValueError) as exc:
            if non_blocking:
                logger.warning("Air4Thai fetch failed (non-blocking): %s", exc)
                return _empty_air4thai_df()
            raise

        stations = payload.get("stations", [])
        if not isinstance(stations, list) or not stations:
            return _empty_air4thai_df()

        rows: list[dict[str, Any]] = []
        for st in stations:
            if not isinstance(st, dict):
                continue
            aqi_last = st.get("AQILast") or {}
            date_str = str(aqi_last.get("date", "")).strip()
            time_str = str(aqi_last.get("time", "")).strip()
            ts_utc = pd.NaT
            if date_str and time_str:
                raw_ts = pd.to_datetime(f"{date_str} {time_str}", errors="coerce")
                if not pd.isna(raw_ts):
                    ts_utc = raw_ts.tz_localize("Asia/Bangkok").tz_convert("UTC")

            def _nested_val(container: dict[str, Any], key: str, subkey: str = "value") -> Any:
                sub = container.get(key)
                if isinstance(sub, dict):
                    return sub.get(subkey)
                return sub

            rows.append(
                {
                    "station_id": str(st.get("stationID", "")),
                    "station_name": str(st.get("nameEN", st.get("nameTH", ""))),
                    "area": str(st.get("areaEN", st.get("areaTH", ""))),
                    "latitude": pd.to_numeric(st.get("lat"), errors="coerce"),
                    "longitude": pd.to_numeric(st.get("long"), errors="coerce"),
                    "timestamp_utc": ts_utc,
                    "pm2_5": _nested_val(aqi_last, "PM25", "value"),
                    "pm10": _nested_val(aqi_last, "PM10", "value"),
                    "carbon_monoxide": _nested_val(aqi_last, "CO", "value"),
                    "nitrogen_dioxide": _nested_val(aqi_last, "NO2", "value"),
                    "ozone": _nested_val(aqi_last, "O3", "value"),
                    "us_aqi": _nested_val(aqi_last, "AQI", "aqi"),
                    "source": "air4thai_pcd",
                }
            )

        if not rows:
            return _empty_air4thai_df()

        df = pd.DataFrame(rows)
        df["timestamp_utc"] = pd.to_datetime(df["timestamp_utc"], utc=True)
        # Coerce Thai PCD missing-value sentinel (-1 / "-1") to NaN before downstream use.
        df = coerce_air4thai_sentinel(
            df,
            columns=("pm2_5", "pm10", "carbon_monoxide", "nitrogen_dioxide", "ozone", "us_aqi"),
        )
        return df


__all__ = [
    "OPENAQ_V3_BASE_URL",
    "OPENAQ_V3_MAX_LIMIT",
    "AIR4THAI_ENDPOINT_URL",
    "RateLimitInfo",
    "build_openaq_s3_archive_uri",
    "coerce_air4thai_sentinel",
    "OpenAQv3Client",
    "Air4ThaiClient",
]
