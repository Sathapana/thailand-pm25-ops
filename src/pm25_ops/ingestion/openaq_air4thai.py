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
import re
import ssl
from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path
from typing import Any

import httpx
import numpy as np
import pandas as pd

from pm25_ops.ingestion.schemas import coerce_air4thai_sentinel

logger = logging.getLogger(__name__)

OPENAQ_V3_BASE_URL: str = "https://api.openaq.org/v3"
OPENAQ_V3_MAX_LIMIT: int = 1000
OPENAQ_PM25_PARAMETER_ID: int = 2
OPENAQ_ARCHIVE_HTTPS_BASE: str = "https://openaq-data-archive.s3.amazonaws.com"
AIR4THAI_ENDPOINT_URL: str = "http://air4thai.pcd.go.th/services/getNewAQI_JSON.php"
# Keyless hourly history endpoint. Verified 2026-12-15: accepts comma-separated
# station IDs, returns local (Asia/Bangkok) "DATETIMEDATA" stamps, and only
# retains roughly the last 75 days.
AIR4THAI_HISTORY_URL: str = "http://air4thai.com/forweb/getHistoryData.php"
AIR4THAI_HISTORY_MAX_CHUNK_DAYS: int = 31
AIR4THAI_CA_BUNDLE_ENV: str = "AIR4THAI_CA_BUNDLE"
_AIR4THAI_STATION_ID_RE = re.compile(r"[A-Za-z0-9_]{1,16}")
STATION_SOURCE_AIR4THAI: str = "air4thai"
STATION_SOURCE_OPENAQ: str = "openaq_archive"


def empty_station_pm25_df() -> pd.DataFrame:
    """Return an empty long-format station PM2.5 frame with canonical dtypes."""
    return pd.DataFrame(
        {
            "station_id": pd.Series(dtype="object"),
            "source": pd.Series(dtype="object"),
            "timestamp_utc": pd.Series(dtype="datetime64[ns, UTC]"),
            "pm2_5": pd.Series(dtype="float64"),
        }
    )


def _localize_bangkok(naive: pd.Series) -> pd.Series:
    """Interpret naive local timestamps as Asia/Bangkok (UTC+7, no DST) and return UTC."""
    ts = pd.to_datetime(naive, errors="coerce")
    try:
        return ts.dt.tz_localize("Asia/Bangkok").dt.tz_convert("UTC")
    except Exception:  # pragma: no cover - Windows without tzdata
        return (ts - pd.Timedelta(hours=7)).dt.tz_localize("UTC")


def parse_air4thai_history(payload: dict[str, Any], *, param: str = "PM25") -> pd.DataFrame:
    """Parse an Air4Thai ``getHistoryData.php`` payload into long station rows.

    Missing sentinels (``-1``, ``None``, non-numeric strings) become ``NaN``.
    """
    stations = payload.get("stations") if isinstance(payload, dict) else None
    if not isinstance(stations, list):
        return empty_station_pm25_df()

    frames: list[pd.DataFrame] = []
    for st in stations:
        if not isinstance(st, dict):
            continue
        records = st.get("data") or []
        if not isinstance(records, list) or not records:
            continue
        df = pd.DataFrame.from_records([r for r in records if isinstance(r, dict)])
        if "DATETIMEDATA" not in df.columns:
            continue
        values = df[param] if param in df.columns else pd.Series(np.nan, index=df.index)
        frames.append(
            pd.DataFrame(
                {
                    "station_id": str(st.get("stationID", "")).strip(),
                    "source": STATION_SOURCE_AIR4THAI,
                    "timestamp_utc": _localize_bangkok(df["DATETIMEDATA"]),
                    "pm2_5": pd.to_numeric(values, errors="coerce"),
                }
            )
        )

    if not frames:
        return empty_station_pm25_df()
    out = pd.concat(frames, ignore_index=True)
    out = out.dropna(subset=["timestamp_utc"])
    out = out[out["station_id"] != ""]
    out = coerce_air4thai_sentinel(out, columns=("pm2_5",))
    out["timestamp_utc"] = pd.to_datetime(out["timestamp_utc"], utc=True)
    return out.reset_index(drop=True)


def parse_openaq_archive_csv(raw: bytes | str, *, location_id: int | str) -> pd.DataFrame:
    """Parse one OpenAQ archive ``location-<id>-<yyyymmdd>.csv.gz`` file to PM2.5 rows.

    Multiple PM2.5 sensors at one location are averaged per hour.
    """
    import gzip
    import io

    data = raw
    if isinstance(data, bytes) and data[:2] == b"\x1f\x8b":
        data = gzip.decompress(data)
    text = data.decode("utf-8") if isinstance(data, bytes) else data
    if not text.strip():
        return empty_station_pm25_df()

    df = pd.read_csv(io.StringIO(text))
    required = {"datetime", "parameter", "value"}
    if not required.issubset(df.columns):
        return empty_station_pm25_df()
    df = df[df["parameter"].astype(str).str.lower() == "pm25"]
    if df.empty:
        return empty_station_pm25_df()

    out = pd.DataFrame(
        {
            "station_id": str(location_id),
            "source": STATION_SOURCE_OPENAQ,
            "timestamp_utc": pd.to_datetime(df["datetime"], utc=True, errors="coerce"),
            "pm2_5": pd.to_numeric(df["value"], errors="coerce"),
        }
    ).dropna(subset=["timestamp_utc"])
    out.loc[out["pm2_5"] < 0, "pm2_5"] = np.nan
    out = (
        out.groupby(["station_id", "source", "timestamp_utc"], as_index=False)["pm2_5"]
        .mean()
    )
    out["timestamp_utc"] = pd.to_datetime(out["timestamp_utc"], utc=True)
    return out


def fetch_openaq_archive_pm25(
    location_id: int | str,
    start_date: date,
    end_date: date,
    *,
    client: httpx.Client | None = None,
    timeout_sec: float = 30.0,
) -> pd.DataFrame:
    """Download daily OpenAQ archive files over keyless HTTPS and return PM2.5 rows.

    Days with no file (HTTP 403/404) are skipped; the archive has gaps.
    """
    if end_date < start_date:
        raise ValueError("end_date must be >= start_date")
    owns = client is None
    http = client or httpx.Client(timeout=timeout_sec, follow_redirects=True)
    frames: list[pd.DataFrame] = []
    try:
        day = start_date
        while day <= end_date:
            key = (
                f"records/csv.gz/locationid={location_id}/year={day.year}/"
                f"month={day.month:02d}/location-{location_id}-{day:%Y%m%d}.csv.gz"
            )
            try:
                resp = http.get(f"{OPENAQ_ARCHIVE_HTTPS_BASE}/{key}")
                if resp.status_code in (403, 404):
                    day += timedelta(days=1)
                    continue
                resp.raise_for_status()
                frames.append(parse_openaq_archive_csv(resp.content, location_id=location_id))
            except httpx.HTTPError as exc:
                logger.warning("OpenAQ archive fetch failed for %s: %s", key, exc)
            day += timedelta(days=1)
    finally:
        if owns:
            http.close()

    frames = [f for f in frames if not f.empty]
    if not frames:
        return empty_station_pm25_df()
    return pd.concat(frames, ignore_index=True)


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

    def find_pm25_locations(
        self,
        latitude: float,
        longitude: float,
        *,
        radius_m: int = 10_000,
        limit: int = 50,
    ) -> pd.DataFrame:
        """List OpenAQ v3 locations measuring PM2.5 within ``radius_m`` (requires API key).

        Used once per city to map Air4Thai monitors to OpenAQ location IDs for
        the keyless multi-year archive backfill.
        """
        if not self.api_key:
            raise ValueError("OPENAQ_API_KEY is not set; location discovery needs a free key.")
        response = self._client.get(
            f"{self.base_url}/locations",
            headers=self._headers(),
            params={
                "coordinates": f"{latitude:.5f},{longitude:.5f}",
                "radius": int(min(max(radius_m, 1), 25_000)),
                "parameters_id": OPENAQ_PM25_PARAMETER_ID,
                "limit": int(min(max(limit, 1), OPENAQ_V3_MAX_LIMIT)),
            },
        )
        self._record_rate_limit(response.headers)
        response.raise_for_status()
        results = response.json().get("results", [])
        rows = []
        for item in results if isinstance(results, list) else []:
            if not isinstance(item, dict):
                continue
            coords = item.get("coordinates") or {}
            provider = item.get("provider") or {}
            rows.append(
                {
                    "location_id": item.get("id"),
                    "name": item.get("name"),
                    "provider": provider.get("name") if isinstance(provider, dict) else provider,
                    "latitude": coords.get("latitude"),
                    "longitude": coords.get("longitude"),
                    "distance_m": item.get("distance"),
                    "datetime_first": (item.get("datetimeFirst") or {}).get("utc"),
                    "datetime_last": (item.get("datetimeLast") or {}).get("utc"),
                }
            )
        return pd.DataFrame(rows)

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


def _build_air4thai_tls_verify(
    verify_tls: bool,
    ca_bundle: str | None,
) -> bool | ssl.SSLContext:
    """Resolve ``httpx.Client(verify=...)`` for Air4Thai, honoring ``AIR4THAI_CA_BUNDLE``."""
    if not verify_tls:
        return False
    if not ca_bundle:
        return True
    bundle_path = Path(ca_bundle)
    if not bundle_path.exists():
        raise FileNotFoundError(
            f"{AIR4THAI_CA_BUNDLE_ENV} path does not exist: {bundle_path}"
        )
    if bundle_path.is_dir():
        return ssl.create_default_context(capath=str(bundle_path))
    return ssl.create_default_context(cafile=str(bundle_path))


def _is_tls_error(exc: BaseException) -> bool:
    """Return True if a connection error stems from TLS/certificate verification."""
    msg = str(exc).lower()
    return (
        isinstance(exc.__cause__, ssl.SSLError)
        or isinstance(exc.__context__, ssl.SSLError)
        or "ssl" in msg
        or "certificate" in msg
        or "tls" in msg
    )


class Air4ThaiClient:
    """Optional keyless Thai PCD Air4Thai client with TLS/timeout resilience and -1 -> NaN coercion."""

    def __init__(
        self,
        *,
        endpoint_url: str = AIR4THAI_ENDPOINT_URL,
        timeout_sec: float = 15.0,
        verify_tls: bool = True,
        allow_tls_fallback: bool = True,
        ca_bundle: str | os.PathLike[str] | None = None,
        transport: httpx.BaseTransport | None = None,
        client: httpx.Client | None = None,
    ) -> None:
        self.endpoint_url = endpoint_url
        self.timeout_sec = float(timeout_sec)
        self.verify_tls = bool(verify_tls)
        self.allow_tls_fallback = bool(allow_tls_fallback)
        resolved_bundle = (
            os.fspath(ca_bundle).strip()
            if ca_bundle is not None
            else os.environ.get(AIR4THAI_CA_BUNDLE_ENV, "").strip()
        )
        self.ca_bundle: str | None = resolved_bundle or None
        self._transport = transport
        self._owns_client = client is None
        if not self.verify_tls:
            logger.warning(
                "Air4ThaiClient initialized with verify_tls=False; TLS verification is disabled. "
                "Set %s to a custom CA bundle PEM to verify TLS securely.",
                AIR4THAI_CA_BUNDLE_ENV,
            )
        verify_setting = _build_air4thai_tls_verify(self.verify_tls, self.ca_bundle)
        self._client = (
            client
            if client is not None
            else httpx.Client(
                timeout=self.timeout_sec,
                verify=verify_setting,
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
                and _is_tls_error(exc)
            ):
                logger.warning(
                    "Air4Thai TLS verification failed (%s); falling back to insecure verify=False. "
                    "Set %s to a custom CA bundle PEM to verify TLS securely.",
                    exc,
                    AIR4THAI_CA_BUNDLE_ENV,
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
        """Fetch current Air4Thai station readings and coerce ``-1`` sentinels to ``NaN``.

        Note: the snapshot's ``AQILast.PM25`` (returned here as ``pm2_5``) is the
        24-hour mean ending at the stamped hour (the Thai AQI basis), not an hourly
        value. Verified 2026-12-15 against ``fetch_history``. Use ``fetch_history``
        for the hourly forecast target.
        """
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

    def fetch_history(
        self,
        station_ids: list[str] | tuple[str, ...],
        start_date: date,
        end_date: date,
        *,
        history_url: str = AIR4THAI_HISTORY_URL,
        non_blocking: bool = True,
    ) -> pd.DataFrame:
        """Fetch hourly PM2.5 history for Air4Thai stations (keyless, ~75-day retention).

        One request per station per chunk of at most ``AIR4THAI_HISTORY_MAX_CHUNK_DAYS``
        days: the server does not URL-decode ``%2C``, so comma-joined IDs fail, and it
        builds SQL from the raw ID, so IDs must be plain alphanumerics. Timestamps are
        converted from Asia/Bangkok to UTC.
        """
        ids = [str(s).strip() for s in station_ids if str(s).strip()]
        invalid = [s for s in ids if not _AIR4THAI_STATION_ID_RE.fullmatch(s)]
        if invalid:
            raise ValueError(f"Invalid Air4Thai station IDs (expected alphanumerics): {invalid}")
        if not ids or end_date < start_date:
            return empty_station_pm25_df()

        frames: list[pd.DataFrame] = []
        fallback_client: httpx.Client | None = None

        def _get(params: dict[str, str]) -> httpx.Response:
            # The history host 301-redirects to HTTPS and serves an incomplete chain
            # (Let's Encrypt YR1 leaf with Sectigo intermediates), which OpenSSL/certifi
            # reject while Windows patches it via AIA. Same policy as the snapshot
            # client: read-only public data, no credentials, retry once unverified.
            nonlocal fallback_client
            if fallback_client is not None:
                return fallback_client.get(history_url, params=params, follow_redirects=True)
            try:
                return self._client.get(history_url, params=params, follow_redirects=True)
            except httpx.ConnectError as exc:
                if not (
                    self.allow_tls_fallback
                    and self.verify_tls
                    and self._transport is None
                    and _is_tls_error(exc)
                ):
                    raise
                logger.warning(
                    "Air4Thai history TLS verification failed (%s); falling back to insecure "
                    "verify=False. Set %s to a custom CA bundle PEM to verify TLS securely.",
                    exc,
                    AIR4THAI_CA_BUNDLE_ENV,
                )
                fallback_client = httpx.Client(timeout=self.timeout_sec, verify=False)
                return fallback_client.get(history_url, params=params, follow_redirects=True)

        try:
            for station_id in ids:
                chunk_start = start_date
                while chunk_start <= end_date:
                    chunk_end = min(
                        end_date,
                        chunk_start + timedelta(days=AIR4THAI_HISTORY_MAX_CHUNK_DAYS - 1),
                    )
                    params = {
                        "stationID": station_id,
                        "param": "PM25",
                        "type": "hr",
                        "sdate": chunk_start.isoformat(),
                        "edate": chunk_end.isoformat(),
                        "stime": "00",
                        "etime": "23",
                    }
                    try:
                        response = _get(params)
                        response.raise_for_status()
                        payload = response.json()
                        if isinstance(payload, dict) and payload.get("result") != "OK":
                            raise ValueError(f"Air4Thai returned error: {payload.get('error')!r}")
                        frames.append(parse_air4thai_history(payload))
                    except (httpx.HTTPError, ValueError) as exc:
                        if not non_blocking:
                            raise
                        logger.warning(
                            "Air4Thai history fetch failed for %s %s..%s (non-blocking): %s",
                            station_id,
                            chunk_start,
                            chunk_end,
                            str(exc)[:200],
                        )
                    chunk_start = chunk_end + timedelta(days=1)
        finally:
            if fallback_client is not None:
                fallback_client.close()
        frames = [f for f in frames if not f.empty]
        if not frames:
            return empty_station_pm25_df()
        return pd.concat(frames, ignore_index=True)


__all__ = [
    "OPENAQ_V3_BASE_URL",
    "OPENAQ_V3_MAX_LIMIT",
    "AIR4THAI_ENDPOINT_URL",
    "AIR4THAI_HISTORY_URL",
    "AIR4THAI_CA_BUNDLE_ENV",
    "OPENAQ_ARCHIVE_HTTPS_BASE",
    "STATION_SOURCE_AIR4THAI",
    "STATION_SOURCE_OPENAQ",
    "RateLimitInfo",
    "build_openaq_s3_archive_uri",
    "coerce_air4thai_sentinel",
    "empty_station_pm25_df",
    "fetch_openaq_archive_pm25",
    "parse_air4thai_history",
    "parse_openaq_archive_csv",
    "OpenAQv3Client",
    "Air4ThaiClient",
]
