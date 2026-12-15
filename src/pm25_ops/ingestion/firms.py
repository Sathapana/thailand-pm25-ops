"""NASA FIRMS satellite fire detections (VIIRS NOAA-20 + MODIS) for emission-source features.

Two feeds, one satellite set so training and live scoring see the same sensors:

- **Live (keyless)**: FIRMS publishes rolling 7-day Southeast Asia CSVs for VIIRS NOAA-20
  and MODIS. The hourly job reads these; feature windows need at most ~60 hours.
- **History (free MAP_KEY)**: the FIRMS area API (``/api/area/csv/<key>/<source>/<bbox>/
  <days>/<date>``, at most 5 days per call). Standard Product (``*_SP``) is used up to
  its last available date, Near-Real-Time (``*_NRT``) after that, so a fire is never
  counted twice. Register a key at https://firms.modaps.eosdis.nasa.gov/api/map_key/
  and export it as ``FIRMS_MAP_KEY``.

Detections are stored with the satellite label (``VIIRS_NOAA20`` / ``MODIS``), not the
processing level, so the 7-day feed and the API collapse onto one row per detection.

CLI usage:
    python -m pm25_ops.ingestion.firms live
    FIRMS_MAP_KEY=... python -m pm25_ops.ingestion.firms backfill --days 730
"""

from __future__ import annotations

import argparse
import io
import logging
import os
import time
from collections.abc import Sequence
from datetime import UTC, date, datetime, timedelta

import httpx
import pandas as pd

logger = logging.getLogger(__name__)

FIRMS_BASE_URL: str = "https://firms.modaps.eosdis.nasa.gov"
# west, south, east, north: Myanmar, Thailand, Laos, Cambodia and western Vietnam.
DEFAULT_BBOX: tuple[float, float, float, float] = (92.0, 5.0, 110.0, 24.0)
FIRMS_API_MAX_DAY_RANGE: int = 5

# satellite label -> (keyless 7-day Southeast Asia CSV path, NRT API source, SP API source)
FIRMS_SATELLITES: dict[str, tuple[str, str, str]] = {
    "VIIRS_NOAA20": (
        "/data/active_fire/noaa-20-viirs-c2/csv/J1_VIIRS_C2_SouthEast_Asia_7d.csv",
        "VIIRS_NOAA20_NRT",
        "VIIRS_NOAA20_SP",
    ),
    "MODIS": (
        "/data/active_fire/modis-c6.1/csv/MODIS_C6_1_SouthEast_Asia_7d.csv",
        "MODIS_NRT",
        "MODIS_SP",
    ),
}
DEFAULT_SATELLITES: tuple[str, ...] = tuple(FIRMS_SATELLITES)


def empty_hotspot_df() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "source": pd.Series(dtype="object"),
            "latitude": pd.Series(dtype="float64"),
            "longitude": pd.Series(dtype="float64"),
            "acq_time_utc": pd.Series(dtype="datetime64[ns, UTC]"),
            "frp": pd.Series(dtype="float64"),
            "confidence": pd.Series(dtype="object"),
            "daynight": pd.Series(dtype="object"),
        }
    )


def parse_firms_csv(
    text: str,
    *,
    satellite: str,
    bbox: tuple[float, float, float, float] = DEFAULT_BBOX,
) -> pd.DataFrame:
    """Parse a FIRMS CSV (7-day feed or area API) into canonical hotspot rows.

    ``acq_date`` + ``acq_time`` (HHMM, UTC, sometimes without leading zeros) become
    ``acq_time_utc``. Rows outside ``bbox`` are dropped.
    """
    if not text or not text.strip() or "latitude" not in text.splitlines()[0]:
        return empty_hotspot_df()
    df = pd.read_csv(io.StringIO(text), dtype={"acq_time": str, "confidence": str})
    if df.empty:
        return empty_hotspot_df()
    west, south, east, north = bbox
    df = df[
        df["latitude"].between(south, north) & df["longitude"].between(west, east)
    ]
    hhmm = df["acq_time"].astype(str).str.strip().str.zfill(4)
    acq = pd.to_datetime(
        df["acq_date"].astype(str) + " " + hhmm.str[:2] + ":" + hhmm.str[2:],
        format="%Y-%m-%d %H:%M",
        utc=True,
        errors="coerce",
    )
    out = pd.DataFrame(
        {
            "source": satellite,
            "latitude": df["latitude"].astype(float),
            "longitude": df["longitude"].astype(float),
            "acq_time_utc": acq,
            "frp": pd.to_numeric(df.get("frp"), errors="coerce"),
            "confidence": df.get("confidence", pd.Series(index=df.index, dtype=str)).astype(str),
            "daynight": df.get("daynight", pd.Series(index=df.index, dtype=str)).astype(str),
        }
    )
    return out.dropna(subset=["acq_time_utc"]).reset_index(drop=True)


def is_low_confidence(confidence: pd.Series) -> pd.Series:
    """VIIRS reports l/n/h (or low/nominal/high); MODIS reports 0-100. Low = 'l'/'low' or < 30."""
    text = confidence.astype(str).str.strip().str.lower()
    numeric = pd.to_numeric(text, errors="coerce")
    return text.isin({"l", "low"}) | (numeric < 30)


class FirmsClient:
    """Keyless 7-day feeds plus the MAP_KEY area API, with polite pacing."""

    def __init__(
        self,
        *,
        map_key: str | None = None,
        base_url: str = FIRMS_BASE_URL,
        timeout_sec: float = 90.0,
        pace_sec: float = 0.5,
        client: httpx.Client | None = None,
    ) -> None:
        self.map_key = map_key if map_key is not None else os.environ.get("FIRMS_MAP_KEY", "").strip()
        self.base_url = base_url.rstrip("/")
        self.pace_sec = float(pace_sec)
        self._owns_client = client is None
        self._client = client or httpx.Client(timeout=timeout_sec, follow_redirects=True)
        self._last_request = 0.0

    def __enter__(self) -> FirmsClient:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def close(self) -> None:
        if self._owns_client:
            self._client.close()

    def _get_text(self, path: str) -> str:
        wait = self.pace_sec - (time.monotonic() - self._last_request)
        if wait > 0:
            time.sleep(wait)
        self._last_request = time.monotonic()
        response = self._client.get(f"{self.base_url}{path}")
        response.raise_for_status()
        return response.text

    def fetch_recent(
        self,
        satellites: Sequence[str] = DEFAULT_SATELLITES,
        *,
        bbox: tuple[float, float, float, float] = DEFAULT_BBOX,
        non_blocking: bool = True,
    ) -> pd.DataFrame:
        """Keyless rolling 7-day detections for the region."""
        frames: list[pd.DataFrame] = []
        for sat in satellites:
            feed_path = FIRMS_SATELLITES[sat][0]
            try:
                frames.append(parse_firms_csv(self._get_text(feed_path), satellite=sat, bbox=bbox))
            except (httpx.HTTPError, ValueError) as exc:
                if not non_blocking:
                    raise
                logger.warning("FIRMS 7-day feed failed for %s (non-blocking): %s", sat, exc)
        frames = [f for f in frames if not f.empty]
        return pd.concat(frames, ignore_index=True) if frames else empty_hotspot_df()

    def data_availability(self) -> dict[str, tuple[date, date]]:
        """Return ``{api_source: (min_date, max_date)}`` from the FIRMS availability endpoint."""
        self._require_key()
        text = self._get_text(f"/api/data_availability/csv/{self.map_key}/all")
        df = pd.read_csv(io.StringIO(text))
        return {
            str(r.data_id): (
                pd.Timestamp(r.min_date).date(),
                pd.Timestamp(r.max_date).date(),
            )
            for r in df.itertuples()
        }

    def fetch_history(
        self,
        start_date: date,
        end_date: date,
        satellites: Sequence[str] = DEFAULT_SATELLITES,
        *,
        bbox: tuple[float, float, float, float] = DEFAULT_BBOX,
    ) -> pd.DataFrame:
        """Area-API history: Standard Product up to its last date, NRT afterwards."""
        self._require_key()
        availability = self.data_availability()
        area = ",".join(f"{v:g}" for v in bbox)
        frames: list[pd.DataFrame] = []
        for sat in satellites:
            _, nrt_source, sp_source = FIRMS_SATELLITES[sat]
            sp_last = availability.get(sp_source, (None, date.min))[1]
            for source, s0, s1 in (
                (sp_source, start_date, min(end_date, sp_last)),
                (nrt_source, max(start_date, sp_last + timedelta(days=1)), end_date),
            ):
                if source not in availability or s0 > s1:
                    continue
                s0 = max(s0, availability[source][0])
                day = s0
                while day <= s1:
                    span = min(FIRMS_API_MAX_DAY_RANGE, (s1 - day).days + 1)
                    path = f"/api/area/csv/{self.map_key}/{source}/{area}/{span}/{day:%Y-%m-%d}"
                    try:
                        frames.append(parse_firms_csv(self._get_text(path), satellite=sat, bbox=bbox))
                    except httpx.HTTPError as exc:
                        logger.warning("FIRMS %s %s+%dd failed: %s", source, day, span, exc)
                    day += timedelta(days=span)
                logger.info("FIRMS %s %s..%s fetched.", source, s0, s1)
        frames = [f for f in frames if not f.empty]
        return pd.concat(frames, ignore_index=True) if frames else empty_hotspot_df()

    def _require_key(self) -> None:
        if not self.map_key:
            raise ValueError(
                "FIRMS_MAP_KEY is not set. Register a free key at "
                "https://firms.modaps.eosdis.nasa.gov/api/map_key/ (history only; "
                "the live 7-day feeds need no key)."
            )


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    parser = argparse.ArgumentParser(prog="python -m pm25_ops.ingestion.firms")
    parser.add_argument("mode", choices=("live", "backfill"))
    parser.add_argument("--days", type=int, default=730)
    parser.add_argument("--db-path", default="data/pm25_ops.duckdb")
    args = parser.parse_args(argv)

    from pm25_ops.storage.duckdb_store import DuckDBStore

    with FirmsClient() as client, DuckDBStore(args.db_path) as store:
        if args.mode == "live":
            rows = client.fetch_recent()
        else:
            end = datetime.now(UTC).date()
            rows = client.fetch_history(end - timedelta(days=args.days), end)
        n = store.upsert_fire_hotspots(rows)
    logger.info("FIRMS %s: %d detections upserted.", args.mode, n)
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
