"""Ground-truth station PM2.5 target: ingestion, QC, and training-dataset export.

The forecast target is the hourly median PM2.5 across Thai PCD reference monitors
listed per city in ``configs/stations.yaml``. CAMS (Open-Meteo) stays as a covariate
and as the SS_CAMS reference forecast.

CLI usage:
    # Keyless Air4Thai history (~75-day retention) into DuckDB
    python -m pm25_ops.ingestion.stations backfill --city bangkok --days 75

    # Multi-year history from the keyless OpenAQ archive (needs openaq_location_ids)
    python -m pm25_ops.ingestion.stations backfill --city bangkok --days 730 --source openaq

    # Join station target + CAMS + weather into data/processed/<city>.parquet
    python -m pm25_ops.ingestion.stations build-dataset --city bangkok

    # Map a city's monitors to OpenAQ location IDs (needs OPENAQ_API_KEY)
    python -m pm25_ops.ingestion.stations discover-openaq --city bangkok
"""

from __future__ import annotations

import argparse
import logging
from collections.abc import Sequence
from datetime import UTC, date, datetime
from pathlib import Path

import numpy as np
import pandas as pd

from pm25_ops.config import StationTargetConfig, load_cities, load_station_targets
from pm25_ops.ingestion.openaq_air4thai import (
    Air4ThaiClient,
    OpenAQv3Client,
    empty_station_pm25_df,
    fetch_openaq_archive_pm25,
)

logger = logging.getLogger(__name__)

STATION_SOURCES: tuple[str, ...] = ("air4thai", "openaq")


def qc_station_rows(df: pd.DataFrame, *, max_valid_ugm3: float = 1000.0) -> pd.DataFrame:
    """Null out physically implausible station readings (negative or above the cap)."""
    out = df.copy()
    vals = pd.to_numeric(out["pm2_5"], errors="coerce").astype(float)
    bad = (vals < 0.0) | (vals > float(max_valid_ugm3))
    if bad.any():
        logger.info("Station QC nulled %d implausible PM2.5 readings.", int(bad.sum()))
    out["pm2_5"] = vals.mask(bad, np.nan)
    return out


def station_fetch_window(as_of_utc: pd.Timestamp | datetime, days: int) -> tuple[date, date]:
    """Inclusive (start, end) dates to request from Air4Thai, in Asia/Bangkok local time.

    Air4Thai reads ``sdate``/``edate`` as Bangkok calendar days. A UTC date would end the
    window at 23:00 Bangkok of the previous day for the first seven Bangkok hours of
    every day (17:00-23:59 UTC), so the newest readings would be up to 7 hours stale.
    """
    ts = pd.Timestamp(as_of_utc)
    ts = ts.tz_localize("UTC") if ts.tzinfo is None else ts
    local = ts.tz_convert("Asia/Bangkok")
    return (local - pd.Timedelta(days=int(days))).date(), local.date()


def fetch_city_station_history(
    city_id: str,
    start_date: date,
    end_date: date,
    *,
    station_config: StationTargetConfig,
    sources: Sequence[str] = ("air4thai",),
    air4thai_client: Air4ThaiClient | None = None,
) -> pd.DataFrame:
    """Fetch QC'd long-format station rows for one city from the requested sources."""
    unknown = set(sources) - set(STATION_SOURCES)
    if unknown:
        raise ValueError(f"Unknown station sources {sorted(unknown)}; use {STATION_SOURCES}.")
    stations = station_config.for_city(city_id)
    frames: list[pd.DataFrame] = []

    if "air4thai" in sources and stations.air4thai:
        owns = air4thai_client is None
        client = air4thai_client or Air4ThaiClient()
        try:
            frames.append(client.fetch_history(stations.air4thai, start_date, end_date))
        finally:
            if owns:
                client.close()

    if "openaq" in sources:
        if not stations.openaq_location_ids:
            logger.warning(
                "No openaq_location_ids configured for %s; skipping OpenAQ archive.", city_id
            )
        for loc_id in stations.openaq_location_ids:
            frames.append(fetch_openaq_archive_pm25(loc_id, start_date, end_date))

    frames = [f for f in frames if not f.empty]
    if not frames:
        out = empty_station_pm25_df()
        out.insert(0, "city_id", pd.Series(dtype="object"))
        return out
    out = pd.concat(frames, ignore_index=True)
    out.insert(0, "city_id", city_id)
    return qc_station_rows(out, max_valid_ugm3=station_config.max_valid_ugm3)


def attach_fire_features(store, frame: pd.DataFrame, city_id: str) -> pd.DataFrame:
    """Add FIRMS fire / back-trajectory features from the store's hotspot table.

    Hours before hotspot coverage get NaN fire features (unknown, not zero). With no
    hotspots stored at all the frame is returned unchanged and a warning is logged.
    """
    from pm25_ops.features.fire import compute_fire_features

    start = frame["timestamp_utc"].min() - pd.Timedelta(hours=60)
    hotspots = store.query_fire_hotspots(start_utc=start, end_utc=frame["timestamp_utc"].max())
    if hotspots.empty:
        logger.warning(
            "No FIRMS hotspots stored for %s..%s; skipping fire features. Run"
            " `python -m pm25_ops.ingestion.firms backfill` (needs FIRMS_MAP_KEY).",
            start,
            frame["timestamp_utc"].max(),
        )
        return frame
    city = load_cities()[city_id]
    out = compute_fire_features(
        frame,
        hotspots,
        latitude=city.latitude,
        longitude=city.longitude,
        coverage_start_utc=store.query_fire_hotspots()["acq_time_utc"].min(),
    )
    covered = int(out["fire_count_200km_24h"].notna().sum())
    logger.info("Fire features for %s: %d of %d hours inside hotspot coverage.", city_id, covered, len(out))
    return out


def export_training_dataset(
    store,
    city_id: str,
    *,
    output_dir: str | Path = "data/processed",
    target_source: str = "station",
    station_config: StationTargetConfig | None = None,
) -> Path:
    """Write ``<output_dir>/<city_id>.parquet`` consumed by train/multicity/continuous_train."""
    cfg = station_config or load_station_targets()
    frame = store.build_training_frame(
        city_id,
        target_source=target_source,
        min_stations=cfg.min_stations,
        aggregation=cfg.aggregation,
    )
    if frame.empty:
        raise RuntimeError(
            f"No {target_source} training rows for {city_id}. Run the Open-Meteo backfill"
            " and `stations backfill` first."
        )
    frame = attach_fire_features(store, frame, city_id)
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{city_id}.parquet"
    frame.to_parquet(path, index=False)
    n_valid = int(frame["pm2_5"].notna().sum())
    logger.info(
        "Wrote %s: %d hourly rows (%d with %s target) %s -> %s",
        path,
        len(frame),
        n_valid,
        target_source,
        frame["timestamp_utc"].min(),
        frame["timestamp_utc"].max(),
    )
    return path


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m pm25_ops.ingestion.stations",
        description="Ground-truth station PM2.5 target ingestion and dataset export.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    bf = sub.add_parser("backfill", help="Fetch station history into DuckDB.")
    bf.add_argument("--city", required=True)
    bf.add_argument("--days", type=int, default=75)
    bf.add_argument("--source", choices=(*STATION_SOURCES, "all"), default="air4thai")
    bf.add_argument("--db-path", default="data/pm25_ops.duckdb")
    bf.add_argument("--stations-config", default=None)

    ds = sub.add_parser("build-dataset", help="Export data/processed/<city>.parquet.")
    ds.add_argument("--city", required=True)
    ds.add_argument("--db-path", default="data/pm25_ops.duckdb")
    ds.add_argument("--output-dir", default="data/processed")
    ds.add_argument("--target-source", choices=("station", "cams"), default="station")
    ds.add_argument("--stations-config", default=None)

    dc = sub.add_parser("discover-openaq", help="List OpenAQ PM2.5 locations near a city.")
    dc.add_argument("--city", required=True)
    dc.add_argument("--radius-km", type=float, default=10.0)
    return parser


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    args = _build_arg_parser().parse_args(argv)
    city_id = args.city.lower()

    if args.command == "discover-openaq":
        city = load_cities()[city_id]
        with OpenAQv3Client() as client:
            found = client.find_pm25_locations(
                city.latitude, city.longitude, radius_m=int(args.radius_km * 1000)
            )
        if found.empty:
            print(f"No OpenAQ PM2.5 locations within {args.radius_km} km of {city_id}.")
        else:
            print(found.sort_values("distance_m").to_string(index=False))
            print("\nAdd the IDs of PCD monitors to configs/stations.yaml -> openaq_location_ids.")
        return 0

    from pm25_ops.storage.duckdb_store import DuckDBStore

    cfg = load_station_targets(args.stations_config)
    with DuckDBStore(args.db_path) as store:
        if args.command == "backfill":
            start, end = station_fetch_window(datetime.now(UTC), int(args.days))
            sources = STATION_SOURCES if args.source == "all" else (args.source,)
            rows = fetch_city_station_history(
                city_id, start, end, station_config=cfg, sources=sources
            )
            n = store.upsert_station_pm25(rows)
            target = store.query_city_station_target(
                city_id, min_stations=cfg.min_stations, aggregation=cfg.aggregation
            )
            logger.info(
                "Station backfill %s (%s): %d rows upserted, %d city-hours with a target.",
                city_id,
                ",".join(sources),
                n,
                len(target),
            )
        else:
            export_training_dataset(
                store,
                city_id,
                output_dir=args.output_dir,
                target_source=args.target_source,
                station_config=cfg,
            )
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
