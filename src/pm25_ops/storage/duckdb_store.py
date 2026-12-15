"""Embedded DuckDB storage layer with idempotent UPSERTs, point-in-time joins,
and Hive-partitioned Parquet export.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from datetime import UTC, datetime
from pathlib import Path

import duckdb
import pandas as pd

from pm25_ops.features.pipeline import add_thai_holiday_flag, interpolate_short_gaps
from pm25_ops.ingestion.schemas import (
    AEROSOL_VARIABLES,
    AIR_QUALITY_VARIABLES,
    WEATHER_VARIABLES,
    AirQualitySchema,
    PredictionSchema,
    WeatherSchema,
)

_ALLOWED_TABLES: dict[str, str] = {
    "air_quality_hourly": "timestamp_utc",
    "weather_hourly": "timestamp_utc",
    "predictions_hourly": "forecast_issue_time_utc",
    "station_pm25_hourly": "timestamp_utc",
    "fire_hotspots": "acq_time_utc",
}

TARGET_SOURCES: tuple[str, ...] = ("station", "cams")

# Air4Thai is the primary ground-truth feed; the OpenAQ archive mirrors the same PCD
# monitors and only fills hours Air4Thai cannot provide (older than its ~75-day window).
_STATION_SOURCE_PRIORITY_SQL = (
    "CASE WHEN source = 'air4thai' THEN 0 WHEN source = 'openaq_archive' THEN 1 ELSE 2 END"
)

# Historical forecast is the primary weather archive; hourly_job writes open_meteo_forecast
# for recent hours, so weekly retraining prefers historical_forecast and falls back to
# open_meteo_forecast per hour.
_WEATHER_SOURCE_PRIORITY_SQL = (
    "CASE WHEN source = 'open_meteo_historical_forecast' THEN 0 "
    "WHEN source = 'open_meteo_forecast' THEN 1 ELSE 2 END"
)


def _weather_prioritized_cte(weather_source: str | None) -> tuple[str, list[object]]:
    """SQL CTE yielding one weather row per ``(city_id, timestamp_utc)``.

    When ``weather_source`` is ``"open_meteo_historical_forecast"`` (default), prefers
    ``open_meteo_historical_forecast`` and falls back to ``open_meteo_forecast``.
    When ``weather_source`` is ``None``, ranks all weather sources by priority.
    Any other explicit source filters strictly to that source.
    """
    params: list[object] = []
    if weather_source is None:
        source_filter = ""
    elif weather_source == "open_meteo_historical_forecast":
        source_filter = (
            "WHERE source IN ('open_meteo_historical_forecast', 'open_meteo_forecast')"
        )
    else:
        source_filter = "WHERE source = ?"
        params.append(weather_source)

    cte = f"""
        wx_prioritized AS (
            SELECT
                city_id,
                source,
                timestamp_utc,
                temperature_2m,
                relative_humidity_2m,
                precipitation,
                wind_speed_10m,
                wind_direction_10m,
                boundary_layer_height,
                surface_pressure
            FROM (
                SELECT
                    *,
                    ROW_NUMBER() OVER (
                        PARTITION BY city_id, timestamp_utc
                        ORDER BY {_WEATHER_SOURCE_PRIORITY_SQL}
                    ) AS rn
                FROM weather_hourly
                {source_filter}
            )
            WHERE rn = 1
        )
    """
    return cte, params


def _city_station_target_cte(aggregation: str) -> str:
    """SQL CTE yielding one ground-truth PM2.5 row per (city_id, timestamp_utc).

    Takes the per-source median (or mean) over valid station readings, keeps hours
    with at least ``min_stations`` stations (bound as the first parameter), then picks
    the highest-priority source per hour so the same monitor is never double-counted.
    """
    agg_fn = "median" if aggregation == "median" else "avg"
    return f"""
        per_source AS (
            SELECT
                city_id,
                timestamp_utc,
                source,
                {agg_fn}(pm2_5) AS pm2_5,
                COUNT(pm2_5) AS n_stations
            FROM station_pm25_hourly
            WHERE pm2_5 IS NOT NULL
            GROUP BY city_id, timestamp_utc, source
            HAVING COUNT(pm2_5) >= ?
        ),
        city_target AS (
            SELECT city_id, timestamp_utc, pm2_5, n_stations, source AS target_source
            FROM (
                SELECT
                    *,
                    ROW_NUMBER() OVER (
                        PARTITION BY city_id, timestamp_utc
                        ORDER BY {_STATION_SOURCE_PRIORITY_SQL}
                    ) AS rn
                FROM per_source
            )
            WHERE rn = 1
        )
    """


def _ensure_utc_series(series: pd.Series) -> pd.Series:
    return pd.to_datetime(series, utc=True)


def _normalize_utc_columns(df: pd.DataFrame, columns: Iterable[str]) -> pd.DataFrame:
    for col in columns:
        if col in df.columns:
            df[col] = pd.to_datetime(df[col], utc=True)
    return df


class DuckDBStore:
    """Idempotent DuckDB store for hourly AQ, weather, and forecast predictions.

    Primary keys:
    - ``air_quality_hourly``: ``(city_id, source, timestamp_utc)``
    - ``weather_hourly``: ``(city_id, source, timestamp_utc)``
    - ``predictions_hourly``: ``(city_id, forecast_issue_time_utc, target_time_utc, horizon_h, model_name)``
    """

    def __init__(self, db_path: str | Path = ":memory:") -> None:
        self.db_path = str(db_path)
        if self.db_path != ":memory:":
            Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)
        self.conn = duckdb.connect(self.db_path)
        self._init_schema()

    def __enter__(self) -> DuckDBStore:
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()

    def close(self) -> None:
        if self.conn is not None:
            self.conn.close()
            self.conn = None  # type: ignore[assignment]

    def _init_schema(self) -> None:
        self.conn.execute(
            """
            CREATE TABLE IF NOT EXISTS air_quality_hourly (
                city_id VARCHAR NOT NULL,
                source VARCHAR NOT NULL,
                timestamp_utc TIMESTAMPTZ NOT NULL,
                pm2_5 DOUBLE,
                pm10 DOUBLE,
                carbon_monoxide DOUBLE,
                nitrogen_dioxide DOUBLE,
                ozone DOUBLE,
                us_aqi DOUBLE,
                european_aqi DOUBLE,
                ingested_at_utc TIMESTAMPTZ NOT NULL,
                PRIMARY KEY (city_id, source, timestamp_utc)
            );
            """
        )
        self.conn.execute(
            """
            CREATE TABLE IF NOT EXISTS weather_hourly (
                city_id VARCHAR NOT NULL,
                source VARCHAR NOT NULL,
                timestamp_utc TIMESTAMPTZ NOT NULL,
                temperature_2m DOUBLE,
                relative_humidity_2m DOUBLE,
                precipitation DOUBLE,
                wind_speed_10m DOUBLE,
                wind_direction_10m DOUBLE,
                boundary_layer_height DOUBLE,
                surface_pressure DOUBLE,
                ingested_at_utc TIMESTAMPTZ NOT NULL,
                PRIMARY KEY (city_id, source, timestamp_utc)
            );
            """
        )
        self.conn.execute(
            """
            CREATE TABLE IF NOT EXISTS predictions_hourly (
                city_id VARCHAR NOT NULL,
                forecast_issue_time_utc TIMESTAMPTZ NOT NULL,
                target_time_utc TIMESTAMPTZ NOT NULL,
                horizon_h INTEGER NOT NULL,
                model_name VARCHAR NOT NULL,
                y_pred DOUBLE NOT NULL,
                cams_pm2_5_forecast DOUBLE,
                y_pred_lower DOUBLE,
                y_pred_upper DOUBLE,
                created_at_utc TIMESTAMPTZ NOT NULL,
                PRIMARY KEY (
                    city_id,
                    forecast_issue_time_utc,
                    target_time_utc,
                    horizon_h,
                    model_name
                )
            );
            """
        )
        self.conn.execute(
            """
            CREATE TABLE IF NOT EXISTS station_pm25_hourly (
                city_id VARCHAR NOT NULL,
                station_id VARCHAR NOT NULL,
                source VARCHAR NOT NULL,
                timestamp_utc TIMESTAMPTZ NOT NULL,
                pm2_5 DOUBLE,
                ingested_at_utc TIMESTAMPTZ NOT NULL,
                PRIMARY KEY (city_id, station_id, source, timestamp_utc)
            );
            """
        )
        # CAMS aerosol columns were added after Level 3; migrate older stores in place.
        for col in AEROSOL_VARIABLES:
            self.conn.execute(
                f"ALTER TABLE air_quality_hourly ADD COLUMN IF NOT EXISTS {col} DOUBLE"
            )
        self.conn.execute(
            """
            CREATE TABLE IF NOT EXISTS fire_hotspots (
                source VARCHAR NOT NULL,
                latitude DOUBLE NOT NULL,
                longitude DOUBLE NOT NULL,
                acq_time_utc TIMESTAMPTZ NOT NULL,
                frp DOUBLE,
                confidence VARCHAR,
                daynight VARCHAR,
                ingested_at_utc TIMESTAMPTZ NOT NULL,
                PRIMARY KEY (source, latitude, longitude, acq_time_utc)
            );
            """
        )

    def upsert_station_pm25(self, df: pd.DataFrame) -> int:
        """Idempotently UPSERT long-format station PM2.5 rows.

        Expects ``city_id``, ``station_id``, ``source``, ``timestamp_utc`` and ``pm2_5``.
        ``pm2_5`` may be ``NaN`` (a reported-but-missing hour); such rows are kept so
        a later valid reading can overwrite them, and are ignored by aggregation.
        """
        if df.empty:
            return 0
        required = ["city_id", "station_id", "source", "timestamp_utc", "pm2_5"]
        missing = [c for c in required if c not in df.columns]
        if missing:
            raise KeyError(f"Station PM2.5 frame is missing columns: {missing}")
        stage = df[required].copy()
        stage["city_id"] = stage["city_id"].astype(str)
        stage["station_id"] = stage["station_id"].astype(str)
        stage["source"] = stage["source"].astype(str)
        stage["timestamp_utc"] = _ensure_utc_series(stage["timestamp_utc"])
        stage["pm2_5"] = pd.to_numeric(stage["pm2_5"], errors="coerce").astype(float)
        if (stage["pm2_5"].dropna() < 0).any():
            raise ValueError("Station pm2_5 must be non-negative (coerce sentinels before upsert).")
        stage["ingested_at_utc"] = datetime.now(UTC)
        stage = stage.drop_duplicates(
            subset=["city_id", "station_id", "source", "timestamp_utc"], keep="last"
        )

        self.conn.register("_st_stage", stage)
        try:
            self.conn.execute(
                """
                INSERT INTO station_pm25_hourly (
                    city_id, station_id, source, timestamp_utc, pm2_5, ingested_at_utc
                )
                SELECT city_id, station_id, source, timestamp_utc, pm2_5, ingested_at_utc
                FROM _st_stage
                ON CONFLICT (city_id, station_id, source, timestamp_utc) DO UPDATE SET
                    pm2_5 = COALESCE(EXCLUDED.pm2_5, station_pm25_hourly.pm2_5),
                    ingested_at_utc = EXCLUDED.ingested_at_utc;
                """
            )
        finally:
            self.conn.unregister("_st_stage")
        return len(stage)

    def upsert_fire_hotspots(self, df: pd.DataFrame) -> int:
        """Idempotently UPSERT satellite fire detections (NASA FIRMS).

        Expects ``source``, ``latitude``, ``longitude``, ``acq_time_utc`` and
        optionally ``frp``, ``confidence``, ``daynight``. The same detection seen in
        the 7-day feed and the archive API collapses onto one row.
        """
        if df.empty:
            return 0
        required = ["source", "latitude", "longitude", "acq_time_utc"]
        missing = [c for c in required if c not in df.columns]
        if missing:
            raise KeyError(f"Fire hotspot frame is missing columns: {missing}")
        stage = df.copy()
        for col in ("frp", "confidence", "daynight"):
            if col not in stage.columns:
                stage[col] = None
        stage = stage[[*required, "frp", "confidence", "daynight"]]
        stage["latitude"] = pd.to_numeric(stage["latitude"], errors="coerce").round(5)
        stage["longitude"] = pd.to_numeric(stage["longitude"], errors="coerce").round(5)
        stage["acq_time_utc"] = _ensure_utc_series(stage["acq_time_utc"])
        stage["frp"] = pd.to_numeric(stage["frp"], errors="coerce").astype(float)
        stage["confidence"] = stage["confidence"].astype("string")
        stage["daynight"] = stage["daynight"].astype("string")
        stage = stage.dropna(subset=["latitude", "longitude", "acq_time_utc"])
        stage["ingested_at_utc"] = datetime.now(UTC)
        stage = stage.drop_duplicates(subset=required, keep="last")

        self.conn.register("_fire_stage", stage)
        try:
            self.conn.execute(
                """
                INSERT INTO fire_hotspots (
                    source, latitude, longitude, acq_time_utc,
                    frp, confidence, daynight, ingested_at_utc
                )
                SELECT source, latitude, longitude, acq_time_utc,
                       frp, confidence, daynight, ingested_at_utc
                FROM _fire_stage
                ON CONFLICT (source, latitude, longitude, acq_time_utc) DO UPDATE SET
                    frp = EXCLUDED.frp,
                    confidence = EXCLUDED.confidence,
                    daynight = EXCLUDED.daynight,
                    ingested_at_utc = EXCLUDED.ingested_at_utc;
                """
            )
        finally:
            self.conn.unregister("_fire_stage")
        return len(stage)

    def fire_hotspot_coverage_start(self) -> pd.Timestamp | None:
        """Return the earliest ``acq_time_utc`` in ``fire_hotspots`` without loading the table."""
        rows = self.conn.execute("SELECT MIN(acq_time_utc) FROM fire_hotspots").fetchall()
        if not rows or rows[0][0] is None:
            return None
        ts = pd.Timestamp(rows[0][0])
        return ts.tz_localize("UTC") if ts.tzinfo is None else ts.tz_convert("UTC")

    def query_fire_hotspots(
        self,
        *,
        start_utc: datetime | str | None = None,
        end_utc: datetime | str | None = None,
    ) -> pd.DataFrame:
        """Return fire detections with ``acq_time_utc`` in ``[start_utc, end_utc]``."""
        clauses: list[str] = []
        params: list[object] = []
        if start_utc is not None:
            clauses.append("acq_time_utc >= ?")
            params.append(pd.Timestamp(start_utc).tz_convert("UTC").to_pydatetime())
        if end_utc is not None:
            clauses.append("acq_time_utc <= ?")
            params.append(pd.Timestamp(end_utc).tz_convert("UTC").to_pydatetime())
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        df = self.conn.execute(
            f"SELECT * FROM fire_hotspots {where} ORDER BY acq_time_utc", params
        ).fetchdf()
        return _normalize_utc_columns(df, ("acq_time_utc", "ingested_at_utc"))

    def query_station_pm25(self, city_id: str | None = None) -> pd.DataFrame:
        """Return raw station rows, optionally for one city."""
        where = "WHERE city_id = ?" if city_id is not None else ""
        params: list[object] = [city_id] if city_id is not None else []
        df = self.conn.execute(
            f"""
            SELECT * FROM station_pm25_hourly {where}
            ORDER BY city_id, timestamp_utc, source, station_id
            """,
            params,
        ).fetchdf()
        return _normalize_utc_columns(df, ("timestamp_utc", "ingested_at_utc"))

    def query_city_station_target(
        self,
        city_id: str | None = None,
        *,
        min_stations: int = 1,
        aggregation: str = "median",
    ) -> pd.DataFrame:
        """Return the hourly city ground-truth target built from station readings.

        Columns: ``city_id``, ``timestamp_utc``, ``pm2_5``, ``n_stations``, ``target_source``.
        """
        params: list[object] = [int(min_stations)]
        where = ""
        if city_id is not None:
            where = "WHERE city_id = ?"
            params.append(city_id)
        df = self.conn.execute(
            f"""
            WITH {_city_station_target_cte(aggregation)}
            SELECT * FROM city_target {where}
            ORDER BY city_id, timestamp_utc
            """,
            params,
        ).fetchdf()
        return _normalize_utc_columns(df, ("timestamp_utc",))

    def build_training_frame(
        self,
        city_id: str,
        *,
        target_source: str = "station",
        aq_source: str = "open_meteo_aq",
        weather_source: str = "open_meteo_historical_forecast",
        min_stations: int = 1,
        aggregation: str = "median",
        max_interpolate_hours: int = 3,
    ) -> pd.DataFrame:
        """Assemble a contiguous hourly training frame for one city.

        With ``target_source="station"`` the ``pm2_5`` column is the station
        ground truth and the CAMS value at each hour is kept as ``cams_pm2_5``
        (``build_features`` turns it into the target-hour CAMS forecast and a
        station-minus-CAMS bias feature). Station gaps of at most
        ``max_interpolate_hours`` are linearly interpolated; longer gaps stay
        ``NaN`` and are dropped at training time. With ``target_source="cams"``
        the legacy CAMS-as-target frame is returned unchanged.
        """
        if target_source not in TARGET_SOURCES:
            raise ValueError(f"target_source must be one of {TARGET_SOURCES}, got {target_source!r}")

        base = self.point_in_time_join(city_id, aq_source=aq_source, weather_source=weather_source)
        if target_source == "cams" or base.empty:
            if not base.empty:
                base["target_source"] = "cams"
            return base

        station = self.query_city_station_target(
            city_id, min_stations=min_stations, aggregation=aggregation
        )
        if station.empty:
            return pd.DataFrame()

        base = base.rename(columns={"pm2_5": "cams_pm2_5"})
        # Contiguous hourly grid over the overlap of CAMS/weather and station coverage so
        # row-shift lags in build_features equal true hour offsets.
        start = max(base["timestamp_utc"].min(), station["timestamp_utc"].min())
        end = min(base["timestamp_utc"].max(), station["timestamp_utc"].max())
        if start > end:
            return pd.DataFrame()
        grid = pd.DataFrame(
            {"timestamp_utc": pd.date_range(start=start, end=end, freq="h", tz="UTC")}
        )
        frame = grid.merge(base, on="timestamp_utc", how="left").merge(
            station[["timestamp_utc", "pm2_5", "n_stations", "target_source"]],
            on="timestamp_utc",
            how="left",
        )
        frame["city_id"] = city_id
        frame["pm2_5_is_interpolated"] = frame["pm2_5"].isna()
        frame["pm2_5"] = interpolate_short_gaps(frame["pm2_5"], int(max_interpolate_hours))
        frame["pm2_5_is_interpolated"] = frame["pm2_5_is_interpolated"] & frame["pm2_5"].notna()
        frame["target_source"] = frame["target_source"].fillna(
            frame["pm2_5_is_interpolated"].map({True: "interpolated", False: None})
        )
        return frame.reset_index(drop=True)

    def upsert_air_quality(
        self,
        df: pd.DataFrame,
        *,
        default_source: str = "open_meteo_aq",
        validate: bool = True,
    ) -> int:
        """Validate and idempotently UPSERT hourly air-quality records."""
        if df.empty:
            return 0
        payload = df.copy()
        if "source" not in payload.columns:
            payload["source"] = default_source
        if validate:
            payload = AirQualitySchema.validate(payload)

        now_utc = datetime.now(UTC)
        for col in AEROSOL_VARIABLES:
            if col not in payload.columns:
                payload[col] = float("nan")
        ordered_cols = [
            "city_id", "source", "timestamp_utc", *AIR_QUALITY_VARIABLES, *AEROSOL_VARIABLES
        ]
        stage = payload[ordered_cols].copy()
        stage["timestamp_utc"] = _ensure_utc_series(stage["timestamp_utc"])
        stage["ingested_at_utc"] = now_utc
        # Deduplicate within the incoming batch (keep last) before SQL UPSERT.
        stage = stage.drop_duplicates(subset=["city_id", "source", "timestamp_utc"], keep="last")

        self.conn.register("_aq_stage", stage)
        try:
            self.conn.execute(
                """
                INSERT INTO air_quality_hourly (
                    city_id, source, timestamp_utc,
                    pm2_5, pm10, carbon_monoxide, nitrogen_dioxide,
                    ozone, us_aqi, european_aqi, aerosol_optical_depth, dust,
                    ingested_at_utc
                )
                SELECT
                    city_id, source, timestamp_utc,
                    pm2_5, pm10, carbon_monoxide, nitrogen_dioxide,
                    ozone, us_aqi, european_aqi, aerosol_optical_depth, dust,
                    ingested_at_utc
                FROM _aq_stage
                ON CONFLICT (city_id, source, timestamp_utc) DO UPDATE SET
                    pm2_5 = EXCLUDED.pm2_5,
                    pm10 = EXCLUDED.pm10,
                    carbon_monoxide = EXCLUDED.carbon_monoxide,
                    nitrogen_dioxide = EXCLUDED.nitrogen_dioxide,
                    ozone = EXCLUDED.ozone,
                    us_aqi = EXCLUDED.us_aqi,
                    european_aqi = EXCLUDED.european_aqi,
                    aerosol_optical_depth = COALESCE(
                        EXCLUDED.aerosol_optical_depth, air_quality_hourly.aerosol_optical_depth
                    ),
                    dust = COALESCE(EXCLUDED.dust, air_quality_hourly.dust),
                    ingested_at_utc = EXCLUDED.ingested_at_utc;
                """
            )
        finally:
            self.conn.unregister("_aq_stage")
        return len(stage)

    def upsert_weather(
        self,
        df: pd.DataFrame,
        *,
        default_source: str = "open_meteo_historical_forecast",
        validate: bool = True,
    ) -> int:
        """Validate and idempotently UPSERT hourly weather records."""
        if df.empty:
            return 0
        payload = df.copy()
        if "source" not in payload.columns:
            payload["source"] = default_source
        if validate:
            payload = WeatherSchema.validate(payload)

        now_utc = datetime.now(UTC)
        ordered_cols = ["city_id", "source", "timestamp_utc", *WEATHER_VARIABLES]
        stage = payload[ordered_cols].copy()
        stage["timestamp_utc"] = _ensure_utc_series(stage["timestamp_utc"])
        stage["ingested_at_utc"] = now_utc
        stage = stage.drop_duplicates(subset=["city_id", "source", "timestamp_utc"], keep="last")

        self.conn.register("_wx_stage", stage)
        try:
            self.conn.execute(
                """
                INSERT INTO weather_hourly (
                    city_id, source, timestamp_utc,
                    temperature_2m, relative_humidity_2m, precipitation,
                    wind_speed_10m, wind_direction_10m,
                    boundary_layer_height, surface_pressure, ingested_at_utc
                )
                SELECT
                    city_id, source, timestamp_utc,
                    temperature_2m, relative_humidity_2m, precipitation,
                    wind_speed_10m, wind_direction_10m,
                    boundary_layer_height, surface_pressure, ingested_at_utc
                FROM _wx_stage
                ON CONFLICT (city_id, source, timestamp_utc) DO UPDATE SET
                    temperature_2m = EXCLUDED.temperature_2m,
                    relative_humidity_2m = EXCLUDED.relative_humidity_2m,
                    precipitation = EXCLUDED.precipitation,
                    wind_speed_10m = EXCLUDED.wind_speed_10m,
                    wind_direction_10m = EXCLUDED.wind_direction_10m,
                    boundary_layer_height = EXCLUDED.boundary_layer_height,
                    surface_pressure = EXCLUDED.surface_pressure,
                    ingested_at_utc = EXCLUDED.ingested_at_utc;
                """
            )
        finally:
            self.conn.unregister("_wx_stage")
        return len(stage)

    def upsert_predictions(
        self,
        df: pd.DataFrame,
        *,
        validate: bool = True,
        keep_existing: bool = False,
    ) -> int:
        """Validate and idempotently UPSERT forecast prediction records.

        With ``keep_existing=True`` predictions are write-once: a row whose
        ``(city_id, forecast_issue_time_utc, horizon_h)`` already has a prediction (from any
        model) is skipped, so a forecast is never revised with data that arrived after it was
        issued. Returns the number of rows written.
        """
        if df.empty:
            return 0
        payload = df.copy()
        if validate:
            payload = PredictionSchema.validate(payload)

        now_utc = datetime.now(UTC)
        for opt_col in ("cams_pm2_5_forecast", "y_pred_lower", "y_pred_upper"):
            if opt_col not in payload.columns:
                payload[opt_col] = float("nan")

        ordered_cols = [
            "city_id",
            "forecast_issue_time_utc",
            "target_time_utc",
            "horizon_h",
            "model_name",
            "y_pred",
            "cams_pm2_5_forecast",
            "y_pred_lower",
            "y_pred_upper",
        ]
        stage = payload[ordered_cols].copy()
        stage["forecast_issue_time_utc"] = _ensure_utc_series(stage["forecast_issue_time_utc"])
        stage["target_time_utc"] = _ensure_utc_series(stage["target_time_utc"])
        stage["created_at_utc"] = now_utc
        stage = stage.drop_duplicates(
            subset=[
                "city_id",
                "forecast_issue_time_utc",
                "target_time_utc",
                "horizon_h",
                "model_name",
            ],
            keep="last",
        )

        if keep_existing and not stage.empty:
            self.conn.register("_pred_keys", stage[["city_id", "forecast_issue_time_utc", "horizon_h"]])
            try:
                existing = self.conn.execute(
                    """
                    SELECT DISTINCT k.city_id, k.forecast_issue_time_utc, k.horizon_h
                    FROM _pred_keys k
                    JOIN predictions_hourly p
                      ON p.city_id = k.city_id
                     AND p.forecast_issue_time_utc = k.forecast_issue_time_utc
                     AND p.horizon_h = k.horizon_h
                    """
                ).df()
            finally:
                self.conn.unregister("_pred_keys")
            if not existing.empty:
                existing["forecast_issue_time_utc"] = _ensure_utc_series(existing["forecast_issue_time_utc"])
                keys = set(
                    zip(existing["city_id"], existing["forecast_issue_time_utc"], existing["horizon_h"].astype(int), strict=True)
                )
                mask = [
                    (c, t, int(h)) not in keys
                    for c, t, h in zip(stage["city_id"], stage["forecast_issue_time_utc"], stage["horizon_h"], strict=True)
                ]
                stage = stage[mask]
            if stage.empty:
                return 0

        self.conn.register("_pred_stage", stage)
        try:
            self.conn.execute(
                """
                INSERT INTO predictions_hourly (
                    city_id, forecast_issue_time_utc, target_time_utc,
                    horizon_h, model_name, y_pred,
                    cams_pm2_5_forecast, y_pred_lower, y_pred_upper,
                    created_at_utc
                )
                SELECT
                    city_id, forecast_issue_time_utc, target_time_utc,
                    horizon_h, model_name, y_pred,
                    cams_pm2_5_forecast, y_pred_lower, y_pred_upper,
                    created_at_utc
                FROM _pred_stage
                ON CONFLICT (
                    city_id,
                    forecast_issue_time_utc,
                    target_time_utc,
                    horizon_h,
                    model_name
                ) DO UPDATE SET
                    y_pred = EXCLUDED.y_pred,
                    cams_pm2_5_forecast = EXCLUDED.cams_pm2_5_forecast,
                    y_pred_lower = EXCLUDED.y_pred_lower,
                    y_pred_upper = EXCLUDED.y_pred_upper,
                    created_at_utc = EXCLUDED.created_at_utc;
                """
            )
        finally:
            self.conn.unregister("_pred_stage")
        return len(stage)

    def query_air_quality(
        self,
        city_id: str | None = None,
        source: str | None = None,
    ) -> pd.DataFrame:
        clauses: list[str] = []
        params: list[object] = []
        if city_id is not None:
            clauses.append("city_id = ?")
            params.append(city_id)
        if source is not None:
            clauses.append("source = ?")
            params.append(source)
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        df = self.conn.execute(
            f"SELECT * FROM air_quality_hourly {where} ORDER BY city_id, timestamp_utc",
            params,
        ).fetchdf()
        return _normalize_utc_columns(df, ("timestamp_utc", "ingested_at_utc"))

    def query_weather(
        self,
        city_id: str | None = None,
        source: str | None = None,
    ) -> pd.DataFrame:
        clauses: list[str] = []
        params: list[object] = []
        if city_id is not None:
            clauses.append("city_id = ?")
            params.append(city_id)
        if source is not None:
            clauses.append("source = ?")
            params.append(source)
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        df = self.conn.execute(
            f"SELECT * FROM weather_hourly {where} ORDER BY city_id, timestamp_utc",
            params,
        ).fetchdf()
        return _normalize_utc_columns(df, ("timestamp_utc", "ingested_at_utc"))

    def query_predictions(
        self,
        city_id: str | None = None,
        model_name: str | None = None,
    ) -> pd.DataFrame:
        clauses: list[str] = []
        params: list[object] = []
        if city_id is not None:
            clauses.append("city_id = ?")
            params.append(city_id)
        if model_name is not None:
            clauses.append("model_name = ?")
            params.append(model_name)
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        df = self.conn.execute(
            f"""
            SELECT * FROM predictions_hourly {where}
            ORDER BY city_id, forecast_issue_time_utc, horizon_h, model_name
            """,
            params,
        ).fetchdf()
        return _normalize_utc_columns(
            df,
            ("forecast_issue_time_utc", "target_time_utc", "created_at_utc"),
        )

    def point_in_time_join(
        self,
        city_id: str,
        *,
        aq_source: str = "open_meteo_aq",
        weather_source: str | None = "open_meteo_historical_forecast",
        start_utc: datetime | str | None = None,
        end_utc: datetime | str | None = None,
    ) -> pd.DataFrame:
        """Join hourly AQ and weather strictly on ``(city_id, timestamp_utc)``.

        When ``weather_source`` is ``"open_meteo_historical_forecast"`` (default), prefers
        ``open_meteo_historical_forecast`` and falls back per hour to ``open_meteo_forecast``
        so recent hours collected by ``hourly_job`` are included in weekly retraining.
        Returns one row per aligned UTC hour ordered chronologically, ready for
        lag/horizon feature engineering with zero future leakage.
        """
        wx_cte, wx_params = _weather_prioritized_cte(weather_source)
        clauses = ["aq.city_id = ?", "aq.source = ?"]
        params: list[object] = [*wx_params, city_id, aq_source]
        if start_utc is not None:
            clauses.append("aq.timestamp_utc >= ?")
            params.append(pd.Timestamp(start_utc).tz_convert("UTC").to_pydatetime())
        if end_utc is not None:
            clauses.append("aq.timestamp_utc <= ?")
            params.append(pd.Timestamp(end_utc).tz_convert("UTC").to_pydatetime())

        sql = f"""
            WITH {wx_cte}
            SELECT
                aq.city_id,
                aq.timestamp_utc,
                aq.source AS aq_source,
                wx.source AS weather_source,
                aq.pm2_5,
                aq.pm10,
                aq.carbon_monoxide,
                aq.nitrogen_dioxide,
                aq.ozone,
                aq.us_aqi,
                aq.european_aqi,
                aq.aerosol_optical_depth,
                aq.dust,
                wx.temperature_2m,
                wx.relative_humidity_2m,
                wx.precipitation,
                wx.wind_speed_10m,
                wx.wind_direction_10m,
                wx.boundary_layer_height,
                wx.surface_pressure
            FROM air_quality_hourly AS aq
            INNER JOIN wx_prioritized AS wx
                ON aq.city_id = wx.city_id
               AND aq.timestamp_utc = wx.timestamp_utc
            WHERE {' AND '.join(clauses)}
            ORDER BY aq.timestamp_utc ASC;
        """
        df = self.conn.execute(sql, params).fetchdf()
        return _normalize_utc_columns(df, ("timestamp_utc",))

    def reconcile_predictions_with_actuals(
        self,
        *,
        city_id: str | None = None,
        aq_source: str = "open_meteo_aq",
        as_of_utc: datetime | str | None = None,
        target_source: str = "cams",
        min_stations: int = 1,
        aggregation: str = "median",
    ) -> pd.DataFrame:
        """Point-in-time reconciliation of issued predictions against realized actuals.

        ``target_source="station"`` scores predictions against the station ground
        truth (``query_city_station_target``); ``"cams"`` keeps the legacy join to
        ``air_quality_hourly`` (CAMS model values). Both enforce
        ``forecast_issue_time_utc < target_time_utc`` and (when supplied)
        ``target_time_utc <= as_of_utc``, and LEFT JOIN weather + Thai holiday
        context columns for regime-stratified drift monitoring.
        """
        if target_source not in TARGET_SOURCES:
            raise ValueError(f"target_source must be one of {TARGET_SOURCES}, got {target_source!r}")
        if target_source == "station":
            return self._reconcile_against_stations(
                city_id=city_id,
                as_of_utc=as_of_utc,
                min_stations=min_stations,
                aggregation=aggregation,
            )

        wx_cte, wx_params = _weather_prioritized_cte(None)
        clauses = [
            "aq.source = ?",
            "p.forecast_issue_time_utc < p.target_time_utc",
        ]
        params: list[object] = [*wx_params, aq_source]
        if city_id is not None:
            clauses.append("p.city_id = ?")
            params.append(city_id)
        if as_of_utc is not None:
            clauses.append("p.target_time_utc <= ?")
            params.append(pd.Timestamp(as_of_utc).tz_convert("UTC").to_pydatetime())

        sql = f"""
            WITH {wx_cte}
            SELECT
                p.city_id,
                p.forecast_issue_time_utc,
                p.target_time_utc,
                p.horizon_h,
                p.model_name,
                p.y_pred,
                p.cams_pm2_5_forecast,
                p.y_pred_lower,
                p.y_pred_upper,
                aq.pm2_5 AS y_actual,
                (aq.pm2_5 - p.y_pred) AS residual,
                wx.temperature_2m,
                wx.relative_humidity_2m,
                wx.precipitation,
                wx.wind_speed_10m,
                wx.boundary_layer_height
            FROM predictions_hourly AS p
            INNER JOIN air_quality_hourly AS aq
                ON p.city_id = aq.city_id
               AND p.target_time_utc = aq.timestamp_utc
            LEFT JOIN wx_prioritized AS wx
                ON p.city_id = wx.city_id
               AND p.target_time_utc = wx.timestamp_utc
            WHERE {' AND '.join(clauses)}
            ORDER BY p.city_id, p.target_time_utc, p.horizon_h, p.model_name;
        """
        df = self.conn.execute(sql, params).fetchdf()
        df = _normalize_utc_columns(
            df,
            ("forecast_issue_time_utc", "target_time_utc"),
        )
        df["is_thai_holiday"] = (
            add_thai_holiday_flag(df["target_time_utc"]).astype(bool)
            if not df.empty
            else pd.Series(dtype=bool)
        )
        return df

    def _reconcile_against_stations(
        self,
        *,
        city_id: str | None,
        as_of_utc: datetime | str | None,
        min_stations: int,
        aggregation: str,
    ) -> pd.DataFrame:
        wx_cte, wx_params = _weather_prioritized_cte(None)
        clauses = ["p.forecast_issue_time_utc < p.target_time_utc"]
        params: list[object] = [int(min_stations), *wx_params]
        if city_id is not None:
            clauses.append("p.city_id = ?")
            params.append(city_id)
        if as_of_utc is not None:
            clauses.append("p.target_time_utc <= ?")
            params.append(pd.Timestamp(as_of_utc).tz_convert("UTC").to_pydatetime())

        sql = f"""
            WITH {_city_station_target_cte(aggregation)},
            {wx_cte}
            SELECT
                p.city_id,
                p.forecast_issue_time_utc,
                p.target_time_utc,
                p.horizon_h,
                p.model_name,
                p.y_pred,
                p.cams_pm2_5_forecast,
                p.y_pred_lower,
                p.y_pred_upper,
                t.pm2_5 AS y_actual,
                (t.pm2_5 - p.y_pred) AS residual,
                t.n_stations,
                t.target_source AS actual_source,
                wx.temperature_2m,
                wx.relative_humidity_2m,
                wx.precipitation,
                wx.wind_speed_10m,
                wx.boundary_layer_height
            FROM predictions_hourly AS p
            INNER JOIN city_target AS t
                ON p.city_id = t.city_id
               AND p.target_time_utc = t.timestamp_utc
            LEFT JOIN wx_prioritized AS wx
                ON p.city_id = wx.city_id
               AND p.target_time_utc = wx.timestamp_utc
            WHERE {' AND '.join(clauses)}
            ORDER BY p.city_id, p.target_time_utc, p.horizon_h, p.model_name;
        """
        df = self.conn.execute(sql, params).fetchdf()
        df = _normalize_utc_columns(df, ("forecast_issue_time_utc", "target_time_utc"))
        df["is_thai_holiday"] = (
            add_thai_holiday_flag(df["target_time_utc"]).astype(bool)
            if not df.empty
            else pd.Series(dtype=bool)
        )
        return df

    def export_partitioned_parquet(
        self,
        table_name: str,
        output_dir: str | Path,
        *,
        partition_cols: Sequence[str] = ("city_id", "year", "month"),
    ) -> Path:
        """Export *table_name* to Hive-partitioned Parquet under *output_dir*."""
        if table_name not in _ALLOWED_TABLES:
            raise ValueError(
                f"Unsupported table '{table_name}'. Must be one of {sorted(_ALLOWED_TABLES)}."
            )
        ts_col = _ALLOWED_TABLES[table_name]
        out_path = Path(output_dir) / table_name
        out_path.mkdir(parents=True, exist_ok=True)
        out_str = out_path.as_posix().replace("'", "''")
        part_clause = ", ".join(partition_cols)

        self.conn.execute(
            f"""
            COPY (
                SELECT
                    *,
                    CAST(EXTRACT(YEAR FROM ({ts_col} AT TIME ZONE 'UTC')) AS INTEGER) AS year,
                    CAST(EXTRACT(MONTH FROM ({ts_col} AT TIME ZONE 'UTC')) AS INTEGER) AS month
                FROM {table_name}
            )
            TO '{out_str}'
            (FORMAT PARQUET, PARTITION_BY ({part_clause}), OVERWRITE_OR_IGNORE 1);
            """
        )
        return out_path


__all__ = ["DuckDBStore"]
