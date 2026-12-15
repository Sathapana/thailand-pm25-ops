"""Embedded DuckDB storage layer with idempotent UPSERTs, point-in-time joins,
and Hive-partitioned Parquet export.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from datetime import UTC, datetime
from pathlib import Path

import duckdb
import pandas as pd

from pm25_ops.ingestion.schemas import (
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
}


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
        ordered_cols = ["city_id", "source", "timestamp_utc", *AIR_QUALITY_VARIABLES]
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
                    ozone, us_aqi, european_aqi, ingested_at_utc
                )
                SELECT
                    city_id, source, timestamp_utc,
                    pm2_5, pm10, carbon_monoxide, nitrogen_dioxide,
                    ozone, us_aqi, european_aqi, ingested_at_utc
                FROM _aq_stage
                ON CONFLICT (city_id, source, timestamp_utc) DO UPDATE SET
                    pm2_5 = EXCLUDED.pm2_5,
                    pm10 = EXCLUDED.pm10,
                    carbon_monoxide = EXCLUDED.carbon_monoxide,
                    nitrogen_dioxide = EXCLUDED.nitrogen_dioxide,
                    ozone = EXCLUDED.ozone,
                    us_aqi = EXCLUDED.us_aqi,
                    european_aqi = EXCLUDED.european_aqi,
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
    ) -> int:
        """Validate and idempotently UPSERT forecast prediction records."""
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
        weather_source: str = "open_meteo_historical_forecast",
        start_utc: datetime | str | None = None,
        end_utc: datetime | str | None = None,
    ) -> pd.DataFrame:
        """Join hourly AQ and weather strictly on ``(city_id, timestamp_utc)``.

        Returns one row per aligned UTC hour ordered chronologically, ready for
        lag/horizon feature engineering with zero future leakage.
        """
        clauses = ["aq.city_id = ?", "aq.source = ?", "wx.source = ?"]
        params: list[object] = [city_id, aq_source, weather_source]
        if start_utc is not None:
            clauses.append("aq.timestamp_utc >= ?")
            params.append(pd.Timestamp(start_utc).tz_convert("UTC").to_pydatetime())
        if end_utc is not None:
            clauses.append("aq.timestamp_utc <= ?")
            params.append(pd.Timestamp(end_utc).tz_convert("UTC").to_pydatetime())

        sql = f"""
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
                wx.temperature_2m,
                wx.relative_humidity_2m,
                wx.precipitation,
                wx.wind_speed_10m,
                wx.wind_direction_10m,
                wx.boundary_layer_height,
                wx.surface_pressure
            FROM air_quality_hourly AS aq
            INNER JOIN weather_hourly AS wx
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
    ) -> pd.DataFrame:
        """Point-in-time reconciliation of issued predictions against realized actuals.

        Joins ``predictions_hourly`` to ``air_quality_hourly`` on
        ``(city_id, target_time_utc = timestamp_utc)`` enforcing
        ``forecast_issue_time_utc < target_time_utc`` and (when supplied)
        ``target_time_utc <= as_of_utc``.
        """
        clauses = [
            "aq.source = ?",
            "p.forecast_issue_time_utc < p.target_time_utc",
        ]
        params: list[object] = [aq_source]
        if city_id is not None:
            clauses.append("p.city_id = ?")
            params.append(city_id)
        if as_of_utc is not None:
            clauses.append("p.target_time_utc <= ?")
            params.append(pd.Timestamp(as_of_utc).tz_convert("UTC").to_pydatetime())

        sql = f"""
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
                (aq.pm2_5 - p.y_pred) AS residual
            FROM predictions_hourly AS p
            INNER JOIN air_quality_hourly AS aq
                ON p.city_id = aq.city_id
               AND p.target_time_utc = aq.timestamp_utc
            WHERE {' AND '.join(clauses)}
            ORDER BY p.city_id, p.target_time_utc, p.horizon_h, p.model_name;
        """
        df = self.conn.execute(sql, params).fetchdf()
        return _normalize_utc_columns(
            df,
            ("forecast_issue_time_utc", "target_time_utc"),
        )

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
