"""Offline unit tests for Pandera schemas, Air4Thai sentinel coercion,
DuckDBStore idempotent UPSERTs, and mocked Open-Meteo client.
"""

from __future__ import annotations

import importlib.util
from datetime import date, timedelta
from pathlib import Path

import httpx
import numpy as np
import pandas as pd
import pytest

from pm25_ops.ingestion.open_meteo import (
    AIR_QUALITY_URL,
    AIR_QUALITY_VARIABLES,
    ERA5_ARCHIVE_URL,
    HISTORICAL_FORECAST_URL,
    WEATHER_FORECAST_URL,
    WEATHER_VARIABLES,
    OpenMeteoClient,
    build_quarterly_chunks,
)

HAS_PANDERA = importlib.util.find_spec("pandera") is not None


def _import_schemas():
    pytest.importorskip("pandera")
    from pandera.errors import SchemaError

    from pm25_ops.ingestion import schemas

    return schemas, SchemaError


def _import_duckdb_store():
    pytest.importorskip("duckdb")
    pytest.importorskip("pandera")
    from pm25_ops.storage.duckdb_store import DuckDBStore

    return DuckDBStore


def _make_valid_aq_df(hours: int = 6, city_id: str = "bangkok") -> pd.DataFrame:
    ts = pd.date_range("2025-01-23 00:00:00", periods=hours, freq="h", tz="UTC")
    return pd.DataFrame(
        {
            "city_id": [city_id] * hours,
            "timestamp_utc": ts,
            "pm2_5": np.linspace(35.0, 60.0, hours),
            "pm10": np.linspace(50.0, 85.0, hours),
            "carbon_monoxide": np.linspace(400.0, 550.0, hours),
            "nitrogen_dioxide": np.linspace(15.0, 30.0, hours),
            "ozone": np.linspace(25.0, 45.0, hours),
            "us_aqi": np.linspace(100.0, 155.0, hours),
            "european_aqi": np.linspace(55.0, 80.0, hours),
        }
    )


def _make_valid_weather_df(hours: int = 6, city_id: str = "bangkok") -> pd.DataFrame:
    ts = pd.date_range("2025-01-23 00:00:00", periods=hours, freq="h", tz="UTC")
    return pd.DataFrame(
        {
            "city_id": [city_id] * hours,
            "timestamp_utc": ts,
            "temperature_2m": np.linspace(24.0, 31.0, hours),
            "relative_humidity_2m": np.linspace(55.0, 80.0, hours),
            "precipitation": np.zeros(hours),
            "wind_speed_10m": np.linspace(2.0, 6.0, hours),
            "wind_direction_10m": np.linspace(90.0, 180.0, hours),
            "boundary_layer_height": np.linspace(180.0, 950.0, hours),
            "surface_pressure": np.linspace(1010.0, 1014.0, hours),
        }
    )


def _make_valid_predictions_df(city_id: str = "bangkok") -> pd.DataFrame:
    issue = pd.Timestamp("2025-01-23 00:00:00", tz="UTC")
    return pd.DataFrame(
        {
            "city_id": [city_id, city_id],
            "forecast_issue_time_utc": pd.DatetimeIndex([issue, issue]),
            "target_time_utc": pd.DatetimeIndex(
                [issue + pd.Timedelta(hours=6), issue + pd.Timedelta(hours=24)]
            ),
            "horizon_h": [6, 24],
            "model_name": ["lightgbm_cams_resid", "lightgbm_cams_resid"],
            "y_pred": [48.5, 52.1],
            "cams_pm2_5_forecast": [44.0, 49.0],
        }
    )


def _make_valid_actual_df(hours: int = 6, city_id: str = "bangkok") -> pd.DataFrame:
    ts = pd.date_range("2025-01-23 00:00:00", periods=hours, freq="h", tz="UTC")
    return pd.DataFrame(
        {
            "city_id": [city_id] * hours,
            "timestamp_utc": ts,
            "pm2_5": np.linspace(35.0, 60.0, hours),
        }
    )


# ---------------------------------------------------------------------------
# Pandera Schema Contract Tests
# ---------------------------------------------------------------------------


def test_valid_frames_pass_all_schemas() -> None:
    schemas, _ = _import_schemas()
    aq_out = schemas.AirQualitySchema.validate(_make_valid_aq_df())
    wx_out = schemas.WeatherSchema.validate(_make_valid_weather_df())
    pred_out = schemas.PredictionSchema.validate(_make_valid_predictions_df())
    act_out = schemas.ActualSchema.validate(_make_valid_actual_df())

    assert len(aq_out) == 6
    assert len(wx_out) == 6
    assert len(pred_out) == 2
    assert len(act_out) == 6


def test_negative_pm25_fails() -> None:
    schemas, schema_error = _import_schemas()
    aq_bad = _make_valid_aq_df()
    aq_bad.loc[2, "pm2_5"] = -0.5
    with pytest.raises(schema_error):
        schemas.AirQualitySchema.validate(aq_bad)

    act_bad = _make_valid_actual_df()
    act_bad.loc[0, "pm2_5"] = -1.0
    with pytest.raises(schema_error):
        schemas.ActualSchema.validate(act_bad)


def test_relative_humidity_above_100_fails() -> None:
    schemas, schema_error = _import_schemas()
    wx_bad = _make_valid_weather_df()
    wx_bad.loc[1, "relative_humidity_2m"] = 104.5
    with pytest.raises(schema_error):
        schemas.WeatherSchema.validate(wx_bad)


def test_negative_boundary_layer_height_fails() -> None:
    schemas, schema_error = _import_schemas()
    wx_bad = _make_valid_weather_df()
    wx_bad.loc[3, "boundary_layer_height"] = -10.0
    with pytest.raises(schema_error):
        schemas.WeatherSchema.validate(wx_bad)


def test_naive_timestamp_fails() -> None:
    schemas, schema_error = _import_schemas()
    aq_naive = _make_valid_aq_df()
    aq_naive["timestamp_utc"] = aq_naive["timestamp_utc"].dt.tz_localize(None)
    with pytest.raises(schema_error):
        schemas.AirQualitySchema.validate(aq_naive)

    wx_naive = _make_valid_weather_df()
    wx_naive["timestamp_utc"] = wx_naive["timestamp_utc"].dt.tz_localize(None)
    with pytest.raises(schema_error):
        schemas.WeatherSchema.validate(wx_naive)


def test_non_utc_timezone_fails() -> None:
    schemas, schema_error = _import_schemas()
    aq_bkk = _make_valid_aq_df()
    aq_bkk["timestamp_utc"] = aq_bkk["timestamp_utc"].dt.tz_convert("Asia/Bangkok")
    with pytest.raises(schema_error):
        schemas.AirQualitySchema.validate(aq_bkk)

    pred_bkk = _make_valid_predictions_df()
    pred_bkk["forecast_issue_time_utc"] = pred_bkk["forecast_issue_time_utc"].dt.tz_convert(
        "Asia/Bangkok"
    )
    with pytest.raises(schema_error):
        schemas.PredictionSchema.validate(pred_bkk)


def test_excessive_null_rate_fails() -> None:
    schemas, schema_error = _import_schemas()
    aq_null = _make_valid_aq_df(hours=10)
    # 40% nulls exceeds the 20% batch ceiling.
    aq_null.loc[:3, "pm2_5"] = np.nan
    with pytest.raises(schema_error):
        schemas.AirQualitySchema.validate(aq_null)


def test_prediction_horizon_mismatch_fails() -> None:
    schemas, schema_error = _import_schemas()
    pred_bad = _make_valid_predictions_df()
    pred_bad.loc[0, "target_time_utc"] = pred_bad.loc[0, "forecast_issue_time_utc"] + pd.Timedelta(
        hours=12
    )
    with pytest.raises(schema_error):
        schemas.PredictionSchema.validate(pred_bad)


def test_coerce_air4thai_sentinel_converts_minus_one_to_nan() -> None:
    schemas, schema_error = _import_schemas()
    raw = _make_valid_aq_df(hours=10)
    raw.loc[0, "pm2_5"] = -1.0
    raw.loc[1, "pm10"] = -1.0
    raw["ozone"] = raw["ozone"].astype(object)
    raw.loc[2, "ozone"] = "-1"

    # Raw frame fails before coercion because pm2_5 == -1.0.
    with pytest.raises(schema_error):
        schemas.AirQualitySchema.validate(raw)

    coerced = schemas.coerce_air4thai_sentinel(raw)
    assert pd.isna(coerced.loc[0, "pm2_5"])
    assert pd.isna(coerced.loc[1, "pm10"])
    assert pd.isna(coerced.loc[2, "ozone"])
    # Input DataFrame must remain unmutated.
    assert raw.loc[0, "pm2_5"] == -1.0

    # After coercion (10% null rate <= 20%), schema validation succeeds.
    validated = schemas.AirQualitySchema.validate(coerced)
    assert len(validated) == 10


# ---------------------------------------------------------------------------
# DuckDBStore Idempotent UPSERT, Point-in-Time Join & Parquet Export Tests
# ---------------------------------------------------------------------------


def test_duckdb_store_idempotent_upserts_and_joins(tmp_path: Path) -> None:
    duckdb_store_cls = _import_duckdb_store()
    db_file = tmp_path / "test_pm25.duckdb"
    aq_df = _make_valid_aq_df(hours=6)
    wx_df = _make_valid_weather_df(hours=6)
    pred_df = _make_valid_predictions_df()

    with duckdb_store_cls(db_file) as store:
        # First insert
        assert store.upsert_air_quality(aq_df) == 6
        assert store.upsert_weather(wx_df) == 6
        assert store.upsert_predictions(pred_df) == 2

        # Re-insert exact duplicates + updated value for one row -> row count stays identical.
        aq_updated = aq_df.copy()
        aq_updated.loc[0, "pm2_5"] = 99.9
        store.upsert_air_quality(aq_updated)

        wx_updated = wx_df.copy()
        wx_updated.loc[0, "boundary_layer_height"] = 222.2
        store.upsert_weather(wx_updated)

        pred_updated = pred_df.copy()
        pred_updated.loc[0, "y_pred"] = 51.25
        store.upsert_predictions(pred_updated)

        aq_rows = store.query_air_quality(city_id="bangkok")
        wx_rows = store.query_weather(city_id="bangkok")
        pred_rows = store.query_predictions(city_id="bangkok")

        assert len(aq_rows) == 6
        assert len(wx_rows) == 6
        assert len(pred_rows) == 2
        assert aq_rows.loc[0, "pm2_5"] == pytest.approx(99.9)
        assert wx_rows.loc[0, "boundary_layer_height"] == pytest.approx(222.2)
        assert pred_rows.loc[0, "y_pred"] == pytest.approx(51.25)
        assert str(aq_rows["timestamp_utc"].dtype.tz) == "UTC"

        # Point-in-time join aligns AQ + weather on (city_id, timestamp_utc)
        joined = store.point_in_time_join("bangkok")
        assert len(joined) == 6
        assert set(AIR_QUALITY_VARIABLES).issubset(joined.columns)
        assert set(WEATHER_VARIABLES).issubset(joined.columns)
        assert str(joined["timestamp_utc"].dtype.tz) == "UTC"

        # Partitioned Parquet export
        parquet_root = tmp_path / "parquet"
        exported = store.export_partitioned_parquet("air_quality_hourly", parquet_root)
        parquet_files = list(exported.rglob("*.parquet"))
        assert len(parquet_files) >= 1


def test_duckdb_store_reconcile_predictions_with_actuals() -> None:
    duckdb_store_cls = _import_duckdb_store()
    # Build 30 hours of AQ actuals starting 2025-01-23 00:00 UTC
    aq_df = _make_valid_aq_df(hours=30)
    pred_df = _make_valid_predictions_df()

    with duckdb_store_cls(":memory:") as store:
        store.upsert_air_quality(aq_df)
        store.upsert_predictions(pred_df)

        # At as_of = +12h, only the +6h prediction is reconcilable (not +24h).
        partial = store.reconcile_predictions_with_actuals(
            city_id="bangkok",
            as_of_utc="2025-01-23T12:00:00Z",
        )
        assert len(partial) == 1
        assert int(partial.loc[0, "horizon_h"]) == 6

        # Without as_of cutoff, both +6h and +24h reconcile.
        full = store.reconcile_predictions_with_actuals(city_id="bangkok")
        assert len(full) == 2
        assert set(full["horizon_h"].tolist()) == {6, 24}


# ---------------------------------------------------------------------------
# Open-Meteo Client Offline Tests (Chunker, MockTransport, Backoff, Pacer)
# ---------------------------------------------------------------------------


def test_quarterly_chunker_730_days_matches_6x91_plus_2x92() -> None:
    end = date(2025, 12, 31)
    chunks = build_quarterly_chunks(end, total_days=730)
    assert len(chunks) == 8

    lengths = [(c_end - c_start).days + 1 for c_start, c_end in chunks]
    assert lengths == [91, 91, 91, 91, 91, 91, 92, 92]
    assert sum(lengths) == 730
    assert chunks[-1][1] == end

    # Contiguous and non-overlapping
    for prev, curr in zip(chunks, chunks[1:], strict=False):
        assert curr[0] == prev[1] + timedelta(days=1)


def test_open_meteo_client_mocked_transport_and_retry_backoff() -> None:
    calls: list[str] = []
    sleeps: list[float] = []
    clock = [0.0]

    def fake_monotonic() -> float:
        return clock[0]

    def fake_sleep(sec: float) -> None:
        sleeps.append(sec)
        clock[0] += sec

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(f"{request.url.scheme}://{request.url.host}{request.url.path}")
        # Simulate transient 429 on first request, then 503 on second, then 200.
        if len(calls) == 1:
            return httpx.Response(429, headers={"Retry-After": "0.5"})
        if len(calls) == 2:
            return httpx.Response(503)

        times = ["2025-01-23T00:00", "2025-01-23T01:00"]
        if request.url.host == "air-quality-api.open-meteo.com":
            hourly = {"time": times, **{var: [42.0, 44.0] for var in AIR_QUALITY_VARIABLES}}
            return httpx.Response(200, json={"hourly": hourly})
        hourly = {
            "time": times,
            "temperature_2m": [27.0, 26.5],
            "relative_humidity_2m": [68.0, 70.0],
            "precipitation": [0.0, 0.0],
            "wind_speed_10m": [3.5, 3.2],
            "wind_direction_10m": [120.0, 125.0],
            "boundary_layer_height": [240.0, 210.0],
            "surface_pressure": [1012.0, 1012.5],
        }
        return httpx.Response(200, json={"hourly": hourly})

    transport = httpx.MockTransport(handler)
    with OpenMeteoClient(
        pace_sec=1.0,
        max_retries=3,
        backoff_base_sec=0.25,
        transport=transport,
        sleep_fn=fake_sleep,
        monotonic_fn=fake_monotonic,
    ) as client:
        aq_df, wx_df = client.fetch_live_window(
            city_id="bangkok",
            lat=13.7563,
            lon=100.5018,
            validate=HAS_PANDERA,
        )

    assert len(aq_df) == 2
    assert len(wx_df) == 2
    assert str(aq_df["timestamp_utc"].dtype.tz) == "UTC"
    assert str(wx_df["timestamp_utc"].dtype.tz) == "UTC"
    # 2 retries (429 + 503) + 1 successful AQ + 1 successful Weather = 4 HTTP calls
    assert len(calls) == 4
    assert calls[0] == AIR_QUALITY_URL
    assert calls[-1] == WEATHER_FORECAST_URL
    # Backoff sleep (0.5 from Retry-After, 0.5 from 0.25*2^1) and pacing sleeps occurred
    assert any(s == pytest.approx(0.5) for s in sleeps)
    assert any(s == pytest.approx(1.0) for s in sleeps)


def test_open_meteo_historical_and_era5_endpoints_mocked() -> None:
    seen_urls: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen_urls.append(f"{request.url.scheme}://{request.url.host}{request.url.path}")
        times = ["2025-01-01T00:00", "2025-01-01T01:00"]
        hourly = {
            "time": times,
            "temperature_2m": [25.0, 24.5],
            "relative_humidity_2m": [65.0, 66.0],
            "precipitation": [0.0, 0.0],
            "wind_speed_10m": [4.0, 3.8],
            "wind_direction_10m": [110.0, 115.0],
            "boundary_layer_height": [300.0, 280.0],
            "surface_pressure": [1013.0, 1013.2],
        }
        return httpx.Response(200, json={"hourly": hourly})

    transport = httpx.MockTransport(handler)
    with OpenMeteoClient(pace_sec=0.0, transport=transport) as client:
        hf = client.fetch_historical_forecast(
            city_id="bangkok",
            lat=13.7563,
            lon=100.5018,
            start_date=date(2025, 1, 1),
            end_date=date(2025, 1, 1),
            validate=HAS_PANDERA,
        )
        era5 = client.fetch_era5_archive(
            city_id="bangkok",
            lat=13.7563,
            lon=100.5018,
            start_date=date(2025, 1, 1),
            end_date=date(2025, 1, 1),
            validate=HAS_PANDERA,
        )

    assert seen_urls == [HISTORICAL_FORECAST_URL, ERA5_ARCHIVE_URL]
    assert hf["source"].unique().tolist() == ["open_meteo_historical_forecast"]
    assert era5["source"].unique().tolist() == ["open_meteo_era5"]
