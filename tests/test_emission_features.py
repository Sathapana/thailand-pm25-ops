"""Emission-source features: FIRMS ingestion, fire/back-trajectory features, AOD, traffic proxy."""

from __future__ import annotations

from datetime import date
from pathlib import Path

import duckdb
import httpx
import numpy as np
import pandas as pd
import pytest
from pandera import errors as pa_errors

from pm25_ops.features.fire import (
    FIRE_FEATURE_COLUMNS,
    back_trajectory_offsets,
    compute_fire_features,
)
from pm25_ops.features.pipeline import build_features, get_feature_columns
from pm25_ops.ingestion.firms import FirmsClient, is_low_confidence, parse_firms_csv
from pm25_ops.ingestion.schemas import AirQualitySchema
from pm25_ops.ingestion.stations import attach_fire_features
from pm25_ops.storage.duckdb_store import DuckDBStore

LAT, LON = 18.7883, 98.9853  # Chiang Mai (configs/cities.yaml)
KM_PER_DEG_LON = 111.32 * np.cos(np.deg2rad(LAT))

VIIRS_CSV = (
    "latitude,longitude,bright_ti4,scan,track,acq_date,acq_time,satellite,confidence,"
    "version,bright_ti5,frp,daynight\n"
    "18.9,98.5,330.1,0.4,0.4,2026-03-01,620,N20,n,2.0NRT,295.1,12.5,D\n"
    "18.9,98.6,331.1,0.4,0.4,2026-03-01,0005,N20,l,2.0NRT,295.1,3.0,N\n"
    "-7.8,140.6,313.1,0.4,0.4,2026-03-01,0620,N20,h,2.0NRT,293.2,13.5,D\n"
)

# --------------------------------------------------------------------------- FIRMS ingestion


def test_parse_firms_csv_pads_hhmm_and_filters_bbox() -> None:
    df = parse_firms_csv(VIIRS_CSV, satellite="VIIRS_NOAA20")
    assert len(df) == 2  # Indonesian detection dropped by the region bbox
    assert (df["source"] == "VIIRS_NOAA20").all()
    assert df["acq_time_utc"].tolist() == [
        pd.Timestamp("2026-03-01T06:20Z"),
        pd.Timestamp("2026-03-01T00:05Z"),
    ]
    assert df["frp"].tolist() == [12.5, 3.0]


def test_parse_firms_csv_header_only_or_empty() -> None:
    assert parse_firms_csv("latitude,longitude,acq_date,acq_time\n", satellite="MODIS").empty
    assert parse_firms_csv("", satellite="MODIS").empty
    assert parse_firms_csv("Invalid MAP_KEY.", satellite="MODIS").empty


def test_low_confidence_rule_for_viirs_and_modis() -> None:
    conf = pd.Series(["l", "low", "n", "h", "nominal", "12", "30", "85"])
    assert is_low_confidence(conf).tolist() == [True, True, False, False, False, True, False, False]


def test_fetch_recent_uses_keyless_feeds_and_is_non_blocking() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if "modis" in request.url.path:
            return httpx.Response(503)
        return httpx.Response(200, text=VIIRS_CSV)

    client = FirmsClient(map_key="", pace_sec=0, client=httpx.Client(transport=httpx.MockTransport(handler)))
    df = client.fetch_recent()
    assert set(df["source"]) == {"VIIRS_NOAA20"}
    assert len(df) == 2


def test_fetch_history_uses_sp_then_nrt_without_overlap() -> None:
    paths: list[str] = []
    availability = (
        "data_id,min_date,max_date\n"
        "VIIRS_NOAA20_SP,2018-04-01,2026-02-10\n"
        "VIIRS_NOAA20_NRT,2026-01-01,2026-03-05\n"
        "MODIS_SP,2000-11-01,2026-02-10\n"
        "MODIS_NRT,2026-01-01,2026-03-05\n"
    )

    def handler(request: httpx.Request) -> httpx.Response:
        paths.append(request.url.path)
        if "data_availability" in request.url.path:
            return httpx.Response(200, text=availability)
        return httpx.Response(200, text="latitude,longitude,acq_date,acq_time\n")

    client = FirmsClient(map_key="KEY", pace_sec=0, client=httpx.Client(transport=httpx.MockTransport(handler)))
    client.fetch_history(date(2026, 2, 1), date(2026, 2, 20), satellites=("VIIRS_NOAA20",))

    calls = [p.split("/") for p in paths if "/api/area/" in p]
    # .../area/csv/KEY/<source>/<bbox>/<days>/<date>
    plan = [(c[5], int(c[7]), c[8]) for c in calls]
    assert plan == [
        ("VIIRS_NOAA20_SP", 5, "2026-02-01"),
        ("VIIRS_NOAA20_SP", 5, "2026-02-06"),
        ("VIIRS_NOAA20_NRT", 5, "2026-02-11"),
        ("VIIRS_NOAA20_NRT", 5, "2026-02-16"),
    ]


def test_fetch_history_requires_map_key() -> None:
    with pytest.raises(ValueError, match="FIRMS_MAP_KEY"):
        FirmsClient(map_key="").fetch_history(date(2026, 1, 1), date(2026, 1, 2))


def test_fire_hotspot_upsert_is_idempotent() -> None:
    df = parse_firms_csv(VIIRS_CSV, satellite="VIIRS_NOAA20")
    with DuckDBStore() as store:
        store.upsert_fire_hotspots(df)
        store.upsert_fire_hotspots(df)
        stored = store.query_fire_hotspots()
        window = store.query_fire_hotspots(start_utc="2026-03-01T06:00Z")
    assert len(stored) == 2
    assert len(window) == 1


# --------------------------------------------------------------------------- features


def _wind_frame(hours: int = 96, *, speed: float = 10.0, from_deg: float = 270.0) -> pd.DataFrame:
    ts = pd.date_range("2026-03-01", periods=hours, freq="h", tz="UTC")
    return pd.DataFrame(
        {"city_id": "chiang_mai", "timestamp_utc": ts, "wind_speed_10m": speed, "wind_direction_10m": from_deg}
    )


def _fire(km_east: float, km_north: float, when: pd.Timestamp, frp: float = 10.0, conf: str = "n") -> dict:
    return {
        "latitude": LAT + km_north / 110.57,
        "longitude": LON + km_east / KM_PER_DEG_LON,
        "acq_time_utc": when,
        "frp": frp,
        "confidence": conf,
    }


def test_back_trajectory_constant_westerly_and_missing_wind() -> None:
    frame = _wind_frame(30)
    dx, dy = back_trajectory_offsets(frame["timestamp_utc"], frame["wind_speed_10m"], frame["wind_direction_10m"], 24)
    # Wind from the west at 10 km/h: the air arriving now was 240 km west a day ago.
    assert np.isnan(dx[:23]).all()
    np.testing.assert_allclose(dx[23:], -240.0)
    np.testing.assert_allclose(dy[23:], 0.0, atol=1e-9)

    frame.loc[25, "wind_speed_10m"] = np.nan
    dx2, _ = back_trajectory_offsets(frame["timestamp_utc"], frame["wind_speed_10m"], frame["wind_direction_10m"], 24)
    assert np.isnan(dx2[25:]).all()  # any window containing the gap is unknown


def test_fire_counts_respect_radius_latency_window_and_upwind() -> None:
    frame = _wind_frame(96)
    t0 = frame["timestamp_utc"].iloc[60]
    fires = pd.DataFrame(
        [
            _fire(-40, 0, t0, frp=5.0),     # 40 km west (upwind)
            _fire(150, 0, t0, frp=7.0),     # 150 km east (downwind)
            _fire(0, -300, t0, frp=9.0),    # 300 km south: outside every radius
            _fire(-30, 0, t0, conf="l"),    # low confidence: ignored
        ]
    )
    out = compute_fire_features(
        frame, fires, latitude=LAT, longitude=LON, coverage_start_utc=frame["timestamp_utc"].iloc[0]
    ).set_index("timestamp_utc")

    lag = pd.Timedelta(hours=3)
    before, at, expired = t0 + lag - pd.Timedelta(hours=1), t0 + lag, t0 + lag + pd.Timedelta(hours=24)
    assert out.loc[before, "fire_count_200km_24h"] == 0
    assert out.loc[at, ["fire_count_50km_24h", "fire_count_100km_24h", "fire_count_200km_24h"]].tolist() == [1, 1, 2]
    assert out.loc[at, "fire_frp_200km_24h"] == pytest.approx(12.0)
    assert out.loc[at, "fire_upwind_count_200km_24h"] == pytest.approx(1.0)
    assert out.loc[at, "fire_upwind_frp_200km_24h"] == pytest.approx(5.0)
    assert out.loc[expired, "fire_count_200km_24h"] == 0


def test_trajectory_fire_count_only_counts_fires_the_air_passed() -> None:
    frame = _wind_frame(120)
    t0 = frame["timestamp_utc"].iloc[70]
    fires = pd.DataFrame([_fire(-300, 0, t0), _fire(300, 0, t0), _fire(-300, 150, t0)])
    out = compute_fire_features(
        frame, fires, latitude=LAT, longitude=LON, coverage_start_utc=frame["timestamp_utc"].iloc[0]
    ).set_index("timestamp_utc")
    t = t0 + pd.Timedelta(hours=5)
    # The westerly trajectory passes 300 km west (on the path), not east or 150 km north of it.
    assert out.loc[t, "traj_fire_count_48h"] == 1
    assert out.loc[t, "fire_count_200km_24h"] == 0  # far fires only reach via the trajectory


def test_fire_features_are_nan_outside_hotspot_coverage() -> None:
    frame = _wind_frame(96)
    coverage = frame["timestamp_utc"].iloc[40]
    out = compute_fire_features(frame, pd.DataFrame(), latitude=LAT, longitude=LON, coverage_start_utc=coverage)
    window_start = frame["timestamp_utc"] - pd.Timedelta(hours=3 + 48)
    inside = window_start >= coverage
    assert out.loc[~inside, "fire_count_200km_24h"].isna().all()
    for col in (
        "fire_count_50km_24h",
        "fire_count_100km_24h",
        "fire_count_200km_24h",
        "fire_frp_200km_24h",
        "fire_upwind_count_200km_24h",
        "fire_upwind_frp_200km_24h",
        "traj_fire_count_48h",
        "traj_fire_frp_48h",
    ):
        assert (out.loc[inside, col] == 0.0).all()

    unknown = compute_fire_features(frame, pd.DataFrame(), latitude=LAT, longitude=LON)
    assert unknown["fire_count_200km_24h"].isna().all()


def test_future_fires_and_future_wind_never_change_features_at_t() -> None:
    frame = _wind_frame(120, speed=8.0, from_deg=300.0)
    rng = np.random.default_rng(1)
    times = frame["timestamp_utc"].sample(60, random_state=1, replace=True).to_numpy()
    fires = pd.DataFrame(
        [_fire(float(x), float(y), pd.Timestamp(t)) for x, y, t in zip(rng.uniform(-400, 400, 60), rng.uniform(-400, 400, 60), times, strict=True)]
    )
    cutoff = frame["timestamp_utc"].iloc[80]
    base = compute_fire_features(frame, fires, latitude=LAT, longitude=LON, coverage_start_utc=frame["timestamp_utc"].iloc[0])

    fires_mut = fires.copy()
    late = fires_mut["acq_time_utc"] > cutoff - pd.Timedelta(hours=3)
    fires_mut.loc[late, "frp"] *= 100
    fires_mut = pd.concat([fires_mut, pd.DataFrame([_fire(-20, 0, cutoff - pd.Timedelta(hours=1))])])
    frame_mut = frame.copy()
    frame_mut.loc[frame_mut["timestamp_utc"] > cutoff, "wind_direction_10m"] = 90.0
    mut = compute_fire_features(frame_mut, fires_mut, latitude=LAT, longitude=LON, coverage_start_utc=frame["timestamp_utc"].iloc[0])

    cols = list(FIRE_FEATURE_COLUMNS)
    upto = frame["timestamp_utc"] <= cutoff
    pd.testing.assert_frame_equal(base.loc[upto, cols], mut.loc[upto, cols])


def test_composition_and_traffic_proxy_features() -> None:
    ts = pd.date_range("2026-04-12T17:00Z", periods=120, freq="h")  # Songkran = 13-15 Apr
    df = pd.DataFrame(
        {
            "city_id": "bangkok",
            "timestamp_utc": ts,
            "pm2_5": 30.0,
            "aerosol_optical_depth": np.linspace(0.1, 0.8, 120),
            "dust": 1.0,
            "nitrogen_dioxide": 20.0,
            "carbon_monoxide": 400.0,
        }
    )
    feat = build_features(df, horizon_h=6, include_target=False)
    np.testing.assert_allclose(feat["cams_aod_current"], df["aerosol_optical_depth"])
    for col in ("cams_aod_current", "cams_dust_current", "cams_no2_current", "cams_co_current",
                "is_working_day_target", "is_rush_hour_target"):
        assert col in get_feature_columns(feat)

    target_local = feat["target_time_utc"].dt.tz_convert("Asia/Bangkok")
    songkran = target_local.dt.date == date(2026, 4, 13)
    assert (feat.loc[songkran, "is_working_day_target"] == 0).all()
    assert (feat.loc[songkran, "is_rush_hour_target"] == 0).all()
    after_songkran = date(2026, 4, 16)  # Thursday, ordinary working day
    weekday_8am = (target_local.dt.date == after_songkran) & (target_local.dt.hour == 8)
    assert feat.loc[weekday_8am, "is_rush_hour_target"].tolist() == [1]
    weekday_noon = (target_local.dt.date == after_songkran) & (target_local.dt.hour == 12)
    assert feat.loc[weekday_noon, "is_rush_hour_target"].tolist() == [0]


def test_air_quality_schema_accepts_missing_or_empty_aerosol_columns() -> None:
    base = {
        "city_id": ["bangkok"],
        "timestamp_utc": pd.to_datetime(["2026-03-01T00:00Z"]),
        **{c: [10.0] for c in ("pm2_5", "pm10", "carbon_monoxide", "nitrogen_dioxide", "ozone", "us_aqi", "european_aqi")},
    }
    AirQualitySchema.validate(pd.DataFrame(base))
    AirQualitySchema.validate(pd.DataFrame({**base, "aerosol_optical_depth": [np.nan], "dust": [np.nan]}))
    with pytest.raises(pa_errors.SchemaError):
        AirQualitySchema.validate(pd.DataFrame({**base, "aerosol_optical_depth": [-0.1]}))


def test_store_migrates_old_air_quality_table(tmp_path: Path) -> None:
    db = tmp_path / "old.duckdb"
    con = duckdb.connect(str(db))
    con.execute(
        """CREATE TABLE air_quality_hourly (city_id VARCHAR NOT NULL, source VARCHAR NOT NULL,
        timestamp_utc TIMESTAMPTZ NOT NULL, pm2_5 DOUBLE, pm10 DOUBLE, carbon_monoxide DOUBLE,
        nitrogen_dioxide DOUBLE, ozone DOUBLE, us_aqi DOUBLE, european_aqi DOUBLE,
        ingested_at_utc TIMESTAMPTZ NOT NULL, PRIMARY KEY (city_id, source, timestamp_utc))"""
    )
    con.close()
    aq = pd.DataFrame(
        {
            "city_id": ["bangkok"],
            "source": ["open_meteo_aq"],
            "timestamp_utc": pd.to_datetime(["2026-03-01T00:00Z"]),
            **{c: [10.0] for c in ("pm2_5", "pm10", "carbon_monoxide", "nitrogen_dioxide", "ozone", "us_aqi", "european_aqi")},
            "aerosol_optical_depth": [0.42],
        }
    )
    with DuckDBStore(db) as store:
        store.upsert_air_quality(aq, validate=False)
        stored = store.query_air_quality()
        # Re-upserting without AOD must not erase the stored value.
        store.upsert_air_quality(aq.drop(columns=["aerosol_optical_depth"]), validate=False)
        again = store.query_air_quality()
    assert stored["aerosol_optical_depth"].tolist() == [0.42]
    assert again["aerosol_optical_depth"].tolist() == [0.42]
    assert np.isnan(stored["dust"].iloc[0])


def test_attach_fire_features_from_store() -> None:
    frame = _wind_frame(96)
    t0 = frame["timestamp_utc"].iloc[70]
    with DuckDBStore() as store:
        assert attach_fire_features(store, frame, "chiang_mai").equals(frame)  # no hotspots: unchanged
        hotspots = pd.DataFrame([_fire(-40, 0, t0), _fire(-60, 0, frame["timestamp_utc"].iloc[0])])
        hotspots["source"] = "VIIRS_NOAA20"
        store.upsert_fire_hotspots(hotspots)
        out = attach_fire_features(store, frame, "chiang_mai")
    assert set(FIRE_FEATURE_COLUMNS) <= set(out.columns)
    assert out["fire_count_50km_24h"].iloc[:51].isna().all()  # before coverage + 3h + 48h
    assert out.loc[out["timestamp_utc"] == t0 + pd.Timedelta(hours=3), "fire_count_50km_24h"].tolist() == [1.0]
