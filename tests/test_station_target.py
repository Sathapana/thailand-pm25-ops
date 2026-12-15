"""Station ground-truth target: parsing, storage aggregation, features, training, scoring."""

from __future__ import annotations

import gzip
from datetime import date
from pathlib import Path

import httpx
import numpy as np
import pandas as pd
import pytest

from pm25_ops.config import load_station_targets
from pm25_ops.features.pipeline import (
    CAMS_COL,
    TARGET_COL,
    build_features,
    get_feature_columns,
    select_trainable_rows,
)
from pm25_ops.ingestion.openaq_air4thai import (
    Air4ThaiClient,
    parse_air4thai_history,
    parse_openaq_archive_csv,
)
from pm25_ops.ingestion.schemas import AIR_QUALITY_VARIABLES, WEATHER_VARIABLES
from pm25_ops.ingestion.stations import qc_station_rows
from pm25_ops.modeling.train import generate_synthetic_bangkok_data, train_and_evaluate_horizon
from pm25_ops.scoring.hourly_job import run_hourly_job
from pm25_ops.storage.duckdb_store import DuckDBStore

# --------------------------------------------------------------------------- parsing


def test_parse_air4thai_history_converts_bangkok_time_and_sentinels() -> None:
    payload = {
        "result": "OK",
        "stations": [
            {
                "stationID": "50t",
                "data": [
                    {"DATETIMEDATA": "2026-12-14 07:00:00", "PM25": 37.9},
                    {"DATETIMEDATA": "2026-12-14 08:00:00", "PM25": -1},
                    {"DATETIMEDATA": "2026-12-14 09:00:00", "PM25": None},
                ],
            },
            {"stationID": "52t", "data": [{"DATETIMEDATA": "2026-12-14 07:00:00", "PM25": 41}]},
            {"stationID": "99t", "data": []},
        ],
    }
    df = parse_air4thai_history(payload)
    assert list(df["station_id"]) == ["50t", "50t", "50t", "52t"]
    assert (df["source"] == "air4thai").all()
    # 07:00 Asia/Bangkok == 00:00 UTC
    assert df["timestamp_utc"].iloc[0] == pd.Timestamp("2026-12-14T00:00:00Z")
    assert df["pm2_5"].iloc[0] == pytest.approx(37.9)
    assert df["pm2_5"].iloc[1:3].isna().all()


def test_air4thai_fetch_history_one_request_per_station_and_chunk() -> None:
    seen: list[dict[str, str]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        params = dict(request.url.params)
        seen.append(params)
        if params["stationID"] == "35t" and params["sdate"] == "2026-11-01":
            # Server-side error payload for one station/chunk must not sink the rest.
            return httpx.Response(200, json={"result": "Error", "error": "no table"})
        rows = [{"DATETIMEDATA": f"{params['sdate']} 00:00:00", "PM25": 20.0}]
        return httpx.Response(
            200, json={"result": "OK", "stations": [{"stationID": params["stationID"], "data": rows}]}
        )

    client = Air4ThaiClient(client=httpx.Client(transport=httpx.MockTransport(handler)))
    df = client.fetch_history(["36t", "35t"], date(2026, 10, 1), date(2026, 11, 9))

    assert [p["stationID"] for p in seen] == ["36t", "36t", "35t", "35t"]
    assert (seen[0]["sdate"], seen[0]["edate"]) == ("2026-10-01", "2026-10-31")
    assert (seen[1]["sdate"], seen[1]["edate"]) == ("2026-11-01", "2026-11-09")
    assert sorted(df["station_id"].unique()) == ["35t", "36t"]
    assert len(df) == 3


def test_air4thai_fetch_history_rejects_non_alphanumeric_station_ids() -> None:
    client = Air4ThaiClient(client=httpx.Client(transport=httpx.MockTransport(lambda r: httpx.Response(500))))
    with pytest.raises(ValueError, match="Invalid Air4Thai station IDs"):
        client.fetch_history(["36t' OR 1=1 --"], date(2026, 12, 1), date(2026, 12, 2))


def test_air4thai_fetch_history_is_non_blocking_on_http_error() -> None:
    transport = httpx.MockTransport(lambda request: httpx.Response(503))
    client = Air4ThaiClient(client=httpx.Client(transport=transport))
    df = client.fetch_history(["36t"], date(2026, 12, 1), date(2026, 12, 2))
    assert df.empty
    assert list(df.columns) == ["station_id", "source", "timestamp_utc", "pm2_5"]


def test_parse_openaq_archive_csv_keeps_pm25_and_averages_sensors() -> None:
    csv = (
        '"location_id","sensors_id","location","datetime","lat","lon","parameter","units","value"\n'
        '7,1,"X","2024-01-01T08:00:00+07:00",13.7,100.5,"pm25","µg/m³",30\n'
        '7,2,"X","2024-01-01T08:00:00+07:00",13.7,100.5,"pm25","µg/m³",40\n'
        '7,3,"X","2024-01-01T08:00:00+07:00",13.7,100.5,"no2","ppm",0.03\n'
        '7,1,"X","2024-01-01T09:00:00+07:00",13.7,100.5,"pm25","µg/m³",-999\n'
    )
    df = parse_openaq_archive_csv(gzip.compress(csv.encode("utf-8")), location_id=7)
    assert len(df) == 2
    assert df["timestamp_utc"].iloc[0] == pd.Timestamp("2024-01-01T01:00:00Z")
    assert df["pm2_5"].iloc[0] == pytest.approx(35.0)
    assert np.isnan(df["pm2_5"].iloc[1])
    assert (df["source"] == "openaq_archive").all()


def test_qc_station_rows_nulls_implausible_values() -> None:
    df = pd.DataFrame({"pm2_5": [-3.0, 12.0, 1500.0, np.nan]})
    out = qc_station_rows(df, max_valid_ugm3=1000.0)
    assert out["pm2_5"].isna().tolist() == [True, False, True, True]


def test_repo_station_config_lists_ground_monitors() -> None:
    cfg = load_station_targets()
    assert cfg.aggregation == "median"
    assert cfg.for_city("chiang_mai").air4thai == ("36t", "35t")
    assert len(cfg.for_city("bangkok").air4thai) == 6
    # BMA sensors (bkp*) and mobile units (o*) are not reference monitors.
    all_ids = [s for c in cfg.cities.values() for s in c.air4thai]
    assert not any(s.startswith(("bkp", "o")) for s in all_ids)
    assert cfg.for_city("unknown").air4thai == ()


# --------------------------------------------------------------------------- storage


def _station_rows(city_id: str, station_id: str, source: str, ts: pd.DatetimeIndex, vals) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "city_id": city_id,
            "station_id": station_id,
            "source": source,
            "timestamp_utc": ts,
            "pm2_5": np.asarray(vals, dtype=float),
        }
    )


def test_city_station_target_median_min_stations_and_source_priority() -> None:
    ts = pd.date_range("2026-12-01", periods=3, freq="h", tz="UTC")
    with DuckDBStore() as store:
        store.upsert_station_pm25(_station_rows("bangkok", "50t", "air4thai", ts, [10, 20, np.nan]))
        store.upsert_station_pm25(_station_rows("bangkok", "52t", "air4thai", ts, [30, np.nan, np.nan]))
        store.upsert_station_pm25(_station_rows("bangkok", "54t", "air4thai", ts, [50, 40, np.nan]))
        # OpenAQ mirror of the same monitors: only used where Air4Thai has nothing.
        store.upsert_station_pm25(_station_rows("bangkok", "8000", "openaq_archive", ts, [99, 99, 77]))

        tgt = store.query_city_station_target("bangkok")
        assert tgt["pm2_5"].tolist() == [30.0, 30.0, 77.0]
        assert tgt["n_stations"].tolist() == [3, 2, 1]
        assert tgt["target_source"].tolist() == ["air4thai", "air4thai", "openaq_archive"]

        strict = store.query_city_station_target("bangkok", min_stations=3)
        assert strict["timestamp_utc"].tolist() == [ts[0]]


def test_station_upsert_is_idempotent_and_missing_reading_never_erases_value() -> None:
    ts = pd.date_range("2026-12-01", periods=2, freq="h", tz="UTC")
    with DuckDBStore() as store:
        store.upsert_station_pm25(_station_rows("chiang_mai", "36t", "air4thai", ts, [25, 26]))
        store.upsert_station_pm25(_station_rows("chiang_mai", "36t", "air4thai", ts, [np.nan, 27]))
        raw = store.query_station_pm25("chiang_mai")
        assert len(raw) == 2
        assert raw["pm2_5"].tolist() == [25.0, 27.0]


def test_station_upsert_rejects_negative_values() -> None:
    ts = pd.date_range("2026-12-01", periods=1, freq="h", tz="UTC")
    with DuckDBStore() as store, pytest.raises(ValueError, match="non-negative"):
        store.upsert_station_pm25(_station_rows("bangkok", "50t", "air4thai", ts, [-1]))


def _seed_store(store: DuckDBStore, n_hours: int = 24 * 40, city_id: str = "bangkok") -> pd.DataFrame:
    """Synthetic world: ``pm2_5`` is the station truth, CAMS is a coarse biased copy."""
    syn = generate_synthetic_bangkok_data(n_hours=n_hours, seed=3, city_id=city_id)
    cams_at_t = np.clip(
        0.8 * syn["pm2_5"].rolling(6, min_periods=1).mean() + 6.0, 0.0, None
    ).to_numpy()
    aq = pd.DataFrame({"city_id": city_id, "source": "open_meteo_aq", "timestamp_utc": syn["timestamp_utc"]})
    for var in AIR_QUALITY_VARIABLES:
        aq[var] = cams_at_t if var == "pm2_5" else 10.0
    wx = syn[["city_id", "timestamp_utc", *WEATHER_VARIABLES]].copy()
    wx["source"] = "open_meteo_historical_forecast"
    store.upsert_air_quality(aq, validate=False)
    store.upsert_weather(wx, validate=False)

    rng = np.random.default_rng(0)
    for sid in ("50t", "52t", "54t"):
        vals = syn["pm2_5"].to_numpy() + rng.normal(0, 1.0, n_hours)
        store.upsert_station_pm25(
            _station_rows(city_id, sid, "air4thai", syn["timestamp_utc"], np.clip(vals, 0, None))
        )
    return pd.DataFrame({"timestamp_utc": syn["timestamp_utc"], "cams": cams_at_t})


def test_build_training_frame_uses_station_target_and_keeps_cams_covariate() -> None:
    with DuckDBStore() as store:
        world = _seed_store(store, n_hours=24 * 5)
        ts = world["timestamp_utc"]
        # Short gap (2h) is interpolated, long gap (6h) is left missing.
        store.conn.execute(
            "UPDATE station_pm25_hourly SET pm2_5 = NULL WHERE timestamp_utc IN (?, ?)",
            [ts.iloc[10].to_pydatetime(), ts.iloc[11].to_pydatetime()],
        )
        store.conn.execute(
            "UPDATE station_pm25_hourly SET pm2_5 = NULL WHERE timestamp_utc >= ? AND timestamp_utc <= ?",
            [ts.iloc[40].to_pydatetime(), ts.iloc[45].to_pydatetime()],
        )
        frame = store.build_training_frame("bangkok")
        station = store.query_city_station_target("bangkok").set_index("timestamp_utc")["pm2_5"]

    assert len(frame) == 24 * 5  # contiguous hourly grid
    assert frame["timestamp_utc"].diff().dropna().eq(pd.Timedelta(hours=1)).all()
    np.testing.assert_allclose(frame["cams_pm2_5"], world["cams"])
    row0 = frame.iloc[0]
    assert row0["pm2_5"] == pytest.approx(station.loc[row0["timestamp_utc"]])
    # Causal forward-fill (limit=3): 2h gap at 10..11 repeats hour 9 (no future leakage).
    assert frame.loc[[10, 11], "pm2_5_is_interpolated"].all()
    assert frame.loc[10, "pm2_5"] == pytest.approx(frame.loc[9, "pm2_5"])
    assert frame.loc[11, "pm2_5"] == pytest.approx(frame.loc[9, "pm2_5"])
    # 6h gap at 40..45: first 3 hours forward-filled from hour 39, remaining 3 stay NaN.
    assert frame.loc[40:42, "pm2_5_is_interpolated"].all()
    assert frame.loc[40:42, "pm2_5"].eq(frame.loc[39, "pm2_5"]).all()
    assert frame.loc[43:45, "pm2_5"].isna().all()
    assert not frame.loc[43:45, "pm2_5_is_interpolated"].any()


def test_build_training_frame_legacy_cams_mode_unchanged() -> None:
    with DuckDBStore() as store:
        world = _seed_store(store, n_hours=48)
        frame = store.build_training_frame("bangkok", target_source="cams")
    np.testing.assert_allclose(frame["pm2_5"], world["cams"])
    assert "cams_pm2_5" not in frame.columns


def test_reconcile_against_stations_scores_station_truth_not_cams() -> None:
    issue = pd.Timestamp("2026-12-01T00:00:00Z")
    target = issue + pd.Timedelta(hours=6)
    with DuckDBStore() as store:
        aq = pd.DataFrame({"city_id": ["bangkok"], "source": ["open_meteo_aq"], "timestamp_utc": [target]})
        for var in AIR_QUALITY_VARIABLES:
            aq[var] = 80.0  # CAMS says 80
        store.upsert_air_quality(aq, validate=False)
        store.upsert_station_pm25(_station_rows("bangkok", "50t", "air4thai", pd.DatetimeIndex([target]), [42.0]))
        store.upsert_predictions(
            pd.DataFrame(
                {
                    "city_id": ["bangkok"],
                    "forecast_issue_time_utc": [issue],
                    "target_time_utc": [target],
                    "horizon_h": [6],
                    "model_name": ["m"],
                    "y_pred": [40.0],
                }
            )
        )
        rec_station = store.reconcile_predictions_with_actuals(target_source="station")
        rec_cams = store.reconcile_predictions_with_actuals(target_source="cams")
        with pytest.raises(ValueError):
            store.reconcile_predictions_with_actuals(target_source="bogus")

    assert rec_station["y_actual"].tolist() == [42.0]
    assert rec_station["residual"].tolist() == [2.0]
    assert rec_station["actual_source"].tolist() == ["air4thai"]
    assert rec_cams["y_actual"].tolist() == [80.0]


def test_point_in_time_join_falls_back_to_open_meteo_forecast_weather() -> None:
    """Prefer open_meteo_historical_forecast and fall back to open_meteo_forecast per hour."""
    ts = pd.date_range("2026-12-01T00:00:00Z", periods=6, freq="h", tz="UTC")
    aq = pd.DataFrame({"city_id": "bangkok", "source": "open_meteo_aq", "timestamp_utc": ts})
    for var in AIR_QUALITY_VARIABLES:
        aq[var] = 30.0

    # Historical forecast covers hours 0..3 with temp=25.0
    wx_hist = pd.DataFrame(
        {"city_id": "bangkok", "source": "open_meteo_historical_forecast", "timestamp_utc": ts[:4]}
    )
    for var in WEATHER_VARIABLES:
        wx_hist[var] = 25.0 if var == "temperature_2m" else 1.0

    # Live forecast covers hours 2..5 with temp=31.0 (overlaps 2..3, extends 4..5)
    wx_live = pd.DataFrame(
        {"city_id": "bangkok", "source": "open_meteo_forecast", "timestamp_utc": ts[2:]}
    )
    for var in WEATHER_VARIABLES:
        wx_live[var] = 31.0 if var == "temperature_2m" else 2.0

    with DuckDBStore() as store:
        store.upsert_air_quality(aq, validate=False)
        store.upsert_weather(wx_hist, validate=False)
        store.upsert_weather(wx_live, validate=False)

        joined = store.point_in_time_join("bangkok")
        assert len(joined) == 6
        assert joined["weather_source"].tolist() == [
            "open_meteo_historical_forecast",
            "open_meteo_historical_forecast",
            "open_meteo_historical_forecast",
            "open_meteo_historical_forecast",
            "open_meteo_forecast",
            "open_meteo_forecast",
        ]
        assert joined["temperature_2m"].tolist() == [25.0, 25.0, 25.0, 25.0, 31.0, 31.0]


def test_fire_hotspot_coverage_start_and_attach_avoids_full_table_load(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """fire_hotspot_coverage_start() uses SQL MIN and attach_fire_features avoids full scan."""
    from pm25_ops.ingestion.stations import attach_fire_features

    ts = pd.date_range("2026-12-10T00:00:00Z", periods=24, freq="h", tz="UTC")
    hotspots = pd.DataFrame(
        {
            "source": ["VIIRS_SNPP_NRT", "VIIRS_SNPP_NRT"],
            "latitude": [13.8, 13.9],
            "longitude": [100.5, 100.6],
            "acq_time_utc": [
                pd.Timestamp("2026-11-01T06:00:00Z"),
                pd.Timestamp("2026-12-10T03:00:00Z"),
            ],
            "frp": [12.0, 18.0],
        }
    )

    with DuckDBStore() as store:
        assert store.fire_hotspot_coverage_start() is None
        store.upsert_fire_hotspots(hotspots)
        assert store.fire_hotspot_coverage_start() == pd.Timestamp("2026-11-01T06:00:00Z")

        # Fail if attach_fire_features ever calls query_fire_hotspots() unbounded
        orig_query = store.query_fire_hotspots

        def bounded_only(*, start_utc=None, end_utc=None):
            assert start_utc is not None and end_utc is not None
            return orig_query(start_utc=start_utc, end_utc=end_utc)

        monkeypatch.setattr(store, "query_fire_hotspots", bounded_only)
        frame = pd.DataFrame(
            {
                "city_id": "bangkok",
                "timestamp_utc": ts,
                "pm2_5": 35.0,
                "wind_speed_10m": 2.0,
                "wind_direction_10m": 45.0,
            }
        )
        out = attach_fire_features(store, frame, "bangkok")
        assert "fire_count_200km_24h" in out.columns
        assert out["fire_count_200km_24h"].notna().all()


def test_reconcile_joins_weather_and_thai_holiday_context() -> None:
    """Reconciled predictions include weather and holiday context for regime stratification."""
    # 2026-12-05 is Father's Day in Thailand (public holiday)
    issue = pd.Timestamp("2026-12-05T00:00:00Z")
    target = pd.Timestamp("2026-12-05T06:00:00Z")
    with DuckDBStore() as store:
        aq = pd.DataFrame({"city_id": ["bangkok"], "source": ["open_meteo_aq"], "timestamp_utc": [target]})
        for var in AIR_QUALITY_VARIABLES:
            aq[var] = 45.0
        wx = pd.DataFrame(
            {"city_id": ["bangkok"], "source": ["open_meteo_forecast"], "timestamp_utc": [target]}
        )
        for var in WEATHER_VARIABLES:
            wx[var] = 0.0
        wx["precipitation"] = 4.5
        wx["wind_speed_10m"] = 1.5
        wx["boundary_layer_height"] = 350.0

        store.upsert_air_quality(aq, validate=False)
        store.upsert_weather(wx, validate=False)
        store.upsert_station_pm25(
            _station_rows("bangkok", "50t", "air4thai", pd.DatetimeIndex([target]), [40.0])
        )
        store.upsert_predictions(
            pd.DataFrame(
                {
                    "city_id": ["bangkok"],
                    "forecast_issue_time_utc": [issue],
                    "target_time_utc": [target],
                    "horizon_h": [6],
                    "model_name": ["ridge"],
                    "y_pred": [39.0],
                }
            )
        )
        for src in ("station", "cams"):
            rec = store.reconcile_predictions_with_actuals(target_source=src)
            assert rec["precipitation"].tolist() == [4.5]
            assert rec["wind_speed_10m"].tolist() == [1.5]
            assert rec["boundary_layer_height"].tolist() == [350.0]
            assert rec["is_thai_holiday"].tolist() == [True]


# --------------------------------------------------------------------------- features


def _station_raw_frame(n_hours: int = 24 * 12) -> pd.DataFrame:
    syn = generate_synthetic_bangkok_data(n_hours=n_hours, seed=5).drop(columns=[CAMS_COL])
    syn["cams_pm2_5"] = syn["pm2_5"].rolling(6, min_periods=1).mean() * 0.8 + 5.0
    return syn


@pytest.mark.parametrize("horizon_h", [6, 24])
def test_station_features_use_cams_at_target_hour_and_causal_bias(horizon_h: int) -> None:
    raw = _station_raw_frame()
    feat = build_features(raw, horizon_h=horizon_h, include_target=True)

    np.testing.assert_allclose(
        feat[CAMS_COL].iloc[: -horizon_h].to_numpy(),
        raw["cams_pm2_5"].iloc[horizon_h:].to_numpy(),
    )
    assert feat[CAMS_COL].iloc[-horizon_h:].isna().all()
    np.testing.assert_allclose(feat["station_cams_bias_current"], raw["pm2_5"] - raw["cams_pm2_5"])
    cols = get_feature_columns(feat)
    for c in ("cams_pm2_5_current", "station_cams_bias_current", "station_cams_bias_roll_mean_24h", CAMS_COL):
        assert c in cols
    assert "cams_pm2_5" not in cols


@pytest.mark.parametrize("horizon_h", [6, 24])
def test_future_station_values_never_leak_into_station_features(horizon_h: int) -> None:
    raw = _station_raw_frame()
    cutoff = raw["timestamp_utc"].iloc[24 * 8]
    mut = raw.copy()
    future = mut["timestamp_utc"] > cutoff
    mut.loc[future, "pm2_5"] = mut.loc[future, "pm2_5"] * 50 + 400
    # CAMS at hours > t + h stays untouched: only CAMS valid at <= t + h is a declared input.
    mut.loc[mut["timestamp_utc"] > cutoff + pd.Timedelta(hours=horizon_h), "cams_pm2_5"] += 300

    f0 = build_features(raw, horizon_h=horizon_h)
    f1 = build_features(mut, horizon_h=horizon_h)
    cols = get_feature_columns(f0)
    past0 = f0.loc[f0["forecast_issue_time_utc"] <= cutoff, cols].reset_index(drop=True)
    past1 = f1.loc[f1["forecast_issue_time_utc"] <= cutoff, cols].reset_index(drop=True)
    pd.testing.assert_frame_equal(past0, past1, check_exact=True)


def test_interpolated_hours_are_never_targets() -> None:
    raw = _station_raw_frame(n_hours=72)
    raw["pm2_5_is_interpolated"] = False
    raw.loc[30, "pm2_5_is_interpolated"] = True
    feat = build_features(raw, horizon_h=6)
    assert np.isnan(feat.loc[24, TARGET_COL])
    assert feat[TARGET_COL].iloc[:66].drop(index=24).notna().all()
    # The interpolated hour is still usable as a lag/current feature.
    assert feat.loc[30, "pm2_5_current"] == pytest.approx(raw.loc[30, "pm2_5"])


def test_select_trainable_rows_requires_cams_forecast_for_station_frames() -> None:
    raw = _station_raw_frame(n_hours=72)
    raw.loc[40, "cams_pm2_5"] = np.nan
    raw.loc[10, "pm2_5"] = np.nan
    feat = build_features(raw, horizon_h=6)
    kept = select_trainable_rows(feat)
    assert kept[[TARGET_COL, "pm2_5_current", CAMS_COL]].notna().all().all()
    issue_times = set(kept["forecast_issue_time_utc"])
    assert raw["timestamp_utc"].iloc[34] not in issue_times  # CAMS gap at its target hour
    assert raw["timestamp_utc"].iloc[10] not in issue_times  # no current observation


# --------------------------------------------------------------------------- end to end


def test_training_on_station_frame_benchmarks_against_cams(tmp_path: Path) -> None:
    with DuckDBStore() as store:
        _seed_store(store, n_hours=24 * 40)
        frame = store.build_training_frame("bangkok")

    res = train_and_evaluate_horizon(
        frame,
        horizon_h=6,
        city_id="bangkok",
        n_splits=2,
        tracking_uri=str(tmp_path / "mlruns"),
        lgbm_params={"n_estimators": 30, "num_leaves": 15},
    )
    assert res["target_source"] == "station"
    assert {"raw_cams", "lgbm_cams_residual", "persistence"} <= set(res["cv_results"])
    ss = res["cv_results"][res["winner_model"]]["metrics"]["ss_cams"]
    assert ss is not None and np.isfinite(ss)


def test_hourly_job_synthetic_scores_against_station_target(tmp_path: Path) -> None:
    result = run_hourly_job(
        cities=("bangkok", "chiang_mai"),
        duckdb_path=tmp_path / "db.duckdb",
        ledger_dir=tmp_path / "ledgers",
        model_dir=None,
        synthetic_smoke=True,
    )
    assert result.target_source == "station"
    assert result.station_rows_upserted > 0
    assert result.city_target_sources == {"bangkok": "station", "chiang_mai": "station"}

    rec = pd.read_parquet(tmp_path / "ledgers" / "reconciled.parquet")
    assert not rec.empty
    assert set(rec["actual_source"]) == {"air4thai"}
    assert (tmp_path / "ledgers" / "station_target.parquet").exists()


def test_station_fetch_window_uses_bangkok_calendar_days() -> None:
    """Air4Thai reads dates as Bangkok days; 18:40 UTC is already the next day there."""
    from datetime import date

    from pm25_ops.ingestion.stations import station_fetch_window

    assert station_fetch_window(pd.Timestamp("2026-12-15T18:40Z"), 10) == (date(2026, 12, 6), date(2026, 12, 16))
    assert station_fetch_window(pd.Timestamp("2026-12-15T10:00Z"), 10) == (date(2026, 12, 5), date(2026, 12, 15))
    assert station_fetch_window(pd.Timestamp("2026-12-15T17:00"), 1) == (date(2026, 12, 15), date(2026, 12, 16))
