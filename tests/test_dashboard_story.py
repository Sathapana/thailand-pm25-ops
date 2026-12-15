"""Public dashboard: forward forecast curve, observations, plain-language copy."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from app.content import PM25_LEVELS, TEXT, classify_pm25, tr
from app.dashboard import (
    build_demo_ledgers,
    category_hit_rate,
    format_local_time,
    latest_forecast_curve,
    load_ledger_data,
    recent_observations,
    serving_model_name,
)

T0 = pd.Timestamp("2026-12-15T12:00Z")


def _pred(issue: pd.Timestamp, h: int, y: float, city: str = "bangkok") -> dict:
    return {
        "city_id": city,
        "forecast_issue_time_utc": issue,
        "target_time_utc": issue + pd.Timedelta(hours=h),
        "horizon_h": h,
        "model_name": "cams_persistence_fallback",
        "y_pred": y,
        "cams_pm2_5_forecast": y + 1,
        "y_pred_lower": y - 3,
        "y_pred_upper": y + 3,
        "created_at_utc": issue,
    }


def _ledger() -> pd.DataFrame:
    rows = []
    for k in range(48):  # hourly issues over the last 48 h, +6 h and +24 h each
        issue = T0 - pd.Timedelta(hours=47 - k)
        rows.append(_pred(issue, 6, 100.0 + k))
        rows.append(_pred(issue, 24, 200.0 + k))
    rows.append(_pred(T0, 6, 999.0, city="chiang_mai"))
    return pd.DataFrame(rows)


def test_latest_forecast_curve_stitches_next_24_hours_from_recent_issues() -> None:
    curve = latest_forecast_curve(_ledger(), "bangkok")
    assert len(curve) == 24
    expected_times = [T0 + pd.Timedelta(hours=i) for i in range(1, 25)]
    assert curve["target_time_utc"].tolist() == expected_times
    # First 6 hours come from the most recent +6 h issues, the rest from +24 h issues.
    assert curve["horizon_h"].tolist() == [6] * 6 + [24] * 18
    assert curve.iloc[0]["forecast_issue_time_utc"] == T0 - pd.Timedelta(hours=5)
    assert curve.iloc[5]["forecast_issue_time_utc"] == T0  # +6 h from the latest issue
    assert curve.iloc[-1]["forecast_issue_time_utc"] == T0
    assert curve.iloc[-1]["y_pred"] == pytest.approx(247.0)
    assert (curve["upper"] - curve["lower"]).eq(6.0).all()


def test_latest_forecast_curve_ignores_issues_after_as_of_and_other_cities() -> None:
    as_of = T0 - pd.Timedelta(hours=10)
    curve = latest_forecast_curve(_ledger(), "bangkok", as_of_utc=as_of)
    assert curve["forecast_issue_time_utc"].max() <= as_of
    assert curve["target_time_utc"].min() > as_of
    assert latest_forecast_curve(_ledger(), "khon_kaen").empty
    assert latest_forecast_curve(pd.DataFrame(), "bangkok").empty


def test_recent_observations_prefers_station_ledger_and_falls_back_to_reconciled() -> None:
    ts = pd.date_range(T0 - pd.Timedelta(hours=71), T0, freq="h")
    obs = pd.DataFrame({"city_id": "bangkok", "timestamp_utc": ts, "pm2_5": np.arange(len(ts), dtype=float)})
    recon = pd.DataFrame({"city_id": "bangkok", "target_time_utc": ts[-3:], "y_actual": [1.0, 2.0, 3.0]})

    out = recent_observations(obs, recon, "bangkok", hours=48)
    assert len(out) == 48
    assert out["timestamp_utc"].iloc[-1] == T0

    fallback = recent_observations(pd.DataFrame(), recon, "bangkok", hours=48)
    assert fallback["pm2_5"].tolist() == [1.0, 2.0, 3.0]


def test_category_hit_rate_and_serving_model() -> None:
    recon = pd.DataFrame(
        {
            "city_id": "bangkok",
            "horizon_h": 6,
            "target_time_utc": pd.date_range(T0, periods=4, freq="h"),
            "y_actual": [10.0, 20.0, 30.0, 80.0],
            "y_pred": [12.0, 30.0, 31.0, 70.0],  # same, diff, same, diff level
        }
    )
    assert category_hit_rate(recon, city_id="bangkok", horizon_h=6) == pytest.approx(0.5)
    assert category_hit_rate(recon, city_id="bangkok", horizon_h=24) is None
    assert serving_model_name(_ledger(), "bangkok") == "cams_persistence_fallback"
    assert serving_model_name(_ledger(), "khon_kaen") is None


def test_pm25_levels_follow_thai_pcd_bands() -> None:
    assert [classify_pm25(v)["key"] for v in (0, 15.0, 15.1, 25.0, 37.5, 37.6, 75.0, 75.1, 300)] == [
        "very_good", "very_good", "good", "good", "moderate",
        "unhealthy_sensitive", "unhealthy_sensitive", "unhealthy", "unhealthy",
    ]
    assert classify_pm25(None) is None
    assert classify_pm25(float("nan")) is None
    for level in PM25_LEVELS:
        assert level["th"] and level["en"] and level["advice_th"] and level["advice_en"]


def test_every_copy_key_has_thai_and_english() -> None:
    for key, entry in TEXT.items():
        assert entry.get("th") and entry.get("en"), key
    assert "{pct" in TEXT["acc_better"]["th"]
    assert tr("acc_better", "en", pct=12.3) == "This project's forecast misses 12% less than CAMS."


def test_format_local_time_uses_bangkok_time() -> None:
    assert format_local_time(pd.Timestamp("2026-12-15T16:00Z"), "th") == "15 ธ.ค. 23:00 น."
    assert format_local_time(pd.Timestamp("2026-12-15T17:00Z"), "en") == "16 Dec 00:00"
    assert format_local_time(None) == "-"


def test_demo_ledgers_include_future_forecasts_and_observations() -> None:
    demo = build_demo_ledgers(hours=48)
    assert not demo["observations"].empty
    curve = latest_forecast_curve(demo["predictions"], "chiang_mai")
    assert len(curve) == 24
    assert curve["horizon_h"].tolist() == [6] * 6 + [24] * 18


def test_load_ledger_data_reads_station_observations(tmp_path: Path) -> None:
    preds = _ledger()
    preds.to_parquet(tmp_path / "predictions.parquet", index=False)
    pd.DataFrame(
        {"city_id": ["bangkok"], "timestamp_utc": [T0], "pm2_5": [33.0], "n_stations": [5], "target_source": ["air4thai"]}
    ).to_parquet(tmp_path / "station_target.parquet", index=False)
    data = load_ledger_data(tmp_path, hf_dataset_repo="")
    assert data["is_demo"] is False
    assert data["observations"]["pm2_5"].tolist() == [33.0]
