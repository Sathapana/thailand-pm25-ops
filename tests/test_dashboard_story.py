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


def test_hf_ledgers_refresh_on_each_load_and_never_shadow_local(tmp_path: Path, monkeypatch) -> None:  # noqa: ANN001
    import app.dashboard as dash

    version = {"y": 30.0, "online": True}

    def fake_download(repo: str, cache_dir: Path, timeout_sec: float = 10.0) -> bool:
        if not version["online"]:
            return False
        cache_dir.mkdir(parents=True, exist_ok=True)
        _ledger().assign(y_pred=version["y"]).to_parquet(cache_dir / "predictions.parquet", index=False)
        return True

    monkeypatch.setattr(dash, "_download_hf_ledgers", fake_download)
    empty_local, cache = tmp_path / "local", tmp_path / "hf"

    first = load_ledger_data(empty_local, hf_dataset_repo="u/data", hf_cache_dir=cache)
    version["y"] = 41.0
    second = load_ledger_data(empty_local, hf_dataset_repo="u/data", hf_cache_dir=cache)
    version["online"] = False
    offline = load_ledger_data(empty_local, hf_dataset_repo="u/data", hf_cache_dir=cache)

    assert first["predictions"]["y_pred"].iloc[0] == 30.0
    assert second["predictions"]["y_pred"].iloc[0] == 41.0  # fresh data, not the first download
    assert offline["is_demo"] is False and offline["predictions"]["y_pred"].iloc[0] == 41.0
    assert not empty_local.exists()  # downloads never land in the local ledger dir

    empty_local.mkdir()
    _ledger().assign(y_pred=7.0).to_parquet(empty_local / "predictions.parquet", index=False)
    version["online"] = True
    local = load_ledger_data(empty_local, hf_dataset_repo="u/data", hf_cache_dir=cache)
    assert local["predictions"]["y_pred"].iloc[0] == 7.0


def test_dashboard_imports_when_not_run_from_repo_root(tmp_path: Path) -> None:
    """`streamlit run app/dashboard.py` on Streamlit Cloud puts only app/ on sys.path."""
    import subprocess
    import sys

    app_dir = Path(__file__).resolve().parents[1] / "app"
    code = (
        "import sys; sys.path[:] = [p for p in sys.path if p not in ('', '.')]; "
        f"sys.path.insert(0, {str(app_dir)!r}); "
        "import dashboard; from app.content import tr; print('ok')"
    )
    out = subprocess.run([sys.executable, "-c", code], cwd=tmp_path, capture_output=True, text=True, timeout=120)
    assert out.returncode == 0, out.stderr[-500:]
    assert out.stdout.strip().endswith("ok")


def test_streamlit_cloud_requirements_cover_dashboard_imports_and_nothing_heavy() -> None:
    """requirements.txt is what Streamlit Cloud installs: every dashboard import, no training stack."""
    import ast
    import re
    import sys

    repo = Path(__file__).resolve().parents[1]
    imported: set[str] = set()
    for name in ("dashboard.py", "content.py"):
        tree = ast.parse((repo / "app" / name).read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                imported |= {alias.name.split(".")[0] for alias in node.names}
            elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                imported.add(node.module.split(".")[0])
    third_party = imported - set(sys.stdlib_module_names) - {"app", "__future__"}
    optional = {"duckdb"}  # only for a local hitl.duckdb, guarded by try/except

    reqs = {
        re.split(r"[<>=!~\[ ;#]", line.strip(), maxsplit=1)[0].lower()
        for line in (repo / "requirements.txt").read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.lstrip().startswith("#")
    }
    assert third_party - optional <= reqs, f"missing from requirements.txt: {third_party - optional - reqs}"
    assert "pm25_ops" not in third_party
    assert "pyarrow" in reqs  # pandas.read_parquet engine
    heavy = {"-e", "mlflow", "lightgbm", "scikit-learn", "fastapi", "duckdb", "pm25_ops"}
    assert not reqs & heavy, f"dashboard requirements pull in {reqs & heavy}"


# ---- explainability -----------------------------------------------------------------------


def _expl_rows(features: list[tuple[str, str, float, float, bool]], *, base: float = 20.0, city: str = "bangkok",
               h: int = 6, issue: pd.Timestamp = T0) -> pd.DataFrame:
    total = base + sum(c for *_, c, used in features if used)
    return pd.DataFrame(
        {
            "city_id": city,
            "forecast_issue_time_utc": issue,
            "target_time_utc": issue + pd.Timedelta(hours=h),
            "horizon_h": h,
            "model_name": "ridge@2026-12-15",
            "feature": [f for f, *_ in features],
            "group": [g for _, g, *_ in features],
            "feature_value": [v for _, _, v, *_ in features],
            "imputed": False,
            "contribution": [c for *_, c, _ in features],
            "base_value": base,
            "y_pred": total,
            "in_model": [u for *_, u in features],
        }
    )


EXPL = [
    ("pm2_5_current", "recent_pm", 40.0, 6.0, True),
    ("cams_pm2_5_forecast", "cams", 35.0, 2.0, True),
    ("month_bkk_sin", "time", -0.5, 2.5, True),
    ("month_bkk_cos", "time", 0.87, 1.0, True),
    ("relative_humidity_2m", "weather", 85.0, -1.5, True),
    ("precipitation", "weather", 0.0, -0.5, True),
    ("cams_no2_current", "composition", 21.0, 0.3, True),
    ("is_rush_hour_target", "time", 1.0, 0.2, True),
    ("fire_count_200km_24h", "fires", 12.0, 0.0, False),
    ("fire_upwind_count_200km_24h", "fires", 3.0, 0.0, False),
    ("cams_co_current", "composition", 600.0, 0.0, False),
]


def test_latest_explanation_keeps_newest_issue_and_merges_calendar_cycles() -> None:
    from app.dashboard import latest_explanation

    old = _expl_rows(EXPL, issue=T0 - pd.Timedelta(hours=1))
    new = _expl_rows(EXPL)
    expl = latest_explanation(pd.concat([old, new]), "bangkok", 6)
    assert (expl["forecast_issue_time_utc"] == T0).all()
    month = expl[expl["feature"] == "month_bkk"]
    assert len(month) == 1 and month["contribution"].iloc[0] == pytest.approx(3.5)
    assert month["feature_value"].iloc[0] == 12.0  # target 18:00 UTC = 16 Dec 01:00 Bangkok
    assert not expl["feature"].str.endswith(("_sin", "_cos")).any()


def test_waterfall_steps_end_exactly_at_the_forecast() -> None:
    from app.dashboard import explanation_groups, latest_explanation, waterfall_steps

    expl = latest_explanation(_expl_rows(EXPL), "bangkok", 6)
    groups = explanation_groups(expl)
    assert groups["group"].iloc[0] == "recent_pm"  # largest absolute effect first
    assert "fires" not in set(groups["group"])  # not used by the model -> no bar
    steps = waterfall_steps(expl)
    assert steps["key"].iloc[0] == "baseline" and steps["key"].iloc[-1] == "forecast"
    assert steps["end"].iloc[-2] == pytest.approx(expl["y_pred"].iloc[0])
    assert steps["end"].iloc[-1] == pytest.approx(20.0 + 6 + 2 + 3.5 - 2.0 + 0.3 + 0.2)


def test_driver_sentences_and_summary_read_naturally() -> None:
    from app.dashboard import driver_sentences, driver_summary, latest_explanation

    expl = latest_explanation(_expl_rows(EXPL), "bangkok", 6)
    th = driver_sentences(expl, "th")
    assert th[0].startswith("**ฝุ่นที่วัดได้ช่วงที่ผ่านมา** ดันค่าขึ้น **+6.0**")
    assert "ฝุ่นที่วัดได้ตอนออกพยากรณ์ = 40.0 µg/m³" in th[0]
    en = driver_sentences(expl, "en", top=4)
    assert any("**Weather (wind, rain, humidity, mixing)**: lowers the forecast by **-2.0**" in s for s in en)
    assert any("Season (target month) = December" in s for s in en)
    assert driver_summary(expl, "en") == ["Recent measurements (+6.0)", "Season, time of day and traffic (+3.7)"]


def test_condition_indicators_use_only_their_own_inputs() -> None:
    from app.dashboard import condition_indicators, latest_explanation

    expl = latest_explanation(_expl_rows(EXPL), "bangkok", 6)
    items = {i["title"]: i for i in condition_indicators(expl, "en")}
    traffic = items["Traffic and urban combustion"]
    assert traffic["effect"] == pytest.approx(0.5)  # NO2 + rush hour only, not the season
    fires = items["Fires within 200 km (24 h)"]
    assert fires["in_model"] is False and fires["effect"] is None
    assert fires["note"] == tr("ind_fires_low", "en")
    assert items["Rain"]["effect"] == pytest.approx(-0.5)


def test_station_snapshot_median_and_missing_stations() -> None:
    from app.dashboard import station_snapshot

    rows = []
    for sid, name, vals in (("50t", "Chula", [50.0, 54.0]), ("59t", "PRD", [20.0, 23.0]),
                            ("02t", "Thon Buri", [30.0, 31.0]), ("12t", "", [10.0, np.nan])):
        for k, v in enumerate(vals):
            rows.append({"city_id": "bangkok", "station_id": sid, "station_name": name,
                         "source": "air4thai", "timestamp_utc": T0 + pd.Timedelta(hours=k), "pm2_5": v})
    snap = station_snapshot(pd.DataFrame(rows), "bangkok")
    assert snap["timestamp_utc"] == T0 + pd.Timedelta(hours=1)
    assert snap["median"] == 31.0 and snap["n_reporting"] == 3 and snap["n_total"] == 4
    assert snap["missing"] == ["12t"]  # falls back to the id when the name is unknown
    assert snap["stations"]["pm2_5"].tolist() == [54.0, 31.0, 23.0]
    assert station_snapshot(pd.DataFrame(rows), "chiang_mai") is None


def test_every_model_input_has_a_plain_language_label() -> None:
    from app.content import feature_label

    from pm25_ops.features.fire import FIRE_FEATURE_COLUMNS
    from pm25_ops.features.pipeline import (
        CAMS_COMPOSITION_SOURCES,
        CORE_FEATURE_COLUMNS,
        STATION_CAMS_FEATURE_COLUMNS,
        TRAFFIC_PROXY_FEATURE_COLUMNS,
    )

    names = [*CORE_FEATURE_COLUMNS, *STATION_CAMS_FEATURE_COLUMNS, *CAMS_COMPOSITION_SOURCES,
             *TRAFFIC_PROXY_FEATURE_COLUMNS, *FIRE_FEATURE_COLUMNS, "cams_pm2_5_forecast", "cams_anchor"]
    for name in names:
        for lang in ("th", "en"):
            assert feature_label(name, lang)[0] != name, (name, lang)


def test_demo_and_loaded_ledgers_carry_explanations(tmp_path: Path) -> None:
    from app.dashboard import latest_explanation

    demo = build_demo_ledgers(hours=48)
    expl = latest_explanation(demo["explanations"], "bangkok", 24)
    assert not expl.empty
    assert expl["base_value"].iloc[0] + expl["contribution"].sum() == pytest.approx(expl["y_pred"].iloc[0])
    assert not demo["station_readings"].empty

    _ledger().to_parquet(tmp_path / "predictions.parquet", index=False)
    _expl_rows(EXPL).to_parquet(tmp_path / "explanations.parquet", index=False)
    (tmp_path / "station_readings.parquet").write_bytes(b"not parquet")  # a bad file only hides its section
    data = load_ledger_data(tmp_path, hf_dataset_repo="")
    assert data["is_demo"] is False
    assert len(data["explanations"]) == len(EXPL) and data["station_readings"].empty


def test_demo_model_name_matches_labels_and_kind_note() -> None:
    from app.dashboard import _model_kind_note, describe_model_name

    demo = build_demo_ledgers(hours=48)
    assert set(demo["predictions"]["model_name"].unique()) == {"lgbm_cams_residual"}
    assert set(demo["reconciled"]["model_name"].unique()) == {"lgbm_cams_residual"}
    assert set(demo["explanations"]["model_name"].unique()) == {"lgbm_cams_residual@demo"}

    serving = serving_model_name(demo["predictions"], "bangkok")
    assert serving == "lgbm_cams_residual"
    assert describe_model_name(serving, "en") == ("LightGBM correcting CAMS", "-")
    assert describe_model_name(serving, "th") == ("LightGBM ปรับแก้ CAMS", "-")
    assert describe_model_name("lgbm_cams_residual@2026-12-15+abc1234", "en") == (
        "LightGBM correcting CAMS",
        "2026-12-15",
    )

    assert _model_kind_note(serving) == "why_model_lightgbm"
    assert _model_kind_note(str(demo["explanations"]["model_name"].iloc[0])) == "why_model_lightgbm"
    assert _model_kind_note("cams_persistence_fallback") == "why_model_fallback"
    assert _model_kind_note("raw_cams@2026-12-15") == "why_model_column"
    assert _model_kind_note("ridge@2026-12-15") == "why_model_ridge"


def test_forecast_at_lead_exact_fallback_and_empty() -> None:
    from app.dashboard import _forecast_at_lead

    assert _forecast_at_lead(pd.DataFrame(), T0, 6) is None

    curve = pd.DataFrame(
        [
            {"target_time_utc": T0 + pd.Timedelta(hours=4), "y_pred": 28.0},
            {"target_time_utc": T0 + pd.Timedelta(hours=6), "y_pred": 34.0},
            {"target_time_utc": T0 + pd.Timedelta(hours=20), "y_pred": 41.0},
        ]
    )
    exact = _forecast_at_lead(curve, T0, 6)
    assert exact is not None and exact["y_pred"] == pytest.approx(34.0)

    # +24h is missing, so it falls back to the latest target <= T0 + 24h (+20h).
    fallback = _forecast_at_lead(curve, T0, 24)
    assert fallback is not None and fallback["y_pred"] == pytest.approx(41.0)

    # All targets are after T0 + 2h -> None.
    assert _forecast_at_lead(curve, T0, 2) is None


def test_module_level_cache_wrappers_delegate(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from app.dashboard import _cached_drift_artifacts, _cached_hitl_incidents, _cached_ledgers

    monkeypatch.delenv("HF_DATASET_REPO", raising=False)
    ledgers = _cached_ledgers(str(tmp_path), None)
    assert ledgers["is_demo"] is True

    drift = _cached_drift_artifacts(str(tmp_path / "missing_reports"))
    assert drift["available"] is False

    hitl = _cached_hitl_incidents(str(tmp_path), str(tmp_path / "missing_reports"))
    assert hitl.empty


def test_streamlit_dashboard_apptest_smoke(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    st_testing = pytest.importorskip("streamlit.testing.v1")

    monkeypatch.setenv("PM25_LEDGER_DIR", str(tmp_path / "empty_ledgers"))
    monkeypatch.setenv("PM25_REPORT_DIR", str(tmp_path / "empty_reports"))
    monkeypatch.delenv("HF_DATASET_REPO", raising=False)

    dashboard_path = Path(__file__).resolve().parents[1] / "app" / "dashboard.py"
    at = st_testing.AppTest.from_file(str(dashboard_path), default_timeout=30).run()
    assert not at.exception
