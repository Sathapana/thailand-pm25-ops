"""Public Streamlit Live Prediction-vs-Actual Observability Dashboard (Apache-2.0 stack).

Pure data loading and KPI computation helpers are kept separate from Streamlit UI
rendering so all analytics and schema contracts are 100% unit-testable offline
without requiring ``streamlit`` or ``plotly`` to be installed.
"""

from __future__ import annotations

import json
import math
import os
import sys
import tempfile
import urllib.error
import urllib.request
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

# `streamlit run app/dashboard.py` puts only app/ on sys.path, and Streamlit Cloud does not
# run from the repo root, so `import app.content` needs the repo root added explicitly.
_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

THAI_PCD_ORANGE = 37.5
US_EPA_UNHEALTHY = 55.4
THAI_PCD_RED = 75.1
DEFAULT_LEDGER_DIR = Path("data/ledgers")
DEFAULT_REPORT_DIR = Path("data/reports")
# Ledgers downloaded from the Hugging Face Dataset live apart from DEFAULT_LEDGER_DIR, so a
# download never shadows local ledgers and is fetched again on the next refresh.
DEFAULT_HF_CACHE_DIR = Path(tempfile.gettempdir()) / "pm25_ops_hf_ledgers"
LEDGER_REFRESH_SECONDS = 600

CITY_DISPLAY_NAMES: dict[str, str] = {
    "bangkok": "Bangkok",
    "chiang_mai": "Chiang Mai",
    "khon_kaen": "Khon Kaen",
    "hat_yai": "Hat Yai",
    "rayong": "Rayong",
}


def _normalize_utc_columns(df: pd.DataFrame, cols: tuple[str, ...]) -> pd.DataFrame:
    if df.empty:
        return df
    out = df.copy()
    for col in cols:
        if col in out.columns:
            out[col] = pd.to_datetime(out[col], utc=True, errors="coerce")
    return out


def build_demo_ledgers(hours: int = 168) -> dict[str, Any]:
    """Generate deterministic 7-day Bangkok + Chiang Mai demo ledgers for cold boot."""
    rng = np.random.default_rng(42)
    now_utc = datetime.now(UTC).replace(minute=0, second=0, microsecond=0)
    target_times = [now_utc - timedelta(hours=h) for h in range(hours - 1, -1, -1)]

    reconciled_rows: list[dict[str, Any]] = []
    prediction_rows: list[dict[str, Any]] = []
    observation_rows: list[dict[str, Any]] = []

    city_profiles = {
        "bangkok": {"base": 31.0, "amp": 10.5, "episode_center": 115, "episode_peak": 26.0},
        "chiang_mai": {"base": 44.0, "amp": 14.0, "episode_center": 105, "episode_peak": 42.0},
    }

    for city_id, prof in city_profiles.items():
        idx = np.arange(hours, dtype=float)
        diurnal = prof["amp"] * np.sin(2.0 * np.pi * (idx - 3.0) / 24.0)
        haze_bump = prof["episode_peak"] * np.exp(-0.5 * ((idx - prof["episode_center"]) / 10.0) ** 2)
        actual_series = np.clip(
            prof["base"] + diurnal + haze_bump + rng.normal(0.0, 2.2, size=hours),
            6.0,
            180.0,
        )

        observation_rows.extend(
            {
                "city_id": city_id,
                "timestamp_utc": ts,
                "pm2_5": float(round(actual_series[i], 2)),
                "n_stations": 6,
                "target_source": "demo",
            }
            for i, ts in enumerate(target_times)
        )
        # Forecasts already issued for hours that have not happened yet: issue times in the
        # last h hours, targets after now. Continues the same synthetic profile.
        for horizon_h in (6, 24):
            for lead in range(1, horizon_h + 1):
                target_ts = now_utc + timedelta(hours=lead)
                issue_ts = target_ts - timedelta(hours=horizon_h)
                k = hours - 1 + lead
                expected = (
                    prof["base"]
                    + prof["amp"] * np.sin(2.0 * np.pi * (k - 3.0) / 24.0)
                    + prof["episode_peak"] * np.exp(-0.5 * ((k - prof["episode_center"]) / 10.0) ** 2)
                )
                y_hat = float(round(max(4.0, expected + rng.normal(0.0, 1.5)), 2))
                band_80 = 4.2 if horizon_h == 6 else 6.4
                band_90 = 6.0 if horizon_h == 6 else 9.2
                prediction_rows.append(
                    {
                        "city_id": city_id,
                        "forecast_issue_time_utc": issue_ts,
                        "target_time_utc": target_ts,
                        "horizon_h": horizon_h,
                        "model_name": "lightgbm_cams_residual",
                        "y_pred": y_hat,
                        "cams_pm2_5_forecast": float(round(max(4.0, expected - 2.0), 2)),
                        "y_pred_lower": round(max(0.0, y_hat - 6.0), 2),
                        "y_pred_upper": round(y_hat + 6.0, 2),
                        "pred_lower_80": round(max(0.0, y_hat - band_80), 2),
                        "pred_upper_80": round(y_hat + band_80, 2),
                        "pred_lower_90": round(max(0.0, y_hat - band_90), 2),
                        "pred_upper_90": round(y_hat + band_90, 2),
                        "created_at_utc": issue_ts,
                    }
                )

        for horizon_h in (6, 24):
            cams_noise_scale = 3.8 if horizon_h == 6 else 5.8
            model_noise_scale = 2.0 if horizon_h == 6 else 3.2
            cams_bias = -2.5 if city_id == "chiang_mai" else -1.4

            cams_series = np.clip(
                actual_series + cams_bias + rng.normal(0.0, cams_noise_scale, size=hours),
                4.0,
                180.0,
            )
            pred_series = np.clip(
                actual_series + rng.normal(0.0, model_noise_scale, size=hours),
                4.0,
                180.0,
            )

            for i, target_ts in enumerate(target_times):
                issue_ts = target_ts - timedelta(hours=horizon_h)
                y_act = float(round(actual_series[i], 2))
                y_hat = float(round(pred_series[i], 2))
                cams_hat = float(round(cams_series[i], 2))
                band_80 = 4.2 if horizon_h == 6 else 6.4
                band_90 = 6.0 if horizon_h == 6 else 9.2
                reconciled_rows.append(
                    {
                        "city_id": city_id,
                        "forecast_issue_time_utc": issue_ts,
                        "target_time_utc": target_ts,
                        "horizon_h": horizon_h,
                        "model_name": "lightgbm_cams_residual",
                        "y_pred": y_hat,
                        "cams_pm2_5_forecast": cams_hat,
                        "y_pred_lower": round(max(0.0, y_hat - 6.0), 2),
                        "y_pred_upper": round(y_hat + 6.0, 2),
                        "pred_lower_80": round(max(0.0, y_hat - band_80), 2),
                        "pred_upper_80": round(y_hat + band_80, 2),
                        "pred_lower_90": round(max(0.0, y_hat - band_90), 2),
                        "pred_upper_90": round(y_hat + band_90, 2),
                        "y_actual": y_act,
                        "residual": round(y_act - y_hat, 2),
                    }
                )
                prediction_rows.append(
                    {
                        "city_id": city_id,
                        "forecast_issue_time_utc": issue_ts,
                        "target_time_utc": target_ts,
                        "horizon_h": horizon_h,
                        "model_name": "lightgbm_cams_residual",
                        "y_pred": y_hat,
                        "cams_pm2_5_forecast": cams_hat,
                        "y_pred_lower": round(max(0.0, y_hat - 6.0), 2),
                        "y_pred_upper": round(y_hat + 6.0, 2),
                        "pred_lower_80": round(max(0.0, y_hat - band_80), 2),
                        "pred_upper_80": round(y_hat + band_80, 2),
                        "pred_lower_90": round(max(0.0, y_hat - band_90), 2),
                        "pred_upper_90": round(y_hat + band_90, 2),
                        "created_at_utc": issue_ts,
                    }
                )

    reconciled_df = _normalize_utc_columns(
        pd.DataFrame(reconciled_rows),
        ("forecast_issue_time_utc", "target_time_utc"),
    )
    predictions_df = _normalize_utc_columns(
        pd.DataFrame(prediction_rows),
        ("forecast_issue_time_utc", "target_time_utc", "created_at_utc"),
    )

    alerts_df = _normalize_utc_columns(
        pd.DataFrame(
            [
                {
                    "city_id": "bangkok",
                    "severity": "thai_pcd_orange",
                    "start_utc": now_utc - timedelta(hours=58),
                    "end_utc": now_utc - timedelta(hours=46),
                    "peak_pm2_5": 61.8,
                    "status": "resolved",
                    "suppressed_boundary_spikes": 1,
                },
                {
                    "city_id": "chiang_mai",
                    "severity": "thai_pcd_red",
                    "start_utc": now_utc - timedelta(hours=68),
                    "end_utc": now_utc - timedelta(hours=51),
                    "peak_pm2_5": 94.6,
                    "status": "active",
                    "suppressed_boundary_spikes": 2,
                },
            ]
        ),
        ("start_utc", "end_utc"),
    )

    quota_status = {
        "active_cities": 2,
        "weighted_calls_per_hour": 4.0,
        "weighted_calls_per_day": 96.0,
        "daily_cap": 10000.0,
        "daily_quota_pct": 0.96,
        "updated_at_utc": now_utc.isoformat(),
    }

    observations_df = _normalize_utc_columns(pd.DataFrame(observation_rows), ("timestamp_utc",))

    return {
        "reconciled": reconciled_df,
        "predictions": predictions_df,
        "alerts": alerts_df,
        "observations": observations_df,
        "quota_status": quota_status,
        "is_demo": True,
        "source": "demo",
    }


def _download_hf_ledgers(hf_dataset_repo: str, cache_dir: Path, timeout_sec: float = 10.0) -> bool:
    """Optionally hydrate Parquet/JSON ledger files from a public Hugging Face Dataset repo."""
    repo = hf_dataset_repo.strip().rstrip("/")
    if not repo:
        return False
    if repo.startswith(("http://", "https://")):
        base_url = repo
    else:
        base_url = f"https://huggingface.co/datasets/{repo}/resolve/main/ledgers"

    cache_dir.mkdir(parents=True, exist_ok=True)
    downloaded_any = False
    for filename in (
        "reconciled.parquet",
        "predictions.parquet",
        "alerts.parquet",
        "station_target.parquet",
        "quota_status.json",
    ):
        url = f"{base_url}/{filename}"
        dest = cache_dir / filename
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "pm25-ops-dashboard/0.1"})
            with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
                payload = resp.read()
            # Write then rename, so a concurrent reader never sees a half-written file.
            tmp = dest.with_name(dest.name + ".part")
            tmp.write_bytes(payload)
            os.replace(tmp, dest)
            downloaded_any = True
        except (urllib.error.URLError, TimeoutError, OSError):
            continue
    return downloaded_any


def _has_ledgers(path: Path) -> bool:
    return (path / "reconciled.parquet").exists() or (path / "predictions.parquet").exists()


def load_ledger_data(
    ledger_dir: str | Path = DEFAULT_LEDGER_DIR,
    *,
    hf_dataset_repo: str | None = None,
    hf_cache_dir: str | Path = DEFAULT_HF_CACHE_DIR,
) -> dict[str, Any]:
    """Load persisted Parquet/JSON ledgers or fall back cleanly to Demo Mode.

    Local ledgers in ``ledger_dir`` win. Otherwise the ledgers are downloaded afresh from
    the Hugging Face Dataset on every call (callers cache the result for a few minutes);
    when that download fails, the copy from the previous successful download is used.
    """
    ledger_path = Path(ledger_dir)
    repo_to_try = hf_dataset_repo if hf_dataset_repo is not None else os.getenv("HF_DATASET_REPO")

    if not _has_ledgers(ledger_path) and repo_to_try:
        hf_path = Path(hf_cache_dir)
        _download_hf_ledgers(repo_to_try, hf_path)
        if _has_ledgers(hf_path):
            ledger_path = hf_path

    if not _has_ledgers(ledger_path):
        return build_demo_ledgers()

    reconciled_path = ledger_path / "reconciled.parquet"
    predictions_path = ledger_path / "predictions.parquet"
    alerts_path = ledger_path / "alerts.parquet"
    observations_path = ledger_path / "station_target.parquet"
    quota_path = ledger_path / "quota_status.json"

    try:
        reconciled_df = (
            pd.read_parquet(reconciled_path) if reconciled_path.exists() else pd.DataFrame()
        )
        predictions_df = (
            pd.read_parquet(predictions_path) if predictions_path.exists() else pd.DataFrame()
        )
        alerts_df = pd.read_parquet(alerts_path) if alerts_path.exists() else pd.DataFrame()
        observations_df = (
            pd.read_parquet(observations_path) if observations_path.exists() else pd.DataFrame()
        )
    except Exception:
        return build_demo_ledgers()

    if reconciled_df.empty and predictions_df.empty:
        return build_demo_ledgers()

    reconciled_df = _normalize_utc_columns(
        reconciled_df,
        ("forecast_issue_time_utc", "target_time_utc"),
    )
    predictions_df = _normalize_utc_columns(
        predictions_df,
        ("forecast_issue_time_utc", "target_time_utc", "created_at_utc"),
    )
    alerts_df = _normalize_utc_columns(alerts_df, ("start_utc", "end_utc"))
    observations_df = _normalize_utc_columns(observations_df, ("timestamp_utc",))

    quota_status: dict[str, Any] = {}
    if quota_path.exists():
        try:
            quota_status = json.loads(quota_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            quota_status = {}

    return {
        "reconciled": reconciled_df,
        "predictions": predictions_df,
        "alerts": alerts_df,
        "observations": observations_df,
        "quota_status": quota_status,
        "is_demo": False,
        "source": str(ledger_path),
    }


def extract_quota_pct(quota_status: dict[str, Any] | None) -> float:
    """Extract Open-Meteo daily quota utilization percentage from ``quota_status.json``."""
    if not quota_status:
        return 0.96
    for key in (
        "daily_quota_pct",
        "daily_pct",
        "percent_of_daily_cap",
        "quota_pct",
        "pct_of_daily_cap",
    ):
        val = quota_status.get(key)
        if isinstance(val, (int, float)) and not math.isnan(float(val)):
            return float(val)

    calls = (
        quota_status.get("weighted_calls_per_day")
        or quota_status.get("daily_weighted_calls")
        or quota_status.get("weighted_calls_day")
    )
    cap = quota_status.get("daily_cap") or quota_status.get("daily_limit") or 10000.0
    if isinstance(calls, (int, float)) and isinstance(cap, (int, float)) and float(cap) > 0:
        return round((float(calls) / float(cap)) * 100.0, 2)
    return 0.96


def compute_dashboard_kpis(
    reconciled_df: pd.DataFrame,
    *,
    city_id: str | None = None,
    horizon_h: int | None = None,
    window_days: int = 7,
    peak_threshold: float = THAI_PCD_ORANGE,
) -> dict[str, float | int | None]:
    """Compute rolling 7-day MAE, RMSE, Peak-Episode MAE (>37.5 ug/m3), and SS_CAMS."""
    empty_result: dict[str, float | int | None] = {
        "n_samples": 0,
        "mae": None,
        "rmse": None,
        "peak_mae_37_5": None,
        "peak_samples": 0,
        "cams_mae": None,
        "ss_cams": None,
    }
    if reconciled_df is None or reconciled_df.empty:
        return empty_result

    df = reconciled_df.copy()
    if city_id is not None and "city_id" in df.columns:
        df = df[df["city_id"] == city_id]
    if horizon_h is not None and "horizon_h" in df.columns:
        df = df[df["horizon_h"] == int(horizon_h)]

    if df.empty:
        return empty_result

    if "target_time_utc" in df.columns and window_days > 0:
        ts = pd.to_datetime(df["target_time_utc"], utc=True, errors="coerce")
        max_ts = ts.max()
        if pd.notna(max_ts):
            cutoff = max_ts - pd.Timedelta(days=window_days)
            df = df[ts >= cutoff]

    if "y_actual" not in df.columns or "y_pred" not in df.columns:
        return empty_result

    valid = df.dropna(subset=["y_actual", "y_pred"])
    if valid.empty:
        return empty_result

    y_true = valid["y_actual"].astype(float).to_numpy()
    y_pred = valid["y_pred"].astype(float).to_numpy()
    abs_err = np.abs(y_true - y_pred)

    mae = float(np.mean(abs_err))
    rmse = float(np.sqrt(np.mean((y_true - y_pred) ** 2)))

    peak_mask = y_true > peak_threshold
    peak_samples = int(np.sum(peak_mask))
    peak_mae = float(np.mean(abs_err[peak_mask])) if peak_samples > 0 else None

    cams_mae: float | None = None
    ss_cams: float | None = None
    if "cams_pm2_5_forecast" in valid.columns:
        cams_valid = valid.dropna(subset=["cams_pm2_5_forecast"])
        if not cams_valid.empty:
            cams_true = cams_valid["y_actual"].astype(float).to_numpy()
            cams_pred = cams_valid["cams_pm2_5_forecast"].astype(float).to_numpy()
            cams_mae_val = float(np.mean(np.abs(cams_true - cams_pred)))
            cams_mae = cams_mae_val
            if cams_mae_val > 0.0:
                model_mae_on_cams = float(
                    np.mean(np.abs(cams_true - cams_valid["y_pred"].astype(float).to_numpy()))
                )
                ss_cams = float(1.0 - (model_mae_on_cams / cams_mae_val))

    return {
        "n_samples": int(len(valid)),
        "mae": round(mae, 3),
        "rmse": round(rmse, 3),
        "peak_mae_37_5": round(peak_mae, 3) if peak_mae is not None else None,
        "peak_samples": peak_samples,
        "cams_mae": round(cams_mae, 3) if cams_mae is not None else None,
        "ss_cams": round(ss_cams, 4) if ss_cams is not None else None,
    }


def load_drift_artifacts(report_dir: str | Path = DEFAULT_REPORT_DIR) -> dict[str, Any]:
    """Load Level 3 drift status JSON and Evidently HTML report if present.

    Returns a clean default dict with ``available=False``, ``should_retrain=False``,
    ``informational_regime_shift=False``, and ``html=None`` when artifacts are absent.
    """
    report_path = Path(report_dir)
    status_path = report_path / "drift_status.json"
    html_path = report_path / "evidently_report.html"

    result: dict[str, Any] = {
        "available": False,
        "should_retrain": False,
        "informational_regime_shift": False,
        "trigger_reasons": [],
        "rolling_7d_mae": None,
        "mae_ratio": None,
        "consecutive_negative_ss_cams_hours": 0,
        "regime_residuals": {},
        "covariate_drift": {},
        "html": None,
        "report_dir": str(report_path),
    }

    if status_path.exists():
        try:
            parsed = json.loads(status_path.read_text(encoding="utf-8"))
            if isinstance(parsed, dict):
                result.update(parsed)
                result["available"] = True
                result["should_retrain"] = bool(parsed.get("should_retrain", False))
                result["informational_regime_shift"] = bool(
                    parsed.get("informational_regime_shift", False)
                )
                reasons = parsed.get("trigger_reasons")
                result["trigger_reasons"] = list(reasons) if isinstance(reasons, list) else []
                result["regime_residuals"] = (
                    parsed["regime_residuals"]
                    if isinstance(parsed.get("regime_residuals"), dict)
                    else {}
                )
                result["covariate_drift"] = (
                    parsed["covariate_drift"]
                    if isinstance(parsed.get("covariate_drift"), dict)
                    else {}
                )
        except (OSError, json.JSONDecodeError):
            pass

    if html_path.exists():
        try:
            html_content = html_path.read_text(encoding="utf-8")
            if html_content.strip():
                result["html"] = html_content
                result["available"] = True
        except OSError:
            pass

    return result


def get_dual_gate_badge(drift_artifacts: dict[str, Any]) -> tuple[str, str]:
    """Return ``(badge_label, severity)`` for the Level 3 Dual-Gate status."""
    if drift_artifacts.get("should_retrain"):
        return ("Model Degradation — Retraining Triggered", "error")
    if drift_artifacts.get("informational_regime_shift"):
        return ("Informational Regime Shift — No Retrain", "warning")
    return ("Healthy", "success")


def _load_hitl_incidents(ledger_dir: str | Path, report_dir: str | Path) -> pd.DataFrame:
    """Optionally load HITL incident qualification records from Parquet, JSON, or DuckDB."""
    for base in (Path(ledger_dir), Path(report_dir)):
        parquet_path = base / "hitl_incidents.parquet"
        if parquet_path.exists():
            try:
                return pd.read_parquet(parquet_path)
            except Exception:
                pass
        json_path = base / "hitl_incidents.json"
        if json_path.exists():
            try:
                payload = json.loads(json_path.read_text(encoding="utf-8"))
                if isinstance(payload, list):
                    return pd.DataFrame(payload)
            except (OSError, json.JSONDecodeError):
                pass
        db_path = base / "hitl.duckdb"
        if db_path.exists():
            try:
                import duckdb

                with duckdb.connect(str(db_path), read_only=True) as conn:
                    tables = [row[0] for row in conn.execute("SHOW TABLES").fetchall()]
                    for tbl in ("hitl_incidents", "incident_qualifications", "hitl_qualifications"):
                        if tbl in tables:
                            return conn.execute(f"SELECT * FROM {tbl}").df()
            except Exception:
                pass
    return pd.DataFrame()


BKK_TZ = "Asia/Bangkok"
_TH_MONTHS = ("ม.ค.", "ก.พ.", "มี.ค.", "เม.ย.", "พ.ค.", "มิ.ย.", "ก.ค.", "ส.ค.", "ก.ย.", "ต.ค.", "พ.ย.", "ธ.ค.")

COLOR_ACTUAL = "#1f2937"
COLOR_FORECAST = "#257de0"
COLOR_FORECAST_BAND = "rgba(37, 125, 224, 0.16)"
COLOR_CAMS = "#8a8a8a"


def _band_columns(df: pd.DataFrame) -> tuple[str, str] | None:
    """Pick the interval columns to draw: conformal 80% if present, else the model's own band."""
    for lo, hi in (("pred_lower_80", "pred_upper_80"), ("y_pred_lower", "y_pred_upper")):
        if lo in df.columns and hi in df.columns and df[lo].notna().any() and df[hi].notna().any():
            return lo, hi
    return None


def latest_forecast_curve(
    predictions_df: pd.DataFrame,
    city_id: str,
    *,
    as_of_utc: pd.Timestamp | None = None,
) -> pd.DataFrame:
    """Best available forecast for every future hour of one city.

    Each issue produces only +6 h and +24 h points, so the curve for the next 24 hours is
    stitched from recent issues: for every target hour after ``as_of_utc`` keep the
    prediction from the most recent issue (which is also the shortest lead time).
    ``as_of_utc`` defaults to the latest issue time in the ledger.
    Returns ``target_time_utc, y_pred, lower, upper, horizon_h, forecast_issue_time_utc,
    cams_pm2_5_forecast, model_name`` sorted by target time.
    """
    cols = ["target_time_utc", "y_pred", "lower", "upper", "horizon_h",
            "forecast_issue_time_utc", "cams_pm2_5_forecast", "model_name"]
    if predictions_df is None or predictions_df.empty or "city_id" not in predictions_df.columns:
        return pd.DataFrame(columns=cols)
    df = predictions_df[predictions_df["city_id"] == city_id].copy()
    if df.empty:
        return pd.DataFrame(columns=cols)
    df["target_time_utc"] = pd.to_datetime(df["target_time_utc"], utc=True)
    df["forecast_issue_time_utc"] = pd.to_datetime(df["forecast_issue_time_utc"], utc=True)
    if as_of_utc is None:
        as_of_utc = df["forecast_issue_time_utc"].max()
    else:
        as_of_utc = pd.Timestamp(as_of_utc).tz_convert("UTC") if pd.Timestamp(as_of_utc).tzinfo else pd.Timestamp(as_of_utc).tz_localize("UTC")
    df = df[(df["target_time_utc"] > as_of_utc) & (df["forecast_issue_time_utc"] <= as_of_utc)]
    if df.empty:
        return pd.DataFrame(columns=cols)
    df = df.sort_values(["target_time_utc", "forecast_issue_time_utc", "horizon_h"])
    df = df.groupby("target_time_utc", as_index=False).tail(1)
    band = _band_columns(df)
    df["lower"] = df[band[0]].astype(float) if band else np.nan
    df["upper"] = df[band[1]].astype(float) if band else np.nan
    for col in ("cams_pm2_5_forecast", "model_name"):
        if col not in df.columns:
            df[col] = np.nan
    return df[cols].sort_values("target_time_utc").reset_index(drop=True)


def recent_observations(
    observations_df: pd.DataFrame | None,
    reconciled_df: pd.DataFrame | None,
    city_id: str,
    *,
    hours: int = 48,
) -> pd.DataFrame:
    """Hourly measured PM2.5 for one city over the trailing ``hours`` (``timestamp_utc, pm2_5``).

    Prefers the station observation ledger; falls back to the actuals inside the
    reconciled ledger when that file is missing (older deployments).
    """
    obs = pd.DataFrame(columns=["timestamp_utc", "pm2_5"])
    if observations_df is not None and not observations_df.empty and "pm2_5" in observations_df.columns:
        o = observations_df[observations_df["city_id"] == city_id]
        obs = o[["timestamp_utc", "pm2_5"]].copy()
    elif reconciled_df is not None and not reconciled_df.empty and "y_actual" in reconciled_df.columns:
        r = reconciled_df[reconciled_df["city_id"] == city_id]
        obs = (
            r[["target_time_utc", "y_actual"]]
            .rename(columns={"target_time_utc": "timestamp_utc", "y_actual": "pm2_5"})
            .drop_duplicates("timestamp_utc")
        )
    if obs.empty:
        return obs
    obs["timestamp_utc"] = pd.to_datetime(obs["timestamp_utc"], utc=True)
    obs = obs.dropna(subset=["pm2_5"]).sort_values("timestamp_utc")
    if obs.empty:
        return obs
    cutoff = obs["timestamp_utc"].max() - pd.Timedelta(hours=hours)
    return obs[obs["timestamp_utc"] > cutoff].reset_index(drop=True)


def category_hit_rate(
    reconciled_df: pd.DataFrame,
    *,
    city_id: str,
    horizon_h: int,
    window_days: int = 7,
) -> float | None:
    """Share of reconciled hours whose forecast fell in the same Thai PCD level as the actual."""
    from app.content import classify_pm25

    if reconciled_df is None or reconciled_df.empty:
        return None
    df = reconciled_df[(reconciled_df["city_id"] == city_id) & (reconciled_df["horizon_h"] == horizon_h)]
    df = df.dropna(subset=["y_actual", "y_pred"])
    if df.empty:
        return None
    ts = pd.to_datetime(df["target_time_utc"], utc=True)
    df = df[ts >= ts.max() - pd.Timedelta(days=window_days)]
    hits = [
        classify_pm25(a)["key"] == classify_pm25(p)["key"]
        for a, p in zip(df["y_actual"], df["y_pred"], strict=True)
    ]
    return float(np.mean(hits)) if hits else None


def serving_model_name(predictions_df: pd.DataFrame, city_id: str) -> str | None:
    """Model name on the most recent prediction for ``city_id``."""
    if predictions_df is None or predictions_df.empty or "model_name" not in predictions_df.columns:
        return None
    df = predictions_df[predictions_df["city_id"] == city_id]
    if df.empty:
        return None
    latest = df.sort_values("forecast_issue_time_utc").iloc[-1]
    return str(latest["model_name"])


MODEL_LABELS: dict[str, dict[str, str]] = {
    "ridge": {"th": "สมการถดถอย ridge", "en": "Ridge regression"},
    "lgbm_direct": {"th": "LightGBM", "en": "LightGBM"},
    "lgbm_cams_residual": {"th": "LightGBM ปรับแก้ CAMS", "en": "LightGBM correcting CAMS"},
    "persistence": {"th": "ค่าล่าสุด (persistence)", "en": "Latest value (persistence)"},
    "seasonal_naive_24h": {"th": "ค่าเวลาเดียวกันเมื่อวาน", "en": "Same hour yesterday"},
    "raw_cams": {"th": "CAMS ไม่ปรับแก้", "en": "Raw CAMS"},
}


def describe_model_name(model_name: str, lang: str = "th") -> tuple[str, str]:
    """``'ridge@2026-12-15+abc1234'`` -> (readable label, trained date)."""
    base, _, rest = model_name.partition("@")
    trained = rest.split("+", 1)[0] if rest else "-"
    label = MODEL_LABELS.get(base, {}).get(lang, base)
    return label, trained


def format_local_time(ts: Any, lang: str = "th") -> str:
    """Format a UTC timestamp in Bangkok time, e.g. ``15 ธ.ค. 22:00`` / ``15 Dec 22:00``."""
    if ts is None or pd.isna(ts):
        return "-"
    local = pd.Timestamp(ts).tz_convert(BKK_TZ) if pd.Timestamp(ts).tzinfo else pd.Timestamp(ts).tz_localize("UTC").tz_convert(BKK_TZ)
    if lang == "th":
        return f"{local.day} {_TH_MONTHS[local.month - 1]} {local:%H:%M} น."
    return f"{local.day} {local:%b %H:%M}"


def _to_local_naive(series: pd.Series) -> pd.Series:
    return pd.to_datetime(series, utc=True).dt.tz_convert(BKK_TZ).dt.tz_localize(None)


def _add_level_bands(fig: Any, y_max: float, lang: str) -> None:
    """Faint Thai PCD level bands behind the data, labelled at the right edge."""
    from app.content import PM25_LEVELS

    lower = 0.0
    for level in PM25_LEVELS:
        upper = min(level["max"], y_max)
        if lower >= y_max:
            break
        fig.add_hrect(
            y0=lower, y1=upper, fillcolor=level["color"], opacity=0.12, line_width=0, layer="below"
        )
        # Label in the right margin, outside the data, so it never sits on a line.
        fig.add_annotation(
            xref="paper", x=1.01, xanchor="left", y=(lower + upper) / 2, yanchor="middle",
            text=level[lang], showarrow=False, font={"size": 11, "color": "#555555"},
        )
        lower = level["max"]


def _render_timeline_chart(
    st: Any,
    observed: pd.DataFrame,
    forecast: pd.DataFrame,
    *,
    lang: str,
) -> None:
    """Measured past 48 h joined to the stitched next-24 h forecast, with a 'now' marker."""
    from app.content import tr

    if observed.empty and forecast.empty:
        st.info(tr("no_value", lang))
        return
    import plotly.graph_objects as go

    unit = " µg/m³"
    values = [10.0]
    for frame, col in ((observed, "pm2_5"), (forecast, "upper"), (forecast, "y_pred")):
        if not frame.empty and frame[col].notna().any():
            values.append(float(frame[col].max()))
    y_max = max(values) * 1.15

    fig = go.Figure()
    _add_level_bands(fig, y_max, lang)
    if not forecast.empty and forecast["lower"].notna().any():
        x_fc = _to_local_naive(forecast["target_time_utc"])
        fig.add_trace(go.Scatter(x=x_fc, y=forecast["upper"], mode="lines", line={"width": 0},
                                 showlegend=False, hoverinfo="skip"))
        fig.add_trace(go.Scatter(
            x=x_fc, y=forecast["lower"], mode="lines", line={"width": 0}, fill="tonexty",
            fillcolor=COLOR_FORECAST_BAND, name=tr("series_band", lang), legendrank=3,
            hovertemplate="%{y:.0f}" + unit + "<extra>" + tr("series_band", lang) + " (" + ("ล่าง" if lang == "th" else "low") + ")</extra>",
        ))
    if not observed.empty:
        fig.add_trace(go.Scatter(
            x=_to_local_naive(observed["timestamp_utc"]), y=observed["pm2_5"], mode="lines",
            name=tr("series_actual", lang), legendrank=1, line={"color": COLOR_ACTUAL, "width": 2},
            hovertemplate="%{y:.1f}" + unit + "<extra>" + tr("series_actual", lang) + "</extra>",
        ))
    if not forecast.empty:
        x_fc = _to_local_naive(forecast["target_time_utc"])
        fc_x, fc_y = x_fc, forecast["y_pred"]
        if not observed.empty:  # connect the forecast line to the last measurement
            last = observed.iloc[-1]
            fc_x = pd.concat([_to_local_naive(pd.Series([last["timestamp_utc"]])), x_fc], ignore_index=True)
            fc_y = pd.concat([pd.Series([last["pm2_5"]]), forecast["y_pred"]], ignore_index=True)
        fig.add_trace(go.Scatter(
            x=fc_x, y=fc_y, mode="lines", name=tr("series_forecast", lang), legendrank=2,
            line={"color": COLOR_FORECAST, "width": 2.5},
            hovertemplate="%{y:.1f}" + unit + "<extra>" + tr("series_forecast", lang) + "</extra>",
        ))
        if forecast["cams_pm2_5_forecast"].notna().any():
            fig.add_trace(go.Scatter(
                x=x_fc, y=forecast["cams_pm2_5_forecast"], mode="lines", name=tr("series_cams", lang), legendrank=4,
                line={"color": COLOR_CAMS, "width": 1.5, "dash": "dot"}, visible="legendonly",
                hovertemplate="%{y:.1f}" + unit + "<extra>CAMS</extra>",
            ))
    now_ref = None
    if not observed.empty:
        now_ref = observed["timestamp_utc"].max()
    elif not forecast.empty:
        now_ref = forecast["forecast_issue_time_utc"].max()
    if now_ref is not None:
        now_x = _to_local_naive(pd.Series([now_ref])).iloc[0]
        fig.add_vline(x=now_x, line_width=1, line_dash="dash", line_color="#666666")
        fig.add_annotation(x=now_x, y=y_max, text=tr("now_marker", lang), showarrow=False,
                           yanchor="bottom", font={"size": 12, "color": "#333333"})
    fig.update_layout(
        xaxis_title=tr("axis_time", lang),
        yaxis_title=tr("axis_pm", lang),
        yaxis={"range": [0, y_max], "gridcolor": "#ececec", "zeroline": False},
        xaxis={"gridcolor": "#f3f3f3", "tickformat": "%H:%M<br>%d/%m"},
        hovermode="x unified",
        legend={"orientation": "h", "yanchor": "bottom", "y": 1.04, "xanchor": "left", "x": 0,
                "traceorder": "normal"},
        margin={"l": 50, "r": 160, "t": 50, "b": 40},
        height=430,
        plot_bgcolor="#ffffff",
    )
    st.plotly_chart(fig, use_container_width=True)


def _render_accuracy_chart(st: Any, plot_df: pd.DataFrame, *, lang: str) -> None:
    """Past forecasts against the measurements that arrived later."""
    from app.content import tr

    if plot_df.empty:
        st.info(tr("acc_none", lang))
        return
    import plotly.graph_objects as go

    df = plot_df.sort_values("target_time_utc")
    x = _to_local_naive(df["target_time_utc"])
    unit = " µg/m³"
    values = [10.0] + [float(df[c].max()) for c in ("y_actual", "y_pred") if df[c].notna().any()]
    band = _band_columns(df)
    if band:
        values.append(float(df[band[1]].max()))
    y_max = max(values) * 1.15

    fig = go.Figure()
    _add_level_bands(fig, y_max, lang)
    if band:
        fig.add_trace(go.Scatter(x=x, y=df[band[1]], mode="lines", line={"width": 0},
                                 showlegend=False, hoverinfo="skip"))
        fig.add_trace(go.Scatter(x=x, y=df[band[0]], mode="lines", line={"width": 0}, fill="tonexty",
                                 fillcolor=COLOR_FORECAST_BAND, name=tr("series_band", lang), legendrank=3, hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=x, y=df["y_actual"], mode="lines", name=tr("series_actual", lang), legendrank=1,
                             line={"color": COLOR_ACTUAL, "width": 2},
                             hovertemplate="%{y:.1f}" + unit + "<extra>" + tr("series_actual", lang) + "</extra>"))
    fig.add_trace(go.Scatter(x=x, y=df["y_pred"], mode="lines", name=tr("series_past_forecast", lang), legendrank=2,
                             line={"color": COLOR_FORECAST, "width": 2},
                             hovertemplate="%{y:.1f}" + unit + "<extra>" + tr("series_past_forecast", lang) + "</extra>"))
    if "cams_pm2_5_forecast" in df.columns and df["cams_pm2_5_forecast"].notna().any():
        fig.add_trace(go.Scatter(x=x, y=df["cams_pm2_5_forecast"], mode="lines", name=tr("series_cams", lang), legendrank=4,
                                 line={"color": COLOR_CAMS, "width": 1.5, "dash": "dot"},
                                 hovertemplate="%{y:.1f}" + unit + "<extra>CAMS</extra>"))
    fig.update_layout(
        title={"text": tr("acc_chart_title", lang), "font": {"size": 15}},
        xaxis_title=tr("axis_time", lang),
        yaxis_title=tr("axis_pm", lang),
        yaxis={"range": [0, y_max], "gridcolor": "#ececec", "zeroline": False},
        xaxis={"gridcolor": "#f3f3f3", "tickformat": "%H:%M<br>%d/%m"},
        hovermode="x unified",
        legend={"orientation": "h", "yanchor": "bottom", "y": 1.02, "xanchor": "left", "x": 0,
                "traceorder": "normal"},
        margin={"l": 50, "r": 160, "t": 70, "b": 40},
        height=400,
        plot_bgcolor="#ffffff",
    )
    st.plotly_chart(fig, use_container_width=True)


def _format_nested_metrics_df(mapping: dict[str, Any], key_col: str) -> pd.DataFrame:
    """Flatten a dict of ``{name: metrics_dict_or_scalar}`` into a clean display DataFrame."""
    rows: list[dict[str, Any]] = []
    for name, val in mapping.items():
        if isinstance(val, dict):
            row: dict[str, Any] = {key_col: name}
            row.update(val)
            rows.append(row)
        else:
            rows.append({key_col: name, "value": val})
    return pd.DataFrame(rows)


_CARD_CSS = """
<style>
.pm-card {border: 1px solid #e5e7eb; border-radius: 10px; padding: 14px 16px; background: #ffffff; height: 100%;}
.pm-label {font-size: 0.9rem; color: #555; margin-bottom: 2px;}
.pm-value {font-size: 2.3rem; font-weight: 650; color: #191919; line-height: 1.15;}
.pm-unit {font-size: 0.95rem; font-weight: 400; color: #666;}
.pm-badge {display: inline-block; border-radius: 999px; padding: 2px 10px; font-size: 0.85rem; font-weight: 600; margin: 6px 0 4px 0;}
.pm-sub {font-size: 0.82rem; color: #666;}
.pm-advice {border-left: 6px solid; border-radius: 6px; padding: 10px 14px; background: #fafafa; margin-top: 8px;}
</style>
"""


def _value_card(label: str, value: float | None, sub: str, lang: str) -> str:
    import html as _html

    from app.content import classify_pm25, tr

    level = classify_pm25(value)
    if level is None:
        return (
            f'<div class="pm-card"><div class="pm-label">{_html.escape(label)}</div>'
            f'<div class="pm-value">–</div><div class="pm-sub">{_html.escape(tr("no_value", lang))}</div></div>'
        )
    return (
        f'<div class="pm-card"><div class="pm-label">{_html.escape(label)}</div>'
        f'<div class="pm-value">{float(value):.0f} <span class="pm-unit">µg/m³</span></div>'
        f'<span class="pm-badge" style="background:{level["color"]};color:{level["ink"]}">{_html.escape(level[lang])}</span>'
        f'<div class="pm-sub">{_html.escape(sub)}</div></div>'
    )


def _forecast_at_lead(curve: pd.DataFrame, as_of: pd.Timestamp, lead_h: int) -> pd.Series | None:
    if curve.empty:
        return None
    target = as_of + pd.Timedelta(hours=lead_h)
    exact = curve[curve["target_time_utc"] == target]
    if not exact.empty:
        return exact.iloc[0]
    later = curve[curve["target_time_utc"] <= target]
    return later.iloc[-1] if not later.empty else None


def main() -> None:
    """Render the public PM2.5 forecast dashboard."""
    import streamlit as st

    from app.content import LANGUAGES, classify_pm25, tr

    st.set_page_config(page_title="Thailand PM2.5 Forecast", page_icon="🌫️", layout="wide")
    st.markdown(_CARD_CSS, unsafe_allow_html=True)

    ledger_dir = os.getenv("PM25_LEDGER_DIR", str(DEFAULT_LEDGER_DIR))
    report_dir = os.getenv("PM25_REPORT_DIR", str(DEFAULT_REPORT_DIR))
    hf_repo = os.getenv("HF_DATASET_REPO")
    if not hf_repo:
        try:
            hf_repo = st.secrets.get("HF_DATASET_REPO")
        except Exception:
            hf_repo = None
    @st.cache_data(ttl=LEDGER_REFRESH_SECONDS, show_spinner=False)
    def _cached_ledgers(ledger_dir: str, hf_repo: str | None) -> dict[str, Any]:
        # One download/parse per 10 minutes for all visitors, not one per widget click.
        return load_ledger_data(ledger_dir, hf_dataset_repo=hf_repo or "")

    data = _cached_ledgers(ledger_dir, hf_repo)
    drift_data = load_drift_artifacts(report_dir)
    reconciled_df: pd.DataFrame = data["reconciled"]
    predictions_df: pd.DataFrame = data["predictions"]
    observations_df: pd.DataFrame = data.get("observations", pd.DataFrame())
    alerts_df: pd.DataFrame = data["alerts"]

    cities = sorted(
        set(predictions_df["city_id"].dropna().unique().tolist())
        if not predictions_df.empty and "city_id" in predictions_df.columns
        else []
    ) or ["bangkok", "chiang_mai"]

    top_left, top_city, top_lang = st.columns([5, 2, 1.4])
    with top_lang:
        lang = st.radio("ภาษา / Language", options=list(LANGUAGES), format_func=LANGUAGES.get,
                        horizontal=True, label_visibility="collapsed")
    with top_city:
        city = st.selectbox(tr("city", lang), options=cities,
                            format_func=lambda c: CITY_DISPLAY_NAMES.get(c, c.replace("_", " ").title()))
    with top_left:
        st.title(tr("page_title", lang))
    st.markdown(tr("tagline", lang))

    if data["is_demo"]:
        st.warning(tr("demo_warning", lang))

    intro_why, intro_read = st.columns(2)
    with intro_why.expander(tr("why_title", lang)):
        st.markdown(tr("why_body", lang))
    with intro_read.expander(tr("how_read_title", lang)):
        st.markdown(tr("how_read_body", lang))

    # ---- Headline: now, +6 h, +24 h ---------------------------------------------------
    observed = recent_observations(observations_df, reconciled_df, city, hours=48)
    curve = latest_forecast_curve(predictions_df, city)
    if not observed.empty:
        now_ts = observed["timestamp_utc"].iloc[-1]
        now_val = float(observed["pm2_5"].iloc[-1])
    else:
        now_ts, now_val = None, None
    as_of = curve["forecast_issue_time_utc"].max() if not curve.empty else now_ts

    cards = st.columns(3)
    cards[0].markdown(
        _value_card(tr("now_label", lang), now_val, format_local_time(now_ts, lang), lang),
        unsafe_allow_html=True,
    )
    for col, lead, key in ((cards[1], 6, "fc6_label"), (cards[2], 24, "fc24_label")):
        row = _forecast_at_lead(curve, as_of, lead) if as_of is not None else None
        if row is None:
            col.markdown(_value_card(tr(key, lang), None, "", lang), unsafe_allow_html=True)
            continue
        sub = format_local_time(row["target_time_utc"], lang)
        if pd.notna(row["lower"]) and pd.notna(row["upper"]):
            sub += f" · {tr('range', lang)} {row['lower']:.0f}–{row['upper']:.0f}"
        col.markdown(_value_card(tr(key, lang), float(row["y_pred"]), sub, lang), unsafe_allow_html=True)

    if not curve.empty:
        peak = curve.loc[curve["y_pred"].idxmax()]
        level = classify_pm25(peak["y_pred"])
        basis = tr(
            "advice_basis",
            lang,
            value=f"{float(peak['y_pred']):.0f}",
            time=format_local_time(peak["target_time_utc"], lang),
        )
        st.markdown(
            f'<div class="pm-advice" style="border-color:{level["color"]}"><b>{tr("advice_title", lang)}:</b> '
            f'{level["advice_" + lang]}<br><span class="pm-sub">'
            f"{basis}"
            "</span></div>",
            unsafe_allow_html=True,
        )

    st.subheader(tr("chart_title", lang))
    _render_timeline_chart(st, observed, curve, lang=lang)
    st.caption(tr("chart_caption", lang) + " " + tr("level_note", lang))
    model_name = serving_model_name(predictions_df, city)
    if model_name and "fallback" in model_name:
        st.caption(tr("serving_fallback", lang))
    elif model_name:
        label, trained = describe_model_name(model_name, lang)
        st.caption(tr("serving_model", lang, name=label, date=trained))
    if not curve.empty:
        with st.expander(tr("table_toggle", lang)):
            table = curve.assign(
                time=[format_local_time(t, lang) for t in curve["target_time_utc"]],
                level=[classify_pm25(v)[lang] for v in curve["y_pred"]],
            )[["time", "y_pred", "lower", "upper", "level", "horizon_h"]].round(1)
            st.dataframe(table, use_container_width=True, hide_index=True)

    # ---- Detail tabs -------------------------------------------------------------------
    tab_acc, tab_how, tab_ops = st.tabs([tr("tab_accuracy", lang), tr("tab_how", lang), tr("tab_ops", lang)])

    with tab_acc:
        st.markdown(tr("acc_intro", lang))
        horizon = st.radio(tr("horizon", lang), options=[6, 24], horizontal=True,
                           format_func=lambda h: f"+{h} " + ("ชม." if lang == "th" else "h"))
        kpis = compute_dashboard_kpis(reconciled_df, city_id=city, horizon_h=horizon, window_days=7)
        hit = category_hit_rate(reconciled_df, city_id=city, horizon_h=horizon)
        m1, m2, m3, m4 = st.columns(4)
        m1.metric(tr("acc_error", lang), f"±{kpis['mae']:.1f} µg/m³" if kpis["mae"] is not None else "–",
                  help=tr("acc_error_help", lang))
        m2.metric(tr("acc_cams", lang), f"±{kpis['cams_mae']:.1f} µg/m³" if kpis["cams_mae"] is not None else "–",
                  help=tr("acc_cams_help", lang))
        m3.metric(tr("acc_level", lang), f"{hit * 100:.0f}%" if hit is not None else "–",
                  help=tr("acc_level_help", lang))
        m4.metric(tr("acc_hours", lang), f"{kpis['n_samples']}")
        ss = kpis["ss_cams"]
        if ss is not None:
            if ss >= 0:
                st.success(tr("acc_better", lang, pct=ss * 100))
            else:
                st.warning(tr("acc_worse", lang, pct=-ss * 100))
        past = reconciled_df
        if not past.empty:
            past = past[(past["city_id"] == city) & (past["horizon_h"] == horizon)]
            ts = pd.to_datetime(past["target_time_utc"], utc=True)
            past = past[ts >= ts.max() - pd.Timedelta(days=7)] if not past.empty else past
        _render_accuracy_chart(st, past, lang=lang)
        if model_name and "fallback" in model_name:
            st.info(tr("serving_fallback", lang))

    with tab_how:
        st.markdown(tr("how_body", lang))

    with tab_ops:
        st.caption(tr("ops_intro", lang))
        _render_ops_tab(st, data, drift_data, alerts_df, city, ledger_dir, report_dir)

    updated = None
    if not predictions_df.empty and "created_at_utc" in predictions_df.columns:
        updated = pd.to_datetime(predictions_df["created_at_utc"], utc=True).max()
    st.caption(
        f"{tr('updated', lang)}: {format_local_time(updated, lang)} · "
        "Data: Air4Thai (PCD), Open-Meteo / CAMS (CC BY 4.0), NASA FIRMS."
    )


def _render_ops_tab(
    st: Any,
    data: dict[str, Any],
    drift_data: dict[str, Any],
    alerts_df: pd.DataFrame,
    city: str,
    ledger_dir: str,
    report_dir: str,
) -> None:
    """Technical view: rolling KPIs, dual-gate drift, alert episodes, HITL log, quota."""
    reconciled_df: pd.DataFrame = data["reconciled"]
    quota_pct = extract_quota_pct(data.get("quota_status"))

    st.markdown("**Rolling 7-day KPIs** (MAE, RMSE, peak-hour MAE > 37.5 µg/m³, skill vs CAMS)")
    rows = []
    for h in (6, 24):
        k = compute_dashboard_kpis(reconciled_df, city_id=city, horizon_h=h, window_days=7)
        rows.append({"horizon": f"+{h}h", **k})
    st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
    st.metric(
        "Open-Meteo daily quota",
        f"{quota_pct:.2f}%",
        delta="Safe (<20% gate)" if quota_pct < 20.0 else "Above 20% gate",
        delta_color="normal" if quota_pct < 20.0 else "inverse",
    )

    st.subheader("Dual-gate drift monitor")
    st.caption(
        "Retrain only when accuracy degrades (7-day MAE > 1.25x baseline, or skill vs CAMS < 0"
        " for 72 h). Covariate drift (PSI) alone is informational."
    )
    badge_label, badge_severity = get_dual_gate_badge(drift_data)
    {"error": st.error, "warning": st.warning}.get(badge_severity, st.success)(f"**Status:** {badge_label}")
    if not drift_data["available"]:
        st.info(
            "No drift artifacts found. Run `python -m pm25_ops.monitoring.drift --ledger-dir"
            " data/ledgers --output-dir data/reports`."
        )
    else:
        d1, d2, d3 = st.columns(3)
        rolling_mae = drift_data.get("rolling_7d_mae")
        mae_ratio = drift_data.get("mae_ratio")
        d1.metric("Rolling 7d MAE", f"{float(rolling_mae):.2f} µg/m³" if rolling_mae is not None else "N/A")
        d2.metric("MAE ratio vs baseline", f"{float(mae_ratio):.2f}x" if mae_ratio is not None else "N/A",
                  delta="Gate: <= 1.25x")
        d3.metric("Consecutive SS_CAMS < 0", f"{int(drift_data.get('consecutive_negative_ss_cams_hours', 0))}h",
                  delta="Gate: < 72h")
        for reason in drift_data.get("trigger_reasons") or []:
            st.markdown(f"- {reason}")
        c1, c2 = st.columns(2)
        cov = drift_data.get("covariate_drift") or {}
        reg = drift_data.get("regime_residuals") or {}
        with c1:
            st.markdown("**Covariate drift (PSI / Wasserstein)**")
            if cov:
                st.dataframe(_format_nested_metrics_df(cov, "feature"), use_container_width=True, hide_index=True)
        with c2:
            st.markdown("**Regime-stratified residuals**")
            if reg:
                st.dataframe(_format_nested_metrics_df(reg, "regime"), use_container_width=True, hide_index=True)
        if drift_data.get("html"):
            with st.expander("Evidently report"):
                st.components.v1.html(drift_data["html"], height=650, scrolling=True)

    st.subheader("Alert episodes (2 h persistence, 6 h cooldown)")
    city_alerts = alerts_df[alerts_df["city_id"] == city] if not alerts_df.empty and "city_id" in alerts_df.columns else alerts_df
    if city_alerts.empty:
        st.caption("No alert episodes for this city in the ledger window.")
    else:
        st.dataframe(city_alerts, use_container_width=True, hide_index=True)

    st.subheader("Human-in-the-loop incident log")
    hitl_df = _load_hitl_incidents(ledger_dir, report_dir)
    if hitl_df.empty:
        st.caption(
            "No incident qualifications yet (tags: true_model_degradation, benign_regime_shift,"
            " policy_shock, upstream_cams_artifact)."
        )
    else:
        st.dataframe(hitl_df, use_container_width=True, hide_index=True)


if __name__ == "__main__":
    main()
