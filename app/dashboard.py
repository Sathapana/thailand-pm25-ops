"""Public Streamlit Live Prediction-vs-Actual Observability Dashboard (Apache-2.0 stack).

Pure data loading and KPI computation helpers are kept separate from Streamlit UI
rendering so all analytics and schema contracts are 100% unit-testable offline
without requiring ``streamlit`` or ``plotly`` to be installed.
"""

from __future__ import annotations

import json
import math
import os
import urllib.error
import urllib.request
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

THAI_PCD_ORANGE = 37.5
US_EPA_UNHEALTHY = 55.4
THAI_PCD_RED = 75.1
DEFAULT_LEDGER_DIR = Path("data/ledgers")
DEFAULT_REPORT_DIR = Path("data/reports")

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

    return {
        "reconciled": reconciled_df,
        "predictions": predictions_df,
        "alerts": alerts_df,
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
        "quota_status.json",
    ):
        url = f"{base_url}/{filename}"
        dest = cache_dir / filename
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "pm25-ops-dashboard/0.1"})
            with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
                dest.write_bytes(resp.read())
            downloaded_any = True
        except (urllib.error.URLError, TimeoutError, OSError):
            continue
    return downloaded_any


def load_ledger_data(
    ledger_dir: str | Path = DEFAULT_LEDGER_DIR,
    *,
    hf_dataset_repo: str | None = None,
) -> dict[str, Any]:
    """Load persisted Parquet/JSON ledgers or fall back cleanly to Demo Mode."""
    ledger_path = Path(ledger_dir)
    reconciled_path = ledger_path / "reconciled.parquet"
    predictions_path = ledger_path / "predictions.parquet"
    alerts_path = ledger_path / "alerts.parquet"
    quota_path = ledger_path / "quota_status.json"

    has_local = reconciled_path.exists() or predictions_path.exists()
    repo_to_try = hf_dataset_repo if hf_dataset_repo is not None else os.getenv("HF_DATASET_REPO")

    if not has_local and repo_to_try:
        if _download_hf_ledgers(repo_to_try, ledger_path):
            has_local = reconciled_path.exists() or predictions_path.exists()

    if not has_local:
        return build_demo_ledgers()

    try:
        reconciled_df = (
            pd.read_parquet(reconciled_path) if reconciled_path.exists() else pd.DataFrame()
        )
        predictions_df = (
            pd.read_parquet(predictions_path) if predictions_path.exists() else pd.DataFrame()
        )
        alerts_df = pd.read_parquet(alerts_path) if alerts_path.exists() else pd.DataFrame()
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


def _render_prediction_chart(st: Any, plot_df: pd.DataFrame, city_label: str, horizon_h: int) -> None:
    """Render Prediction vs. Actual vs. Raw CAMS chart with Thai PCD & Conformal bands."""
    if plot_df.empty:
        st.info("No reconciled observations available for the selected city and horizon.")
        return

    chart_df = plot_df.sort_values("target_time_utc").copy()
    try:
        import plotly.graph_objects as go
    except ImportError:
        cols = [c for c in ("y_actual", "y_pred", "cams_pm2_5_forecast") if c in chart_df.columns]
        st.line_chart(chart_df.set_index("target_time_utc")[cols])
        st.caption(
            f"Thai PCD thresholds: Orange = {THAI_PCD_ORANGE} ug/m3 | "
            f"US EPA Red = {US_EPA_UNHEALTHY} ug/m3 | Thai PCD Red = {THAI_PCD_RED} ug/m3"
        )
        return

    fig = go.Figure()
    max_candidates = [THAI_PCD_RED + 10.0]
    for col in ("y_actual", "y_pred", "pred_upper_90", "pred_upper_80"):
        if col in chart_df.columns and chart_df[col].notna().any():
            max_candidates.append(float(chart_df[col].max()))
    y_max = max(max_candidates)

    # Thai PCD threshold reference bands
    fig.add_hrect(
        y0=THAI_PCD_ORANGE,
        y1=THAI_PCD_RED,
        fillcolor="rgba(255, 165, 0, 0.10)",
        line_width=0,
        annotation_text="Thai PCD Orange (37.5)",
        annotation_position="top left",
    )
    fig.add_hrect(
        y0=THAI_PCD_RED,
        y1=y_max * 1.1,
        fillcolor="rgba(220, 38, 38, 0.10)",
        line_width=0,
        annotation_text="Thai PCD Red (75.1)",
        annotation_position="top left",
    )
    fig.add_hline(
        y=THAI_PCD_ORANGE,
        line_dash="dash",
        line_color="orange",
        annotation_text="37.5 ug/m3",
        annotation_position="bottom right",
    )
    fig.add_hline(
        y=THAI_PCD_RED,
        line_dash="dash",
        line_color="crimson",
        annotation_text="75.1 ug/m3",
        annotation_position="bottom right",
    )

    # Shaded 90% and 80% Conformal Prediction Interval bands (outer 90% first, inner 80% second)
    if (
        "pred_lower_90" in chart_df.columns
        and "pred_upper_90" in chart_df.columns
        and chart_df["pred_lower_90"].notna().any()
        and chart_df["pred_upper_90"].notna().any()
    ):
        fig.add_trace(
            go.Scatter(
                x=chart_df["target_time_utc"],
                y=chart_df["pred_upper_90"],
                mode="lines",
                line={"width": 0},
                showlegend=False,
                hoverinfo="skip",
            )
        )
        fig.add_trace(
            go.Scatter(
                x=chart_df["target_time_utc"],
                y=chart_df["pred_lower_90"],
                mode="lines",
                line={"width": 0},
                fill="tonexty",
                fillcolor="rgba(37, 99, 235, 0.12)",
                name="90% Conformal Band",
            )
        )

    if (
        "pred_lower_80" in chart_df.columns
        and "pred_upper_80" in chart_df.columns
        and chart_df["pred_lower_80"].notna().any()
        and chart_df["pred_upper_80"].notna().any()
    ):
        fig.add_trace(
            go.Scatter(
                x=chart_df["target_time_utc"],
                y=chart_df["pred_upper_80"],
                mode="lines",
                line={"width": 0},
                showlegend=False,
                hoverinfo="skip",
            )
        )
        fig.add_trace(
            go.Scatter(
                x=chart_df["target_time_utc"],
                y=chart_df["pred_lower_80"],
                mode="lines",
                line={"width": 0},
                fill="tonexty",
                fillcolor="rgba(37, 99, 235, 0.22)",
                name="80% Conformal Band",
            )
        )

    if "y_actual" in chart_df.columns:
        fig.add_trace(
            go.Scatter(
                x=chart_df["target_time_utc"],
                y=chart_df["y_actual"],
                mode="lines",
                name="Actual PM2.5 (PCD stations)",
                line={"color": "#1f2937", "width": 2.4},
            )
        )
    if "y_pred" in chart_df.columns:
        fig.add_trace(
            go.Scatter(
                x=chart_df["target_time_utc"],
                y=chart_df["y_pred"],
                mode="lines",
                name="Model Forecast",
                line={"color": "#2563eb", "width": 2.2},
            )
        )
    if "cams_pm2_5_forecast" in chart_df.columns:
        fig.add_trace(
            go.Scatter(
                x=chart_df["target_time_utc"],
                y=chart_df["cams_pm2_5_forecast"],
                mode="lines",
                name="Raw CAMS Global",
                line={"color": "#9ca3af", "width": 1.6, "dash": "dot"},
            )
        )

    fig.update_layout(
        title=f"{city_label} — +{horizon_h}h Prediction vs. Actual vs. Raw CAMS (UTC)",
        xaxis_title="Target Timestamp (UTC)",
        yaxis_title="PM2.5 (ug/m3)",
        hovermode="x unified",
        legend={"orientation": "h", "yanchor": "bottom", "y": 1.02, "xanchor": "right", "x": 1},
        margin={"l": 40, "r": 20, "t": 60, "b": 40},
        height=440,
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


def main() -> None:
    """Render the Streamlit Live Prediction-vs-Actual Observability Dashboard."""
    import streamlit as st

    st.set_page_config(
        page_title="Thailand PM2.5 Live Observability",
        page_icon="🌫️",
        layout="wide",
    )

    st.title("Thailand Hourly PM2.5 Forecast & Live Observability")
    st.caption(
        "Apache-2.0 public observability stack (Streamlit + DuckDB/Parquet ledgers + Evidently) — "
        "Zero-CC Hugging Face Spaces Docker SDK ready."
    )

    ledger_dir = os.getenv("PM25_LEDGER_DIR", str(DEFAULT_LEDGER_DIR))
    report_dir = os.getenv("PM25_REPORT_DIR", str(DEFAULT_REPORT_DIR))
    hf_repo = os.getenv("HF_DATASET_REPO")
    if not hf_repo:
        try:
            hf_repo = st.secrets.get("HF_DATASET_REPO")
        except Exception:
            hf_repo = None
    data = load_ledger_data(ledger_dir, hf_dataset_repo=hf_repo)
    drift_data = load_drift_artifacts(report_dir)

    if data["is_demo"]:
        st.warning(
            "**Demo Mode**: No live Parquet ledgers were found in `data/ledgers/` on cold boot. "
            "Displaying deterministic 7-day Bangkok & Chiang Mai demo data. Run "
            "`python -m pm25_ops.scoring.hourly_job --cities bangkok chiang_mai` or configure "
            "`HF_DATASET_REPO` to hydrate live ledgers."
        )

    reconciled_df: pd.DataFrame = data["reconciled"]
    alerts_df: pd.DataFrame = data["alerts"]
    quota_pct = extract_quota_pct(data.get("quota_status"))

    available_cities = sorted(
        set(reconciled_df["city_id"].dropna().unique().tolist())
        if not reconciled_df.empty and "city_id" in reconciled_df.columns
        else ["bangkok", "chiang_mai"]
    )
    if not available_cities:
        available_cities = ["bangkok", "chiang_mai"]

    with st.sidebar:
        st.header("Observability Controls")
        selected_city = st.selectbox(
            "City",
            options=available_cities,
            format_func=lambda cid: CITY_DISPLAY_NAMES.get(cid, cid.replace("_", " ").title()),
        )
        selected_horizon = st.radio(
            "Forecast Horizon",
            options=[6, 24],
            format_func=lambda h: f"+{h}h",
            horizontal=True,
        )
        st.divider()
        st.markdown(
            "**Alert Hysteresis Policy**\n"
            "- Thai PCD Orange: `37.5 ug/m3`\n"
            "- Thai PCD Red: `75.1 ug/m3`\n"
            "- Min Persistence: `2h`\n"
            "- Episode Cooldown: `6h`\n\n"
            "**Dual-Gate Retrain Policy**\n"
            "- Covariate PSI alone: *Informational only*\n"
            "- Retrain: `7d MAE > 1.25x` OR `SS_CAMS < 0` for `72h`"
        )

    city_label = CITY_DISPLAY_NAMES.get(selected_city, selected_city.title())
    tab_live, tab_drift, tab_alerts = st.tabs(
        ["Live Forecast vs Actual", "Drift & Dual-Gate", "Alerts & HITL Log"]
    )

    with tab_live:
        kpis = compute_dashboard_kpis(
            reconciled_df,
            city_id=selected_city,
            horizon_h=selected_horizon,
            window_days=7,
        )

        col1, col2, col3, col4, col5 = st.columns(5)
        col1.metric(
            "7d Rolling MAE",
            f"{kpis['mae']:.2f} ug/m3" if kpis["mae"] is not None else "N/A",
            help=f"Computed over {kpis['n_samples']} reconciled hourly forecasts.",
        )
        col2.metric(
            "7d Rolling RMSE",
            f"{kpis['rmse']:.2f} ug/m3" if kpis["rmse"] is not None else "N/A",
        )
        col3.metric(
            "Peak MAE (>37.5)",
            f"{kpis['peak_mae_37_5']:.2f} ug/m3" if kpis["peak_mae_37_5"] is not None else "N/A",
            help=f"Thai PCD Orange/Red hours ({kpis['peak_samples']} samples > 37.5 ug/m3).",
        )
        ss_val = kpis["ss_cams"]
        col4.metric(
            "SS_CAMS Skill",
            f"{ss_val:+.3f}" if ss_val is not None else "N/A",
            delta="Beats CAMS" if (ss_val is not None and ss_val > 0) else "Below CAMS",
            delta_color="normal" if (ss_val is not None and ss_val > 0) else "inverse",
        )
        col5.metric(
            "Open-Meteo Daily Quota",
            f"{quota_pct:.2f}%",
            delta="Safe (<20% gate)" if quota_pct < 20.0 else "Above 20% gate",
            delta_color="normal" if quota_pct < 20.0 else "inverse",
        )

        st.subheader("Live Prediction vs. Actual vs. Raw CAMS")
        filtered = reconciled_df.copy()
        if not filtered.empty and "city_id" in filtered.columns:
            filtered = filtered[filtered["city_id"] == selected_city]
        if not filtered.empty and "horizon_h" in filtered.columns:
            filtered = filtered[filtered["horizon_h"] == selected_horizon]

        _render_prediction_chart(st, filtered, city_label, selected_horizon)

    with tab_drift:
        st.subheader("Dual-Gate Drift & Regime Observability")
        badge_label, badge_severity = get_dual_gate_badge(drift_data)
        if badge_severity == "error":
            st.error(f"**Dual-Gate Status:** {badge_label}")
        elif badge_severity == "warning":
            st.warning(f"**Dual-Gate Status:** {badge_label}")
        else:
            st.success(f"**Dual-Gate Status:** {badge_label}")

        if not drift_data["available"]:
            st.info(
                "No drift artifacts found in `data/reports/`. Run "
                "`python -m pm25_ops.monitoring.drift --ledger-dir data/ledgers "
                "--output-dir data/reports --synthetic-smoke` to generate "
                "`drift_status.json` and `evidently_report.html`."
            )
        else:
            dcol1, dcol2, dcol3 = st.columns(3)
            rolling_mae = drift_data.get("rolling_7d_mae")
            mae_ratio = drift_data.get("mae_ratio")
            neg_ss_hours = drift_data.get("consecutive_negative_ss_cams_hours", 0)

            dcol1.metric(
                "Rolling 7d Live MAE",
                f"{float(rolling_mae):.2f} ug/m3" if rolling_mae is not None else "N/A",
            )
            dcol2.metric(
                "MAE Ratio vs Baseline",
                f"{float(mae_ratio):.2f}x" if mae_ratio is not None else "N/A",
                delta="Gate: <= 1.25x",
            )
            dcol3.metric(
                "Consecutive SS_CAMS < 0",
                f"{int(neg_ss_hours)}h",
                delta="Gate: < 72h",
            )

            reasons = drift_data.get("trigger_reasons") or []
            if reasons:
                st.markdown("**Active Trigger / Diagnostic Notes:**")
                for reason in reasons:
                    st.markdown(f"- {reason}")

            cov_drift = drift_data.get("covariate_drift") or {}
            regime_res = drift_data.get("regime_residuals") or {}
            tcol1, tcol2 = st.columns(2)
            with tcol1:
                st.markdown("**Covariate Drift (PSI / Wasserstein)**")
                if cov_drift:
                    st.dataframe(
                        _format_nested_metrics_df(cov_drift, "feature"),
                        use_container_width=True,
                        hide_index=True,
                    )
                else:
                    st.caption("No covariate drift metrics recorded.")
            with tcol2:
                st.markdown("**Regime-Stratified Residuals**")
                if regime_res:
                    st.dataframe(
                        _format_nested_metrics_df(regime_res, "regime"),
                        use_container_width=True,
                        hide_index=True,
                    )
                else:
                    st.caption("No regime residual metrics recorded.")

            if drift_data.get("html"):
                st.subheader("Evidently Drift & Regression Report")
                st.components.v1.html(drift_data["html"], height=650, scrolling=True)

    with tab_alerts:
        st.subheader("Active & Recent Alert Episodes (2h Persistence / 6h Cooldown)")
        if alerts_df.empty:
            st.info("No alert episodes recorded in the current ledger window.")
        else:
            city_alerts = (
                alerts_df[alerts_df["city_id"] == selected_city]
                if "city_id" in alerts_df.columns
                else alerts_df
            )
            if city_alerts.empty:
                st.success(f"No threshold-breach episodes active for {city_label}.")
            else:
                st.dataframe(city_alerts, use_container_width=True, hide_index=True)

        st.divider()
        st.subheader("Human-in-the-Loop (HITL) Incident Qualification Log")
        hitl_df = _load_hitl_incidents(ledger_dir, report_dir)
        if hitl_df.empty:
            st.info(
                "No operator HITL incident qualifications recorded yet. Supported tags via "
                "`pm25_ops.monitoring.hitl.HITLQualificationStore`: "
                "`true_model_degradation`, `benign_regime_shift`, `policy_shock`, "
                "`upstream_cams_artifact`."
            )
        else:
            st.dataframe(hitl_df, use_container_width=True, hide_index=True)

    st.caption(
        "Data sources: Open-Meteo Air Quality (CAMS Global 0.4 deg) & Weather Forecast APIs "
        "(CC BY 4.0 non-commercial). Core stack is 100% permissive OSI."
    )


if __name__ == "__main__":
    main()
