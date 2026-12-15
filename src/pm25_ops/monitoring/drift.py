"""Dual-gate drift observability, regime-stratified residuals, and Evidently HTML reports.

Implements ADR-3 from ``framing-dossier.md``:
- Separates raw covariate drift (PSI / Wasserstein on ``boundary_layer_height``,
  ``precipitation``, ``wind_speed_10m``, ``pm2_5``) from regime-stratified residual drift
  (``dry-stagnant``, ``rain-washout``, ``public-holiday``, ``normal``).
- Enforces the dual-gate retraining invariant: raw covariate shift alone (e.g. Typhoon
  Yagi rain washout with small residuals) sets ``informational_regime_shift=True`` and
  ``should_retrain=False``. Retraining triggers only when 7-day rolling live MAE exceeds
  ``1.25x`` validation baseline OR ``SS_CAMS < 0`` for ``72`` consecutive hours.
- Generates an Evidently HTML report (``DataDriftPreset`` + ``RegressionPreset``) when
  ``evidently`` is installed, or a clean self-contained offline HTML fallback otherwise.

CLI usage:
    python -m pm25_ops.monitoring.drift --ledger-dir data/ledgers --output-dir data/reports
    python -m pm25_ops.monitoring.drift --ledger-dir data/ledgers --output-dir data/reports --synthetic-smoke
"""

from __future__ import annotations

import argparse
import html
import json
import logging
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from pm25_ops.config import load_thresholds
from pm25_ops.features.pipeline import add_thai_holiday_flag

logger = logging.getLogger(__name__)

COVARIATE_COLUMNS: tuple[str, ...] = (
    "boundary_layer_height",
    "precipitation",
    "wind_speed_10m",
    "pm2_5",
)

REGIME_LABELS: tuple[str, ...] = (
    "dry-stagnant",
    "rain-washout",
    "public-holiday",
    "normal",
)

DEFAULT_VALIDATION_MAE_BASELINE: float = 5.0
DEFAULT_COVARIATE_PSI_THRESHOLD: float = 0.25
DEFAULT_REGISTRY_PATH: Path = Path("artifacts/models/registry.json")


def load_registry_mae_baselines(
    registry_path: str | Path = DEFAULT_REGISTRY_PATH,
) -> dict[tuple[str, int], float]:
    """Load per-``(city_id, horizon_h)`` validation ``cv_mae`` baselines from ``registry.json``."""
    path = Path(registry_path)
    if not path.exists():
        return {}
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        logger.warning("Could not read model registry at %s: %s", path, exc)
        return {}
    models = payload.get("models")
    if not isinstance(models, dict):
        return {}
    baselines: dict[tuple[str, int], float] = {}
    for city_id, horizons in models.items():
        if not isinstance(horizons, dict):
            continue
        for horizon_key, entry in horizons.items():
            if not isinstance(entry, dict):
                continue
            cv_mae = entry.get("cv_mae")
            if cv_mae is None:
                continue
            try:
                h_int = int(horizon_key)
                val = float(cv_mae)
            except (TypeError, ValueError):
                continue
            if np.isfinite(val) and val > 0.0:
                baselines[(str(city_id), h_int)] = val
    return baselines


def tag_meteorological_regime(
    df: pd.DataFrame,
    *,
    rain_precip_mm: float = 1.0,
    stagnant_wind_ms: float = 2.0,
    stagnant_blh_m: float = 500.0,
) -> pd.DataFrame:
    """Tag each row into ``dry-stagnant``, ``rain-washout``, ``public-holiday``, or ``normal``.

    Precedence order:
    1. ``rain-washout`` when ``precipitation >= rain_precip_mm``
    2. ``public-holiday`` when ``is_thai_holiday`` (or ``is_th_holiday``) is truthy
    3. ``dry-stagnant`` when low wind (``wind_speed_10m <= stagnant_wind_ms``) and
       shallow boundary layer (``boundary_layer_height <= stagnant_blh_m``)
    4. ``normal`` otherwise

    Missing optional columns fall back to safe defaults so partial ledgers never fail.
    """
    out = df.copy()
    n_rows = len(out)
    if n_rows == 0:
        out["regime"] = pd.Series(dtype="object")
        return out

    if "precipitation" in out.columns:
        precip = pd.to_numeric(out["precipitation"], errors="coerce").fillna(0.0).to_numpy(dtype=float)
        is_rain = precip >= rain_precip_mm
    else:
        is_rain = np.zeros(n_rows, dtype=bool)

    holiday_col = (
        "is_thai_holiday"
        if "is_thai_holiday" in out.columns
        else ("is_th_holiday" if "is_th_holiday" in out.columns else None)
    )
    if holiday_col is not None:
        is_holiday = out[holiday_col].fillna(False).astype(bool).to_numpy(dtype=bool)
    else:
        ts_col = (
            "target_time_utc"
            if "target_time_utc" in out.columns
            else ("timestamp_utc" if "timestamp_utc" in out.columns else None)
        )
        if ts_col is not None:
            is_holiday = add_thai_holiday_flag(out[ts_col]).astype(bool).to_numpy(dtype=bool)
        else:
            is_holiday = np.zeros(n_rows, dtype=bool)

    has_wind = "wind_speed_10m" in out.columns
    has_blh = "boundary_layer_height" in out.columns
    if has_wind and has_blh:
        wind = pd.to_numeric(out["wind_speed_10m"], errors="coerce").to_numpy(dtype=float)
        blh = pd.to_numeric(out["boundary_layer_height"], errors="coerce").to_numpy(dtype=float)
        is_stagnant = (wind <= stagnant_wind_ms) & (blh <= stagnant_blh_m)
    elif has_wind:
        wind = pd.to_numeric(out["wind_speed_10m"], errors="coerce").to_numpy(dtype=float)
        is_stagnant = wind <= stagnant_wind_ms
    elif has_blh:
        blh = pd.to_numeric(out["boundary_layer_height"], errors="coerce").to_numpy(dtype=float)
        is_stagnant = blh <= stagnant_blh_m
    else:
        is_stagnant = np.zeros(n_rows, dtype=bool)

    regimes = np.full(n_rows, "normal", dtype=object)
    regimes[is_stagnant] = "dry-stagnant"
    regimes[is_holiday] = "public-holiday"
    regimes[is_rain] = "rain-washout"

    out["regime"] = pd.Series(regimes, index=out.index, dtype="object")
    return out


def _clean_finite_array(values: Any) -> np.ndarray:
    arr = np.asarray(values, dtype=float).ravel()
    return arr[np.isfinite(arr)]


def compute_psi(
    reference: Sequence[float] | pd.Series | np.ndarray,
    current: Sequence[float] | pd.Series | np.ndarray,
    bins: int = 10,
) -> float:
    """Compute Population Stability Index (PSI) between *reference* and *current* samples."""
    if bins < 2:
        raise ValueError("bins must be >= 2")

    ref = _clean_finite_array(reference)
    cur = _clean_finite_array(current)
    if ref.size == 0 or cur.size == 0:
        return 0.0

    quantiles = np.linspace(0.0, 1.0, bins + 1)
    edges = np.unique(np.quantile(ref, quantiles))

    if edges.size < 2:
        # Constant reference distribution (e.g., all-zero dry-season precipitation).
        combined_min = float(min(ref.min(), cur.min()))
        combined_max = float(max(ref.max(), cur.max()))
        if np.isclose(combined_min, combined_max, atol=1e-12):
            return 0.0
        edges = np.linspace(combined_min, combined_max, bins + 1)

    bin_edges = edges.astype(float).copy()
    bin_edges[0] = -np.inf
    bin_edges[-1] = np.inf

    ref_counts, _ = np.histogram(ref, bins=bin_edges)
    cur_counts, _ = np.histogram(cur, bins=bin_edges)

    eps = 1e-6
    ref_pct = np.clip(ref_counts / float(ref.size), eps, None)
    cur_pct = np.clip(cur_counts / float(cur.size), eps, None)
    ref_pct = ref_pct / ref_pct.sum()
    cur_pct = cur_pct / cur_pct.sum()

    psi = float(np.sum((cur_pct - ref_pct) * np.log(cur_pct / ref_pct)))
    return max(0.0, psi)


def compute_wasserstein(
    reference: Sequence[float] | pd.Series | np.ndarray,
    current: Sequence[float] | pd.Series | np.ndarray,
) -> float:
    """Compute 1D Wasserstein-1 (Earth Mover's) distance between *reference* and *current*."""
    ref = _clean_finite_array(reference)
    cur = _clean_finite_array(current)
    if ref.size == 0 or cur.size == 0:
        return 0.0

    try:
        from scipy.stats import wasserstein_distance

        return float(wasserstein_distance(ref, cur))
    except ImportError:  # pragma: no cover
        all_vals = np.concatenate([ref, cur])
        all_vals.sort()
        deltas = np.diff(all_vals)
        if deltas.size == 0:
            return 0.0
        ref_sorted = np.sort(ref)
        cur_sorted = np.sort(cur)
        ref_cdf = np.searchsorted(ref_sorted, all_vals[:-1], side="right") / float(ref.size)
        cur_cdf = np.searchsorted(cur_sorted, all_vals[:-1], side="right") / float(cur.size)
        return float(np.sum(np.abs(ref_cdf - cur_cdf) * deltas))


def _resolve_covariate_series(df: pd.DataFrame, col: str) -> pd.Series | None:
    if col in df.columns:
        return pd.to_numeric(df[col], errors="coerce")
    if col == "pm2_5" and "y_actual" in df.columns:
        return pd.to_numeric(df["y_actual"], errors="coerce")
    return None


def _compute_covariate_drift(
    reference_df: pd.DataFrame | None,
    current_df: pd.DataFrame,
    *,
    covariate_psi_threshold: float,
    covariates: Sequence[str] = COVARIATE_COLUMNS,
) -> dict[str, dict[str, Any]]:
    drift_map: dict[str, dict[str, Any]] = {}
    if reference_df is None or reference_df.empty or current_df.empty:
        return drift_map

    for col in covariates:
        ref_s = _resolve_covariate_series(reference_df, col)
        cur_s = _resolve_covariate_series(current_df, col)
        if ref_s is None or cur_s is None:
            continue
        ref_clean = ref_s.dropna()
        cur_clean = cur_s.dropna()
        if ref_clean.empty or cur_clean.empty:
            continue
        psi_val = compute_psi(ref_clean, cur_clean)
        wass_val = compute_wasserstein(ref_clean, cur_clean)
        drift_map[col] = {
            "psi": round(float(psi_val), 4),
            "wasserstein": round(float(wass_val), 4),
            "shifted": bool(psi_val >= covariate_psi_threshold),
            "reference_mean": round(float(ref_clean.mean()), 4),
            "current_mean": round(float(cur_clean.mean()), 4),
        }
    return drift_map


def _compute_consecutive_negative_ss_cams_hours(
    df: pd.DataFrame,
    *,
    timestamp_col: str | None,
) -> int:
    """Return the trailing streak (hours) where hourly ``SS_CAMS < 0``."""
    if df.empty or "cams_pm2_5_forecast" not in df.columns:
        return 0

    work = df.copy()
    work["y_actual"] = pd.to_numeric(work["y_actual"], errors="coerce")
    work["y_pred"] = pd.to_numeric(work["y_pred"], errors="coerce")
    work["cams_pm2_5_forecast"] = pd.to_numeric(work["cams_pm2_5_forecast"], errors="coerce")
    work = work.dropna(subset=["y_actual", "y_pred", "cams_pm2_5_forecast"])
    if work.empty:
        return 0

    work["model_ae"] = (work["y_actual"] - work["y_pred"]).abs()
    work["cams_ae"] = (work["y_actual"] - work["cams_pm2_5_forecast"]).abs()

    if timestamp_col is not None and timestamp_col in work.columns:
        hourly = (
            work.groupby(timestamp_col, sort=True)[["model_ae", "cams_ae"]]
            .mean()
            .reset_index()
        )
    else:
        hourly = work[["model_ae", "cams_ae"]].reset_index(drop=True)

    # SS_CAMS = 1 - (MAE_model / MAE_CAMS) < 0  <==>  MAE_model > MAE_CAMS
    is_negative = (hourly["model_ae"] > hourly["cams_ae"]).to_numpy(dtype=bool)
    streak = 0
    for neg in reversed(is_negative):
        if neg:
            streak += 1
        else:
            break
    return int(streak)


def _compute_regime_residuals(df: pd.DataFrame) -> dict[str, dict[str, Any]]:
    if df.empty:
        return {}

    tagged = df if "regime" in df.columns else tag_meteorological_regime(df)
    has_cams = "cams_pm2_5_forecast" in tagged.columns
    regime_stats: dict[str, dict[str, Any]] = {}

    for regime_name, grp in tagged.groupby("regime", sort=True):
        residuals = (grp["y_actual"] - grp["y_pred"]).astype(float)
        abs_err = residuals.abs()
        mae = float(abs_err.mean())
        rmse = float(np.sqrt(np.mean(np.square(residuals))))
        mean_res = float(residuals.mean())

        ss_cams_val: float | None = None
        if has_cams:
            cams_valid = grp.dropna(subset=["cams_pm2_5_forecast"])
            if not cams_valid.empty:
                cams_mae = float((cams_valid["y_actual"] - cams_valid["cams_pm2_5_forecast"]).abs().mean())
                if cams_mae > 0.0:
                    model_mae_c = float((cams_valid["y_actual"] - cams_valid["y_pred"]).abs().mean())
                    ss_cams_val = round(float(1.0 - (model_mae_c / cams_mae)), 4)

        regime_stats[str(regime_name)] = {
            "count": int(len(grp)),
            "mae": round(mae, 4),
            "rmse": round(rmse, 4),
            "mean_residual": round(mean_res, 4),
            "ss_cams": ss_cams_val,
        }
    return regime_stats


def _evaluate_single_slice(
    work: pd.DataFrame,
    *,
    validation_mae_baseline: float,
    mae_ratio_threshold: float,
    ss_cams_negative_hours: int,
    covariate_psi_threshold: float,
    reference_df: pd.DataFrame | None,
) -> tuple[dict[str, Any], pd.DataFrame]:
    """Evaluate ADR-3 dual-gate drift on a single (unstratified or single-slice) frame."""
    ts_col = (
        "target_time_utc"
        if "target_time_utc" in work.columns
        else ("timestamp_utc" if "timestamp_utc" in work.columns else None)
    )
    if ts_col is not None:
        work = work.copy()
        work[ts_col] = pd.to_datetime(work[ts_col], utc=True)
        work = work.sort_values(ts_col).reset_index(drop=True)
        max_ts = work[ts_col].max()
        cutoff_7d = max_ts - pd.Timedelta(days=7)
        window_df = work[work[ts_col] > cutoff_7d].copy()
        older_df = work[work[ts_col] <= cutoff_7d].copy()
        if window_df.empty:
            window_df = work.copy()
    else:
        window_df = work.tail(168).copy()
        older_df = work.iloc[: max(0, len(work) - 168)].copy()

    abs_errors = (window_df["y_actual"] - window_df["y_pred"]).abs()
    rolling_7d_mae = float(abs_errors.mean()) if not abs_errors.empty else 0.0
    mae_ratio = float(rolling_7d_mae / float(validation_mae_baseline))
    neg_ss_hours = _compute_consecutive_negative_ss_cams_hours(window_df, timestamp_col=ts_col)

    regime_residuals = _compute_regime_residuals(window_df)

    # Resolve reference slice for covariate drift if not explicitly provided.
    ref_for_cov = reference_df
    if ref_for_cov is None:
        if len(older_df) >= 12:
            ref_for_cov = older_df
            window_for_cov = window_df
        elif len(work) >= 20:
            midpoint = len(work) // 2
            ref_for_cov = work.iloc[:midpoint]
            window_for_cov = work.iloc[midpoint:]
        else:
            window_for_cov = window_df
    else:
        window_for_cov = window_df

    covariate_drift = _compute_covariate_drift(
        ref_for_cov,
        window_for_cov,
        covariate_psi_threshold=covariate_psi_threshold,
    )
    informational_regime_shift = any(
        bool(metrics.get("shifted", False)) for metrics in covariate_drift.values()
    )

    trigger_reasons: list[str] = []
    if mae_ratio > mae_ratio_threshold:
        trigger_reasons.append(
            f"rolling_7d_mae_ratio_breach ({mae_ratio:.3f} > {mae_ratio_threshold:.2f})"
        )
    if neg_ss_hours >= ss_cams_negative_hours:
        trigger_reasons.append(
            f"ss_cams_negative_streak ({neg_ss_hours}h >= {ss_cams_negative_hours}h)"
        )

    should_retrain = len(trigger_reasons) > 0

    return (
        {
            "informational_regime_shift": bool(informational_regime_shift),
            "should_retrain": bool(should_retrain),
            "trigger_reasons": trigger_reasons,
            "rolling_7d_mae": round(rolling_7d_mae, 4),
            "validation_mae_baseline": round(float(validation_mae_baseline), 4),
            "mae_ratio": round(mae_ratio, 4),
            "mae_ratio_threshold": round(float(mae_ratio_threshold), 4),
            "consecutive_negative_ss_cams_hours": int(neg_ss_hours),
            "ss_cams_negative_hours_threshold": int(ss_cams_negative_hours),
            "covariate_psi_threshold": round(float(covariate_psi_threshold), 4),
            "regime_residuals": regime_residuals,
            "covariate_drift": covariate_drift,
            "evaluated_rows": int(len(window_df)),
        },
        window_df,
    )


def evaluate_dual_gate(
    reconciled_df: pd.DataFrame,
    validation_mae_baseline: float = DEFAULT_VALIDATION_MAE_BASELINE,
    mae_ratio_threshold: float = 1.25,
    ss_cams_negative_hours: int = 72,
    covariate_psi_threshold: float = DEFAULT_COVARIATE_PSI_THRESHOLD,
    *,
    reference_df: pd.DataFrame | None = None,
    registry_path: str | Path | None = None,
    baseline_overrides: dict[tuple[str, int], float] | None = None,
) -> dict[str, Any]:
    """Evaluate the ADR-3 dual-gate retraining policy on reconciled predictions.

    Critical ADR-3 invariant:
    - Raw covariate shift alone (e.g. Typhoon Yagi rain washout with low residuals) sets
      ``informational_regime_shift=True`` and ``should_retrain=False``.
    - ``should_retrain=True`` iff 7-day rolling MAE exceeds ``mae_ratio_threshold`` times
      ``validation_mae_baseline`` OR ``SS_CAMS < 0`` for at least ``ss_cams_negative_hours``
      consecutive hours.

    When both ``city_id`` and ``horizon_h`` columns are present, evaluates each
    ``(city_id, horizon_h)`` slice independently using its per-model ``cv_mae`` from
    ``registry_path`` (when available, falling back to ``validation_mae_baseline``)
    and aggregates slice statuses into top-level fields plus ``slices``.
    """
    if validation_mae_baseline <= 0.0:
        raise ValueError("validation_mae_baseline must be > 0.")

    evaluated_at_utc = datetime.now(UTC).isoformat()
    if reconciled_df.empty:
        return {
            "informational_regime_shift": False,
            "should_retrain": False,
            "trigger_reasons": [],
            "rolling_7d_mae": 0.0,
            "validation_mae_baseline": round(float(validation_mae_baseline), 4),
            "mae_ratio": 0.0,
            "mae_ratio_threshold": round(float(mae_ratio_threshold), 4),
            "consecutive_negative_ss_cams_hours": 0,
            "ss_cams_negative_hours_threshold": int(ss_cams_negative_hours),
            "covariate_psi_threshold": round(float(covariate_psi_threshold), 4),
            "regime_residuals": {},
            "covariate_drift": {},
            "slices": {},
            "evaluated_rows": 0,
            "evaluated_at_utc": evaluated_at_utc,
        }

    work = reconciled_df.copy()
    if "y_actual" not in work.columns or "y_pred" not in work.columns:
        raise KeyError("reconciled_df must contain 'y_actual' and 'y_pred' columns.")

    work["y_actual"] = pd.to_numeric(work["y_actual"], errors="coerce")
    work["y_pred"] = pd.to_numeric(work["y_pred"], errors="coerce")
    work = work.dropna(subset=["y_actual", "y_pred"]).copy()

    if work.empty:
        return {
            "informational_regime_shift": False,
            "should_retrain": False,
            "trigger_reasons": [],
            "rolling_7d_mae": 0.0,
            "validation_mae_baseline": round(float(validation_mae_baseline), 4),
            "mae_ratio": 0.0,
            "mae_ratio_threshold": round(float(mae_ratio_threshold), 4),
            "consecutive_negative_ss_cams_hours": 0,
            "ss_cams_negative_hours_threshold": int(ss_cams_negative_hours),
            "covariate_psi_threshold": round(float(covariate_psi_threshold), 4),
            "regime_residuals": {},
            "covariate_drift": {},
            "slices": {},
            "evaluated_rows": 0,
            "evaluated_at_utc": evaluated_at_utc,
        }

    can_stratify = (
        "city_id" in work.columns
        and "horizon_h" in work.columns
        and work["city_id"].notna().any()
        and work["horizon_h"].notna().any()
    )
    if not can_stratify:
        single, _ = _evaluate_single_slice(
            work,
            validation_mae_baseline=validation_mae_baseline,
            mae_ratio_threshold=mae_ratio_threshold,
            ss_cams_negative_hours=ss_cams_negative_hours,
            covariate_psi_threshold=covariate_psi_threshold,
            reference_df=reference_df,
        )
        single["slices"] = {}
        single["evaluated_at_utc"] = evaluated_at_utc
        return single

    baselines: dict[tuple[str, int], float] = {}
    if registry_path is not None:
        baselines.update(load_registry_mae_baselines(registry_path))
    if baseline_overrides:
        baselines.update(baseline_overrides)

    work["horizon_h"] = pd.to_numeric(work["horizon_h"], errors="coerce")
    work = work.dropna(subset=["city_id", "horizon_h"]).copy()
    work["horizon_h"] = work["horizon_h"].astype(int)

    ref_has_keys = (
        reference_df is not None
        and not reference_df.empty
        and {"city_id", "horizon_h"}.issubset(reference_df.columns)
    )

    slices: dict[str, dict[str, Any]] = {}
    window_frames: list[pd.DataFrame] = []
    trigger_reasons: list[str] = []

    for (city_val, horizon_val), grp in work.groupby(["city_id", "horizon_h"], sort=True):
        city_str = str(city_val)
        horizon_int = int(horizon_val)
        slice_key = f"{city_str}:h{horizon_int}"
        slice_baseline = baselines.get((city_str, horizon_int), float(validation_mae_baseline))

        slice_ref: pd.DataFrame | None = reference_df
        if ref_has_keys and reference_df is not None:
            matched_ref = reference_df[
                (reference_df["city_id"].astype(str) == city_str)
                & (pd.to_numeric(reference_df["horizon_h"], errors="coerce") == horizon_int)
            ]
            slice_ref = matched_ref if not matched_ref.empty else reference_df

        slice_result, slice_win = _evaluate_single_slice(
            grp,
            validation_mae_baseline=slice_baseline,
            mae_ratio_threshold=mae_ratio_threshold,
            ss_cams_negative_hours=ss_cams_negative_hours,
            covariate_psi_threshold=covariate_psi_threshold,
            reference_df=slice_ref,
        )
        slice_result["city_id"] = city_str
        slice_result["horizon_h"] = horizon_int
        slices[slice_key] = slice_result
        window_frames.append(slice_win)
        for reason in slice_result["trigger_reasons"]:
            trigger_reasons.append(f"[{slice_key}] {reason}")

    combined_window = pd.concat(window_frames, ignore_index=True) if window_frames else work.iloc[:0]
    total_rows = int(sum(s["evaluated_rows"] for s in slices.values()))
    if total_rows > 0:
        rolling_7d_mae = float(
            sum(s["rolling_7d_mae"] * s["evaluated_rows"] for s in slices.values()) / total_rows
        )
        weighted_baseline = float(
            sum(s["validation_mae_baseline"] * s["evaluated_rows"] for s in slices.values())
            / total_rows
        )
    else:
        rolling_7d_mae = 0.0
        weighted_baseline = float(validation_mae_baseline)

    max_mae_ratio = max((s["mae_ratio"] for s in slices.values()), default=0.0)
    max_neg_ss_hours = max(
        (s["consecutive_negative_ss_cams_hours"] for s in slices.values()), default=0
    )
    informational_regime_shift = any(s["informational_regime_shift"] for s in slices.values())
    should_retrain = any(s["should_retrain"] for s in slices.values())
    regime_residuals = _compute_regime_residuals(combined_window)

    # Aggregate covariate drift across slices (keep worst-case PSI per covariate).
    agg_cov_drift: dict[str, dict[str, Any]] = {}
    for s in slices.values():
        for col, metrics in s["covariate_drift"].items():
            prev = agg_cov_drift.get(col)
            if prev is None or metrics["psi"] > prev["psi"]:
                agg_cov_drift[col] = dict(metrics)

    return {
        "informational_regime_shift": bool(informational_regime_shift),
        "should_retrain": bool(should_retrain),
        "trigger_reasons": trigger_reasons,
        "rolling_7d_mae": round(rolling_7d_mae, 4),
        "validation_mae_baseline": round(weighted_baseline, 4),
        "mae_ratio": round(float(max_mae_ratio), 4),
        "mae_ratio_threshold": round(float(mae_ratio_threshold), 4),
        "consecutive_negative_ss_cams_hours": int(max_neg_ss_hours),
        "ss_cams_negative_hours_threshold": int(ss_cams_negative_hours),
        "covariate_psi_threshold": round(float(covariate_psi_threshold), 4),
        "regime_residuals": regime_residuals,
        "covariate_drift": agg_cov_drift,
        "slices": slices,
        "evaluated_rows": total_rows,
        "evaluated_at_utc": evaluated_at_utc,
    }


def _try_generate_with_evidently(
    reference_df: pd.DataFrame,
    current_df: pd.DataFrame,
    output_html_path: Path,
) -> bool:
    """Attempt to render an Evidently DataDriftPreset + RegressionPreset HTML report."""
    try:
        from evidently.metric_preset import DataDriftPreset, RegressionPreset
        from evidently.report import Report
    except Exception:
        return False

    try:
        ref = reference_df.copy()
        cur = current_df.copy()
        if "y_actual" in ref.columns and "target" not in ref.columns:
            ref["target"] = ref["y_actual"]
        if "y_pred" in ref.columns and "prediction" not in ref.columns:
            ref["prediction"] = ref["y_pred"]
        if "y_actual" in cur.columns and "target" not in cur.columns:
            cur["target"] = cur["y_actual"]
        if "y_pred" in cur.columns and "prediction" not in cur.columns:
            cur["prediction"] = cur["y_pred"]

        presets: list[Any] = [DataDriftPreset()]
        if {"target", "prediction"}.issubset(ref.columns) and {"target", "prediction"}.issubset(
            cur.columns
        ):
            presets.append(RegressionPreset())

        report = Report(metrics=presets)
        report.run(reference_data=ref, current_data=cur)
        report.save_html(str(output_html_path))
        return output_html_path.exists() and output_html_path.stat().st_size > 0
    except Exception as exc:  # pragma: no cover
        logger.warning("Evidently HTML generation failed (%s); using offline HTML fallback.", exc)
        return False


def _render_offline_html_report(
    reference_df: pd.DataFrame,
    current_df: pd.DataFrame,
    dual_gate_summary: dict[str, Any],
) -> str:
    """Build a self-contained offline HTML report for Streamlit embedding."""
    should_retrain = bool(dual_gate_summary.get("should_retrain", False))
    regime_shift = bool(dual_gate_summary.get("informational_regime_shift", False))

    if should_retrain:
        badge_text = "RETRAIN TRIGGERED (DUAL-GATE BREACH)"
        badge_bg = "#b91c1c"
    elif regime_shift:
        badge_text = "INFORMATIONAL REGIME SHIFT ONLY — NO RETRAIN"
        badge_bg = "#d97706"
    else:
        badge_text = "NOMINAL — NO DRIFT ACTION REQUIRED"
        badge_bg = "#15803d"

    reasons = dual_gate_summary.get("trigger_reasons") or []
    reasons_html = (
        "<ul>" + "".join(f"<li>{html.escape(str(r))}</li>" for r in reasons) + "</ul>"
        if reasons
        else "<p>No retraining gate breaches detected.</p>"
    )

    cov_drift = dual_gate_summary.get("covariate_drift") or {}
    if not cov_drift:
        cov_drift = _compute_covariate_drift(
            reference_df,
            current_df,
            covariate_psi_threshold=float(
                dual_gate_summary.get("covariate_psi_threshold", DEFAULT_COVARIATE_PSI_THRESHOLD)
            ),
        )

    cov_rows = []
    for col, stats in cov_drift.items():
        status_label = "SHIFTED" if stats.get("shifted") else "STABLE"
        status_color = "#d97706" if stats.get("shifted") else "#15803d"
        cov_rows.append(
            "<tr>"
            f"<td><code>{html.escape(col)}</code></td>"
            f"<td>{stats.get('psi', 0.0):.4f}</td>"
            f"<td>{stats.get('wasserstein', 0.0):.4f}</td>"
            f"<td>{stats.get('reference_mean', 0.0):.3f}</td>"
            f"<td>{stats.get('current_mean', 0.0):.3f}</td>"
            f"<td style='color:{status_color};font-weight:600;'>{status_label}</td>"
            "</tr>"
        )
    cov_table_body = (
        "".join(cov_rows)
        if cov_rows
        else "<tr><td colspan='6'>No shared covariate columns available.</td></tr>"
    )

    regime_res = dual_gate_summary.get("regime_residuals") or {}
    regime_rows = []
    for regime, stats in regime_res.items():
        ss_val = stats.get("ss_cams")
        ss_str = "N/A" if ss_val is None else f"{float(ss_val):.4f}"
        regime_rows.append(
            "<tr>"
            f"<td><code>{html.escape(regime)}</code></td>"
            f"<td>{int(stats.get('count', 0))}</td>"
            f"<td>{float(stats.get('mae', 0.0)):.4f}</td>"
            f"<td>{float(stats.get('rmse', 0.0)):.4f}</td>"
            f"<td>{float(stats.get('mean_residual', 0.0)):+.4f}</td>"
            f"<td>{ss_str}</td>"
            "</tr>"
        )
    regime_table_body = (
        "".join(regime_rows)
        if regime_rows
        else "<tr><td colspan='6'>No reconciled residuals available.</td></tr>"
    )

    slices_map = dual_gate_summary.get("slices") or {}
    slice_rows = []
    for slice_key, stats in slices_map.items():
        s_retrain = bool(stats.get("should_retrain", False))
        s_shift = bool(stats.get("informational_regime_shift", False))
        s_label = "RETRAIN" if s_retrain else ("SHIFT" if s_shift else "NOMINAL")
        s_color = "#b91c1c" if s_retrain else ("#d97706" if s_shift else "#15803d")
        slice_rows.append(
            "<tr>"
            f"<td><code>{html.escape(str(slice_key))}</code></td>"
            f"<td>{int(stats.get('evaluated_rows', 0))}</td>"
            f"<td>{float(stats.get('rolling_7d_mae', 0.0)):.4f}</td>"
            f"<td>{float(stats.get('validation_mae_baseline', 0.0)):.4f}</td>"
            f"<td>{float(stats.get('mae_ratio', 0.0)):.3f}x</td>"
            f"<td>{int(stats.get('consecutive_negative_ss_cams_hours', 0))}h</td>"
            f"<td style='color:{s_color};font-weight:600;'>{s_label}</td>"
            "</tr>"
        )
    slices_card_html = (
        """
  <div class="card">
    <h2 style="margin-top:0;">Per-City &amp; Horizon Drift Breakdown</h2>
    <table>
      <thead>
        <tr><th>Slice</th><th>Hours</th><th>7d MAE</th><th>Baseline MAE</th><th>MAE Ratio</th><th>SS_CAMS &lt; 0</th><th>Status</th></tr>
      </thead>
      <tbody>"""
        + "".join(slice_rows)
        + """</tbody>
    </table>
  </div>"""
        if slice_rows
        else ""
    )

    evaluated_at = html.escape(str(dual_gate_summary.get("evaluated_at_utc", datetime.now(UTC).isoformat())))
    rolling_mae = float(dual_gate_summary.get("rolling_7d_mae", 0.0))
    baseline_mae = float(dual_gate_summary.get("validation_mae_baseline", 0.0))
    mae_ratio = float(dual_gate_summary.get("mae_ratio", 0.0))
    mae_thresh = float(dual_gate_summary.get("mae_ratio_threshold", 1.25))
    neg_hours = int(dual_gate_summary.get("consecutive_negative_ss_cams_hours", 0))
    neg_thresh = int(dual_gate_summary.get("ss_cams_negative_hours_threshold", 72))

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <title>PM2.5 Dual-Gate Drift &amp; Residual Observability Report</title>
  <style>
    body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; margin: 24px; color: #1f2937; background: #f9fafb; }}
    .card {{ background: #ffffff; border: 1px solid #e5e7eb; border-radius: 10px; padding: 18px 22px; margin-bottom: 18px; }}
    .badge {{ display: inline-block; padding: 6px 14px; border-radius: 9999px; color: #ffffff; font-weight: 700; font-size: 0.9rem; background: {badge_bg}; }}
    .kpis {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(180px, 1fr)); gap: 12px; margin-top: 14px; }}
    .kpi {{ background: #f3f4f6; border-radius: 8px; padding: 12px; }}
    .kpi-label {{ font-size: 0.78rem; color: #4b5563; text-transform: uppercase; }}
    .kpi-val {{ font-size: 1.35rem; font-weight: 700; margin-top: 4px; }}
    table {{ width: 100%; border-collapse: collapse; margin-top: 10px; font-size: 0.92rem; }}
    th, td {{ text-align: left; padding: 8px 10px; border-bottom: 1px solid #e5e7eb; }}
    th {{ background: #f3f4f6; font-weight: 600; }}
    code {{ background: #f3f4f6; padding: 2px 6px; border-radius: 4px; }}
  </style>
</head>
<body>
  <div class="card">
    <h1 style="margin-top:0;">PM2.5 Dual-Gate Drift &amp; Residual Report</h1>
    <div class="badge">{html.escape(badge_text)}</div>
    <p style="color:#6b7280;font-size:0.85rem;margin-top:10px;">
      Generated at {evaluated_at} | Reference rows: {len(reference_df)} | Current rows: {len(current_df)}
    </p>
    <div class="kpis">
      <div class="kpi"><div class="kpi-label">7d Rolling MAE</div><div class="kpi-val">{rolling_mae:.3f} &mu;g/m&sup3;</div></div>
      <div class="kpi"><div class="kpi-label">Baseline MAE</div><div class="kpi-val">{baseline_mae:.3f} &mu;g/m&sup3;</div></div>
      <div class="kpi"><div class="kpi-label">MAE Ratio (Gate &le; {mae_thresh:.2f}x)</div><div class="kpi-val">{mae_ratio:.3f}x</div></div>
      <div class="kpi"><div class="kpi-label">Consec. SS_CAMS &lt; 0 (Gate &lt; {neg_thresh}h)</div><div class="kpi-val">{neg_hours}h</div></div>
    </div>
    <h3>Gate Reasons</h3>
    {reasons_html}
  </div>

  <div class="card">
    <h2 style="margin-top:0;">Raw Covariate Drift (Informational Only)</h2>
    <table>
      <thead>
        <tr><th>Feature</th><th>PSI</th><th>Wasserstein</th><th>Ref Mean</th><th>Cur Mean</th><th>Status</th></tr>
      </thead>
      <tbody>{cov_table_body}</tbody>
    </table>
  </div>

  <div class="card">
    <h2 style="margin-top:0;">Regime-Stratified Residual Performance</h2>
    <table>
      <thead>
        <tr><th>Meteorological Regime</th><th>Hours</th><th>MAE (&mu;g/m&sup3;)</th><th>RMSE (&mu;g/m&sup3;)</th><th>Mean Residual</th><th>SS_CAMS</th></tr>
      </thead>
      <tbody>{regime_table_body}</tbody>
    </table>
  </div>
  {slices_card_html}
</body>
</html>
"""


def generate_evidently_report(
    reference_df: pd.DataFrame,
    current_df: pd.DataFrame,
    output_html_path: str | Path,
    dual_gate_summary: dict[str, Any] | None = None,
) -> Path:
    """Generate an Evidently HTML report if installed, else a self-contained offline HTML report."""
    out_path = Path(output_html_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    if _try_generate_with_evidently(reference_df, current_df, out_path):
        return out_path

    summary = dual_gate_summary
    if summary is None:
        if {"y_actual", "y_pred"}.issubset(current_df.columns):
            summary = evaluate_dual_gate(
                current_df,
                validation_mae_baseline=DEFAULT_VALIDATION_MAE_BASELINE,
                reference_df=reference_df,
            )
        else:
            cov_drift = _compute_covariate_drift(
                reference_df,
                current_df,
                covariate_psi_threshold=DEFAULT_COVARIATE_PSI_THRESHOLD,
            )
            summary = {
                "informational_regime_shift": any(m["shifted"] for m in cov_drift.values()),
                "should_retrain": False,
                "trigger_reasons": [],
                "rolling_7d_mae": 0.0,
                "validation_mae_baseline": DEFAULT_VALIDATION_MAE_BASELINE,
                "mae_ratio": 0.0,
                "mae_ratio_threshold": 1.25,
                "consecutive_negative_ss_cams_hours": 0,
                "ss_cams_negative_hours_threshold": 72,
                "covariate_psi_threshold": DEFAULT_COVARIATE_PSI_THRESHOLD,
                "regime_residuals": {},
                "covariate_drift": cov_drift,
                "evaluated_rows": int(len(current_df)),
                "evaluated_at_utc": datetime.now(UTC).isoformat(),
            }

    html_doc = _render_offline_html_report(reference_df, current_df, summary)
    out_path.write_text(html_doc, encoding="utf-8")
    return out_path


def _build_synthetic_drift_frames(
    *,
    n_hours: int = 168,
    seed: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Build deterministic dry-reference and rain-washout current frames for smoke CLI."""
    rng = np.random.default_rng(seed)
    ref_ts = pd.date_range("2025-01-10T00:00:00Z", periods=n_hours, freq="h", tz="UTC")
    cur_ts = pd.date_range("2025-09-07T00:00:00Z", periods=n_hours, freq="h", tz="UTC")

    ref_blh = np.clip(rng.normal(420.0, 90.0, n_hours), 150.0, 1200.0)
    ref_wind = np.clip(rng.normal(1.6, 0.5, n_hours), 0.2, 6.0)
    ref_precip = np.zeros(n_hours, dtype=float)
    ref_pm = np.clip(rng.normal(48.0, 8.0, n_hours), 12.0, 120.0)

    reference_df = pd.DataFrame(
        {
            "city_id": "bangkok",
            "target_time_utc": ref_ts,
            "boundary_layer_height": ref_blh,
            "precipitation": ref_precip,
            "wind_speed_10m": ref_wind,
            "is_thai_holiday": False,
            "pm2_5": ref_pm,
            "y_actual": ref_pm,
            "y_pred": np.clip(ref_pm + rng.normal(0.0, 2.2, n_hours), 0.0, None),
            "cams_pm2_5_forecast": np.clip(ref_pm + rng.normal(0.0, 5.5, n_hours), 0.0, None),
        }
    )

    # Typhoon Yagi-like rain washout: big covariate shift, small accurate residuals
    cur_blh = np.clip(rng.normal(950.0, 160.0, n_hours), 300.0, 2000.0)
    cur_wind = np.clip(rng.normal(5.8, 1.4, n_hours), 1.0, 15.0)
    cur_precip = np.where(rng.random(n_hours) < 0.75, rng.exponential(5.5, n_hours) + 1.5, 0.0)
    cur_pm = np.clip(rng.normal(11.0, 2.5, n_hours), 3.0, 25.0)
    is_hol = np.zeros(n_hours, dtype=bool)
    is_hol[:24] = True

    current_df = pd.DataFrame(
        {
            "city_id": "bangkok",
            "target_time_utc": cur_ts,
            "boundary_layer_height": cur_blh,
            "precipitation": cur_precip,
            "wind_speed_10m": cur_wind,
            "is_thai_holiday": is_hol,
            "pm2_5": cur_pm,
            "y_actual": cur_pm,
            "y_pred": np.clip(cur_pm + rng.normal(0.0, 1.6, n_hours), 0.0, None),
            "cams_pm2_5_forecast": np.clip(cur_pm + rng.normal(0.0, 4.2, n_hours), 0.0, None),
        }
    )
    return reference_df, current_df


def run_drift_cli(
    *,
    ledger_dir: str | Path = "data/ledgers",
    output_dir: str | Path = "data/reports",
    validation_mae_baseline: float = DEFAULT_VALIDATION_MAE_BASELINE,
    covariate_psi_threshold: float = DEFAULT_COVARIATE_PSI_THRESHOLD,
    registry_path: str | Path | None = DEFAULT_REGISTRY_PATH,
    synthetic_smoke: bool = False,
) -> tuple[dict[str, Any], Path, Path]:
    """Run drift evaluation and write ``drift_status.json`` + ``evidently_report.html``."""
    try:
        thresholds = load_thresholds()
        mae_ratio_threshold = thresholds.mae_ratio_threshold
        ss_cams_negative_hours = thresholds.ss_cams_negative_hours
    except FileNotFoundError:
        mae_ratio_threshold = 1.25
        ss_cams_negative_hours = 72

    if synthetic_smoke:
        reference_df, current_df = _build_synthetic_drift_frames()
    else:
        reconciled_path = Path(ledger_dir) / "reconciled.parquet"
        if not reconciled_path.exists():
            raise FileNotFoundError(
                f"Reconciled ledger not found at {reconciled_path}. "
                "Run hourly scoring first or pass --synthetic-smoke."
            )
        full_df = pd.read_parquet(reconciled_path)
        if full_df.empty:
            reference_df = full_df.copy()
            current_df = full_df.copy()
        else:
            ts_col = "target_time_utc" if "target_time_utc" in full_df.columns else None
            if ts_col is not None:
                full_df[ts_col] = pd.to_datetime(full_df[ts_col], utc=True)
                full_df = full_df.sort_values(ts_col).reset_index(drop=True)
            mid = max(1, len(full_df) // 2)
            reference_df = full_df.iloc[:mid].copy()
            current_df = full_df.iloc[mid:].copy() if len(full_df) > 1 else full_df.copy()

    summary = evaluate_dual_gate(
        current_df,
        validation_mae_baseline=validation_mae_baseline,
        mae_ratio_threshold=mae_ratio_threshold,
        ss_cams_negative_hours=ss_cams_negative_hours,
        covariate_psi_threshold=covariate_psi_threshold,
        reference_df=reference_df,
        registry_path=registry_path,
    )

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    status_path = out_dir / "drift_status.json"
    report_path = out_dir / "evidently_report.html"

    status_path.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    generate_evidently_report(
        reference_df,
        current_df,
        report_path,
        dual_gate_summary=summary,
    )
    return summary, status_path, report_path


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m pm25_ops.monitoring.drift",
        description="Evaluate dual-gate PM2.5 drift and generate Evidently HTML report.",
    )
    parser.add_argument(
        "--ledger-dir",
        default="data/ledgers",
        help="Directory containing reconciled.parquet (default: data/ledgers).",
    )
    parser.add_argument(
        "--output-dir",
        default="data/reports",
        help="Directory to write drift_status.json and evidently_report.html (default: data/reports).",
    )
    parser.add_argument(
        "--validation-mae-baseline",
        type=float,
        default=DEFAULT_VALIDATION_MAE_BASELINE,
        help="Validation baseline MAE in ug/m3 for the 1.25x dual-gate ratio (default: 5.0).",
    )
    parser.add_argument(
        "--covariate-psi-threshold",
        type=float,
        default=DEFAULT_COVARIATE_PSI_THRESHOLD,
        help="Informational covariate PSI threshold (default: 0.25).",
    )
    parser.add_argument(
        "--registry-path",
        default=str(DEFAULT_REGISTRY_PATH),
        help="Path to model registry.json for per-(city, horizon) cv_mae baselines.",
    )
    parser.add_argument(
        "--synthetic-smoke",
        action="store_true",
        help="Run offline with deterministic synthetic dry-vs-rain-washout data.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    args = _build_arg_parser().parse_args(argv)
    summary, status_path, report_path = run_drift_cli(
        ledger_dir=args.ledger_dir,
        output_dir=args.output_dir,
        validation_mae_baseline=args.validation_mae_baseline,
        covariate_psi_threshold=args.covariate_psi_threshold,
        registry_path=args.registry_path,
        synthetic_smoke=args.synthetic_smoke,
    )
    print(
        json.dumps(
            {
                "status_path": str(status_path),
                "report_path": str(report_path),
                "informational_regime_shift": summary["informational_regime_shift"],
                "should_retrain": summary["should_retrain"],
                "rolling_7d_mae": summary["rolling_7d_mae"],
                "mae_ratio": summary["mae_ratio"],
                "consecutive_negative_ss_cams_hours": summary["consecutive_negative_ss_cams_hours"],
            }
        )
    )
    return 0


__all__ = [
    "COVARIATE_COLUMNS",
    "REGIME_LABELS",
    "DEFAULT_VALIDATION_MAE_BASELINE",
    "DEFAULT_COVARIATE_PSI_THRESHOLD",
    "DEFAULT_REGISTRY_PATH",
    "load_registry_mae_baselines",
    "tag_meteorological_regime",
    "compute_psi",
    "compute_wasserstein",
    "evaluate_dual_gate",
    "generate_evidently_report",
    "run_drift_cli",
]

if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
