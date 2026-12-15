"""Registry and replay evaluator for all 8 curated Golden Reference Events.

Events are defined in ``framing-dossier.md`` Section 4.3 and ``research/methodology.md``:
  - #1: Bangkok Emergency Smog Crisis & 352-School Closure (2025-01-20 .. 2025-01-31)
  - #2: Chiang Mai Historic Burning-Season Global Peak (2023-03-25 .. 2023-04-15)
  - #3: Bangkok BMA Mandatory WFH Inversion Episode (2024-02-13 .. 2024-02-17)
  - #4: Chiang Mai Cross-Year Burning Peak Recurrence (2024-03-10 .. 2024-03-20)
  - #5: Songkran Holiday Traffic Drop & Severe Summer Storm Washout (2025-04-12 .. 2025-04-15)
  - #6: Typhoon Yagi Remnants & Southwest Monsoon Heavy Washout (2024-09-07 .. 2024-09-16)
  - #7: New Year Public Holiday Urban Emission Trough (2024-12-31 .. 2025-01-02)
  - #8: CAMS Global 12h Forecast Run Update Boundary (2025-01-22 .. 2025-01-25)
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from pm25_ops.modeling.baselines import compute_metrics


@dataclass(frozen=True)
class GoldenEvent:
    """Metadata and pass criteria for a curated Golden Reference Event."""

    event_id: int
    slug: str
    name: str
    city_id: str
    start_utc: str
    end_utc: str
    regime: str
    expected_behavior: str
    pass_criteria_summary: str
    require_beat_persistence: bool = False
    require_beat_seasonal_naive: bool = False
    require_positive_ss_cams: bool = False
    max_allowed_mae: float | None = None
    require_point_in_time_lineage: bool = False
    cities: tuple[str, ...] = ()

    @property
    def target_cities(self) -> tuple[str, ...]:
        """All cities covered by this event (defaults to ``(self.city_id,)``)."""
        return self.cities if self.cities else (self.city_id,)


GOLDEN_EVENTS: tuple[GoldenEvent, ...] = (
    GoldenEvent(
        event_id=1,
        slug="bangkok_2025_smog_crisis",
        name="Bangkok Emergency Smog Crisis & 352-School Closure",
        city_id="bangkok",
        cities=("bangkok",),
        start_utc="2025-01-20T00:00:00Z",
        end_utc="2025-01-31T23:59:59Z",
        regime="true_positive_severe_haze",
        expected_behavior=(
            "Prolonged stagnant thermal inversion pushing PM2.5 > 75.1 ug/m^3 "
            "(peak closures Jan 23-24; free transit Jan 25-31)."
        ),
        pass_criteria_summary=(
            "Beats CAMS (SS_CAMS > 0) and Persistence on event MAE / peak episodes."
        ),
        require_beat_persistence=True,
        require_positive_ss_cams=True,
    ),
    GoldenEvent(
        event_id=2,
        slug="chiang_mai_2023_burning_peak",
        name="Chiang Mai Historic Burning-Season Global Peak",
        city_id="chiang_mai",
        cities=("chiang_mai",),
        start_utc="2023-03-25T00:00:00Z",
        end_utc="2023-04-15T23:59:59Z",
        regime="true_positive_extreme_biomass_haze",
        expected_behavior=(
            "Valley-trapped wildfire and agricultural smoke sustaining hazardous levels "
            "(#1 globally Mar 30-Apr 1; Apr mean 104.2 ug/m^3) while Bangkok stays much lower."
        ),
        pass_criteria_summary=(
            "CAMS-residual framing prevents tree extrapolation flattening at upper tails "
            "(SS_CAMS > 0 and beats Persistence); validates multi-city heterogeneity."
        ),
        require_beat_persistence=True,
        require_positive_ss_cams=True,
    ),
    GoldenEvent(
        event_id=3,
        slug="bangkok_2024_wfh_inversion",
        name="Bangkok BMA Mandatory WFH Inversion Episode",
        city_id="bangkok",
        cities=("bangkok",),
        start_utc="2024-02-13T00:00:00Z",
        end_utc="2024-02-17T23:59:59Z",
        regime="true_positive_rapid_inversion",
        expected_behavior=(
            "Sharp multi-day climb past 37.5-55.4 ug/m^3 under weak winds and "
            "shallow boundary_layer_height (WFH order Feb 15-16)."
        ),
        pass_criteria_summary=(
            "Weather-conditioned model anticipates onset ahead of Persistence and "
            "24h Seasonal Naive."
        ),
        require_beat_persistence=True,
        require_beat_seasonal_naive=True,
    ),
    GoldenEvent(
        event_id=4,
        slug="chiang_mai_2024_burning_recurrence",
        name="Chiang Mai Cross-Year Burning Peak Recurrence",
        city_id="chiang_mai",
        cities=("chiang_mai",),
        start_utc="2024-03-10T00:00:00Z",
        end_utc="2024-03-20T23:59:59Z",
        regime="true_positive_out_of_time_recurrence",
        expected_behavior=(
            "Severe northern burning haze repeating one year post-2023 "
            "(#1 globally Mar 15, 2024)."
        ),
        pass_criteria_summary=(
            "Strong out-of-time generalization (SS_CAMS > 0 and beats Persistence) "
            "without misclassifying recurring dry-season haze as silent model rot."
        ),
        require_beat_persistence=True,
        require_positive_ss_cams=True,
    ),
    GoldenEvent(
        event_id=5,
        slug="bangkok_2025_songkran_washout",
        name="Songkran Holiday Traffic Drop & Severe Summer Storm Washout",
        city_id="bangkok",
        cities=("bangkok", "chiang_mai"),
        start_utc="2025-04-12T00:00:00Z",
        end_utc="2025-04-15T23:59:59Z",
        regime="hard_negative_storm_washout",
        expected_behavior=(
            "Holiday urban exodus (Songkran Apr 13-15) coincides with TMD severe "
            "summer thunderstorms (Apr 12-14) scrubbing PM2.5 sharply downward."
        ),
        pass_criteria_summary=(
            "Tracks washout cleanly (MAE <= 12.0 ug/m^3 and beats Persistence) "
            "with 0 false drift retrains."
        ),
        require_beat_persistence=True,
        max_allowed_mae=12.0,
    ),
    GoldenEvent(
        event_id=6,
        slug="typhoon_yagi_2024_monsoon_washout",
        name="Typhoon Yagi Remnants & Southwest Monsoon Heavy Washout",
        city_id="chiang_mai",
        cities=("chiang_mai", "bangkok"),
        start_utc="2024-09-07T00:00:00Z",
        end_utc="2024-09-16T23:59:59Z",
        regime="hard_negative_benign_regime_shift",
        expected_behavior=(
            "Extreme covariate shift in precipitation and relative_humidity_2m "
            "(Yagi moisture surge & northern floods Sep 8-12) pinning PM2.5 < 15 ug/m^3."
        ),
        pass_criteria_summary=(
            "Informational covariate shift only; weather-conditioned residuals stay small "
            "(MAE <= 12.0 ug/m^3) with 0 automated retraining triggers."
        ),
        max_allowed_mae=12.0,
    ),
    GoldenEvent(
        event_id=7,
        slug="bangkok_2025_new_year_trough",
        name="New Year Public Holiday Urban Emission Trough",
        city_id="bangkok",
        cities=("bangkok",),
        start_utc="2024-12-31T00:00:00Z",
        end_utc="2025-01-02T23:59:59Z",
        regime="hard_negative_holiday_trough",
        expected_behavior=(
            "Mid-dry-season weather favors haze while commuter/industrial traffic "
            "collapses over the New Year public holiday."
        ),
        pass_criteria_summary=(
            "Offline Thai holiday flag reduces Jan 1 over-prediction vs. 24h Seasonal Naive."
        ),
        require_beat_seasonal_naive=True,
        max_allowed_mae=12.0,
    ),
    GoldenEvent(
        event_id=8,
        slug="bangkok_2025_cams_12h_boundary",
        name="CAMS Global 12h Forecast Run Update Boundary",
        city_id="bangkok",
        cities=("bangkok", "chiang_mai"),
        start_utc="2025-01-22T00:00:00Z",
        end_utc="2025-01-25T23:59:59Z",
        regime="hard_negative_cams_boundary",
        expected_behavior=(
            "Recurring daily 00:00/12:00 UTC assimilation step-changes when Copernicus "
            "refreshes 3-hourly interpolated CAMS Global runs."
        ),
        pass_criteria_summary=(
            "Point-in-time forecast_issue_time_utc lineage holds strictly (< target_time_utc), "
            "zero NaN predictions, and SS_CAMS >= 0."
        ),
        require_positive_ss_cams=True,
        require_point_in_time_lineage=True,
    ),
)

GOLDEN_EVENTS_BY_ID: dict[int, GoldenEvent] = {ev.event_id: ev for ev in GOLDEN_EVENTS}

# Level-1 Bangkok subset preserved for backward compatibility
BANGKOK_GOLDEN_EVENTS: tuple[GoldenEvent, ...] = tuple(
    ev for ev in GOLDEN_EVENTS if ev.event_id in {1, 3, 5, 7, 8}
)

BANGKOK_GOLDEN_EVENTS_BY_ID: dict[int, GoldenEvent] = {
    ev.event_id: ev for ev in BANGKOK_GOLDEN_EVENTS
}

CHIANG_MAI_GOLDEN_EVENTS: tuple[GoldenEvent, ...] = tuple(
    ev for ev in GOLDEN_EVENTS if "chiang_mai" in ev.target_cities
)


def _resolve_column(df: pd.DataFrame, candidates: tuple[str, ...]) -> str | None:
    for col in candidates:
        if col in df.columns:
            return col
    return None


def evaluate_golden_events(
    df_preds: pd.DataFrame,
    events: Sequence[GoldenEvent] = BANGKOK_GOLDEN_EVENTS,
) -> dict[int, dict[str, Any]]:
    """Evaluate model predictions across the curated Golden Reference Events.

    Expected columns in ``df_preds`` (with flexible fallbacks):
      - Timestamp: ``target_time_utc`` (or ``timestamp_utc``)
      - Actuals: ``target_pm2_5`` (or ``pm2_5_actual``, ``y_true``, ``pm2_5``)
      - Model prediction: ``predicted_pm2_5`` (or ``y_pred``)
      - Optional baselines: ``cams_pm2_5_forecast``, ``persistence_pred``,
        ``seasonal_naive_pred``
      - Optional lineage: ``city_id``, ``forecast_issue_time_utc``
    """
    time_col = _resolve_column(df_preds, ("target_time_utc", "timestamp_utc"))
    true_col = _resolve_column(df_preds, ("target_pm2_5", "pm2_5_actual", "y_true", "pm2_5"))
    pred_col = _resolve_column(df_preds, ("predicted_pm2_5", "y_pred"))

    if time_col is None or true_col is None or pred_col is None:
        raise KeyError(
            "df_preds must contain timestamp ('target_time_utc'/'timestamp_utc'), "
            "actual ('target_pm2_5'/'pm2_5_actual'/'y_true'), and "
            "prediction ('predicted_pm2_5'/'y_pred') columns."
        )

    cams_col = _resolve_column(df_preds, ("cams_pm2_5_forecast", "y_cams"))
    pers_col = _resolve_column(df_preds, ("persistence_pred", "pm2_5_current"))
    seas_col = _resolve_column(df_preds, ("seasonal_naive_pred", "pm2_5_seasonal_naive_24h"))

    work = df_preds.copy()
    work[time_col] = pd.to_datetime(work[time_col], utc=True)
    if "forecast_issue_time_utc" in work.columns:
        work["forecast_issue_time_utc"] = pd.to_datetime(
            work["forecast_issue_time_utc"], utc=True
        )

    results: dict[int, dict[str, Any]] = {}

    for ev in events:
        start_ts = pd.Timestamp(ev.start_utc)
        end_ts = pd.Timestamp(ev.end_utc)
        mask = (work[time_col] >= start_ts) & (work[time_col] <= end_ts)
        if "city_id" in work.columns:
            allowed_cities = {c.lower() for c in ev.target_cities}
            mask = mask & work["city_id"].astype(str).str.lower().isin(allowed_cities)

        sub = work.loc[mask]
        if sub.empty:
            results[ev.event_id] = {
                "event_id": ev.event_id,
                "slug": ev.slug,
                "name": ev.name,
                "city_id": ev.city_id,
                "cities": ev.target_cities,
                "regime": ev.regime,
                "start_utc": ev.start_utc,
                "end_utc": ev.end_utc,
                "n_rows": 0,
                "status": "NO_DATA",
                "passed": False,
                "metrics": {},
                "baseline_metrics": {},
                "checks": {},
            }
            continue

        y_true = sub[true_col].to_numpy(dtype=float)
        y_pred = sub[pred_col].to_numpy(dtype=float)
        y_cams = sub[cams_col].to_numpy(dtype=float) if cams_col else None

        metrics = compute_metrics(y_true, y_pred, y_cams=y_cams)
        baseline_metrics: dict[str, dict[str, Any]] = {}
        checks: dict[str, bool] = {
            "no_nan_predictions": bool(np.all(np.isfinite(y_pred))),
            "non_negative_predictions": bool(np.all(y_pred >= 0.0)),
        }

        if pers_col is not None:
            pers_m = compute_metrics(y_true, sub[pers_col].to_numpy(dtype=float))
            baseline_metrics["persistence"] = pers_m
            if ev.require_beat_persistence and np.isfinite(pers_m["mae"]):
                checks["beats_persistence"] = bool(metrics["mae"] < pers_m["mae"])

        if seas_col is not None:
            seas_m = compute_metrics(y_true, sub[seas_col].to_numpy(dtype=float))
            baseline_metrics["seasonal_naive_24h"] = seas_m
            if ev.require_beat_seasonal_naive and np.isfinite(seas_m["mae"]):
                checks["beats_seasonal_naive_24h"] = bool(metrics["mae"] < seas_m["mae"])

        if cams_col is not None:
            cams_m = compute_metrics(y_true, y_cams)
            baseline_metrics["raw_cams"] = cams_m
            if ev.require_positive_ss_cams and metrics["ss_cams"] is not None:
                checks["positive_ss_cams"] = bool(metrics["ss_cams"] > 0.0)

        if ev.max_allowed_mae is not None:
            checks["within_max_allowed_mae"] = bool(metrics["mae"] <= ev.max_allowed_mae)

        if ev.require_point_in_time_lineage and "forecast_issue_time_utc" in sub.columns:
            checks["point_in_time_lineage"] = bool(
                (sub["forecast_issue_time_utc"] < sub[time_col]).all()
            )

        passed = all(checks.values())
        results[ev.event_id] = {
            "event_id": ev.event_id,
            "slug": ev.slug,
            "name": ev.name,
            "city_id": ev.city_id,
            "cities": ev.target_cities,
            "regime": ev.regime,
            "start_utc": ev.start_utc,
            "end_utc": ev.end_utc,
            "n_rows": int(len(sub)),
            "status": "PASS" if passed else "FAIL",
            "passed": passed,
            "metrics": metrics,
            "baseline_metrics": baseline_metrics,
            "checks": checks,
        }

    return results
