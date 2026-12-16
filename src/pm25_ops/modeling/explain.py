"""Explain each forecast: how much every input pushed the prediction up or down.

Contributions are exact and additive for every model the hourly job serves:

    prediction = base_value + sum(contribution)

* **Ridge**: ``base_value`` is the intercept, i.e. the forecast under average training
  conditions, and each contribution is ``coef * (x - mean) / scale``. This is the exact
  SHAP value of a linear model.
* **LightGBM**: TreeSHAP values from LightGBM itself (``pred_contrib=True``), no extra
  dependency. For a CAMS-residual model the CAMS forecast enters as an ``cams_anchor`` term.
* **Ridge + LightGBM hybrid**: exact linear contributions from Ridge plus ``shrinkage_weight``
  times the residual booster's TreeSHAP values, with ``base_value = ridge_intercept + w * lgb_base``.
* **Column models** (persistence, raw CAMS) and the **fallback blend**: the prediction is
  the source column or a fixed weighted sum, so each input's share is shown directly.

When the forecast is clipped at 0 µg/m³ a ``clip_at_zero`` row keeps the sum exact.
Contributions describe what the model learned from data; they are associations, not proof
of physical cause. Each feature also maps to a *driver group* (recent measurements, CAMS,
weather, fires and air-mass origin, CAMS composition, time of day / traffic) so the
dashboard can tell the story in a few lines.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd

from pm25_ops.features.pipeline import CAMS_COL

if TYPE_CHECKING:
    from pm25_ops.modeling.hub_registry import RegistryModel

GROUP_KEYS: tuple[str, ...] = ("recent_pm", "cams", "weather", "fires", "composition", "time", "other")

EXPLANATION_COLUMNS: tuple[str, ...] = (
    "row",
    "feature",
    "group",
    "feature_value",
    "imputed",
    "contribution",
    "base_value",
    "y_pred",
)

# Fallback blend weights: (cams, pm2_5_current, pm2_5_roll_mean_24h).
_FALLBACK_WEIGHTS: dict[tuple[bool, bool], tuple[float, float, float]] = {
    # (short horizon, CAMS available)
    (True, True): (0.55, 0.35, 0.10),
    (True, False): (0.0, 0.80, 0.20),
    (False, True): (0.70, 0.15, 0.15),
    (False, False): (0.0, 0.50, 0.50),
}


def fallback_weights(horizon_h: int, has_cams: bool) -> tuple[float, float, float]:
    """Weights of (CAMS, current PM2.5, 24 h mean) in the CAMS + persistence fallback."""
    return _FALLBACK_WEIGHTS[(int(horizon_h) <= 6, bool(has_cams))]


def feature_group(feature: str) -> str:
    """Driver group of a model input, used to summarise contributions."""
    f = feature.lower()
    if f in {"cams_anchor", CAMS_COL, "cams_pm2_5_current"}:
        return "cams"
    if f.startswith(("pm2_5_", "station_cams_bias", "regional_pm25_", "north_basin_pm25_")) or f == "pm25_diff_vs_regional_t":
        return "recent_pm"
    if f.startswith(("fire_", "traj_")):
        return "fires"
    if f.startswith("cams_"):
        return "composition"
    if f.startswith(("hour_", "dow_", "month_", "is_")):
        return "time"
    if f in {
        "temperature_2m",
        "relative_humidity_2m",
        "precipitation",
        "wind_speed_10m",
        "wind_direction_10m",
        "wind_u",
        "wind_v",
        "boundary_layer_height",
        "surface_pressure",
    }:
        return "weather"
    return "other"


def _long_frame(
    features: list[str],
    values: np.ndarray,
    contrib: np.ndarray,
    base: np.ndarray,
    imputed: np.ndarray | None = None,
) -> pd.DataFrame:
    """Rows x features matrices -> long format, adding a clip term so sums stay exact."""
    n_rows, n_feat = contrib.shape
    raw_pred = base + contrib.sum(axis=1)
    y_pred = np.clip(raw_pred, 0.0, None)
    clip = y_pred - raw_pred
    frame = pd.DataFrame(
        {
            "row": np.repeat(np.arange(n_rows), n_feat),
            "feature": np.tile(np.asarray(features, dtype=object), n_rows),
            "feature_value": values.reshape(-1),
            "imputed": (imputed if imputed is not None else np.zeros_like(values, dtype=bool)).reshape(-1),
            "contribution": contrib.reshape(-1),
            "base_value": np.repeat(base, n_feat),
            "y_pred": np.repeat(y_pred, n_feat),
        }
    )
    if np.any(clip > 1e-12):
        idx = np.flatnonzero(clip > 1e-12)
        frame = pd.concat(
            [
                frame,
                pd.DataFrame(
                    {
                        "row": idx,
                        "feature": "clip_at_zero",
                        "feature_value": np.nan,
                        "imputed": False,
                        "contribution": clip[idx],
                        "base_value": base[idx],
                        "y_pred": y_pred[idx],
                    }
                ),
            ],
            ignore_index=True,
        )
    frame["group"] = frame["feature"].map(feature_group)
    return frame.sort_values(["row", "feature"], kind="stable").reset_index(drop=True)[list(EXPLANATION_COLUMNS)]


def explain_registry_model(model: RegistryModel, df: pd.DataFrame) -> pd.DataFrame:
    """Per-row, per-feature contributions of a registry champion (long format).

    ``row`` is the positional index into ``df``. For every row,
    ``base_value + sum(contribution) == y_pred == model.predict(df)``.
    """
    meta = model.metadata
    kind = meta["model_kind"]
    n = len(df)
    if kind == "column":
        col = next((c for c in meta["source_columns"] if c in df.columns), None)
        if col is None:
            raise KeyError(f"None of {meta['source_columns']} present.")
        vals = df[col].to_numpy(dtype=float).reshape(n, 1)
        return _long_frame([col], vals, vals.copy(), np.zeros(n))

    feats = list(meta["feature_columns"])
    x = df.reindex(columns=feats).astype(float)
    if kind == "ridge":
        r = meta["ridge"]
        cols = list(r["columns"])
        xm = x[cols].to_numpy(dtype=float)
        missing = np.isnan(xm)
        xf = np.where(missing, np.asarray(r["medians"], dtype=float), xm)
        z = (xf - np.asarray(r["mean"], dtype=float)) / np.asarray(r["scale"], dtype=float)
        contrib = z * np.asarray(r["coef"], dtype=float)
        base = np.full(n, float(r["intercept"]))
        return _long_frame(cols, xm, contrib, base, imputed=missing)

    if kind == "lightgbm":
        shap = np.asarray(model.booster.predict(x, pred_contrib=True), dtype=float)
        contrib, base = shap[:, :-1], shap[:, -1].copy()
        values = x.to_numpy(dtype=float)
        imputed = np.isnan(values)  # LightGBM routes missing values itself; flag them
        names = feats
        if meta.get("target_mode") == "cams_residual":
            cams = df[CAMS_COL].to_numpy(dtype=float).reshape(n, 1)
            contrib = np.hstack([contrib, cams])
            values = np.hstack([values, cams])
            imputed = np.hstack([imputed, np.zeros((n, 1), dtype=bool)])
            names = [*feats, "cams_anchor"]
        return _long_frame(names, values, contrib, base, imputed=imputed)

    if kind == "ridge_lgbm_hybrid":
        r = meta["ridge"]
        ridge_cols = list(r["columns"])
        xm = x.reindex(columns=ridge_cols).to_numpy(dtype=float)
        missing_ridge = np.isnan(xm)
        xf = np.where(missing_ridge, np.asarray(r["medians"], dtype=float), xm)
        z = (xf - np.asarray(r["mean"], dtype=float)) / np.asarray(r["scale"], dtype=float)
        ridge_contrib = z * np.asarray(r["coef"], dtype=float)
        base = np.full(n, float(r["intercept"]), dtype=float)

        hybrid = meta.get("hybrid") or {}
        w = float(hybrid.get("shrinkage_weight", 0.0))
        has_booster = bool(hybrid.get("has_residual_booster", False))

        if has_booster and w > 0.0 and model.booster is not None and n > 0:
            if hybrid.get("lgbm_columns"):
                lgb_cols = list(hybrid["lgbm_columns"])
            elif hasattr(model.booster, "feature_name"):
                b_names = list(model.booster.feature_name())
                lgb_cols = (
                    b_names
                    if b_names and all(c in feats or c in df.columns for c in b_names)
                    else list(feats)
                )
            else:
                lgb_cols = list(feats)

            x_lgb = df.reindex(columns=lgb_cols).astype(float)
            shap = np.asarray(model.booster.predict(x_lgb, pred_contrib=True), dtype=float)
            if shap.ndim == 1:
                shap = shap.reshape(n, -1)
            lgb_contrib = w * shap[:, :-1]
            lgb_base = w * shap[:, -1]
            base = base + lgb_base

            used_set = set(ridge_cols) | set(lgb_cols)
            union_cols = [c for c in feats if c in used_set]
            for c in (*ridge_cols, *lgb_cols):
                if c not in union_cols:
                    union_cols.append(c)

            col_idx = {c: i for i, c in enumerate(union_cols)}
            total_contrib = np.zeros((n, len(union_cols)), dtype=float)
            for j, c in enumerate(ridge_cols):
                total_contrib[:, col_idx[c]] += ridge_contrib[:, j]
            for j, c in enumerate(lgb_cols):
                total_contrib[:, col_idx[c]] += lgb_contrib[:, j]

            values = df.reindex(columns=union_cols).astype(float).to_numpy(dtype=float)
            imputed = np.isnan(values)
            return _long_frame(union_cols, values, total_contrib, base, imputed=imputed)

        return _long_frame(ridge_cols, xm, ridge_contrib, base, imputed=missing_ridge)

    raise ValueError(f"Unknown model_kind {kind!r}.")


def explain_fallback(df: pd.DataFrame, horizon_h: int) -> pd.DataFrame:
    """Contributions of the CAMS + persistence fallback blend (long format)."""
    n = len(df)
    current = df["pm2_5_current"].to_numpy(dtype=float)
    cams = df[CAMS_COL].to_numpy(dtype=float) if CAMS_COL in df.columns else np.full(n, np.nan)
    roll = (
        df["pm2_5_roll_mean_24h"].to_numpy(dtype=float)
        if "pm2_5_roll_mean_24h" in df.columns
        else current
    )
    has_cams = ~np.isnan(cams)
    weights = np.array([fallback_weights(horizon_h, bool(h)) for h in has_cams]).reshape(n, 3)
    values = np.column_stack([cams, current, roll])
    contrib = weights * np.nan_to_num(values)
    return _long_frame(
        [CAMS_COL, "pm2_5_current", "pm2_5_roll_mean_24h"], values, contrib, np.zeros(n)
    )


def group_contributions(explanation: pd.DataFrame) -> pd.DataFrame:
    """Sum contributions per driver group, largest absolute effect first."""
    if explanation.empty:
        return pd.DataFrame(columns=["group", "contribution"])
    out = explanation.groupby("group", as_index=False)["contribution"].sum()
    return out.reindex(out["contribution"].abs().sort_values(ascending=False).index).reset_index(drop=True)


def back_trajectory_origin(dx_km: float, dy_km: float) -> dict[str, Any] | None:
    """Where the air was 24 h ago, from ``traj_dx_km_24h`` / ``traj_dy_km_24h``.

    Returns distance (km), bearing from the city (degrees, 0 = north) and an 8-point compass
    label, or ``None`` when the offsets are unknown.
    """
    if dx_km is None or dy_km is None or not np.isfinite(dx_km) or not np.isfinite(dy_km):
        return None
    distance = float(np.hypot(dx_km, dy_km))
    bearing = float((np.degrees(np.arctan2(dx_km, dy_km)) + 360.0) % 360.0)
    compass = ("N", "NE", "E", "SE", "S", "SW", "W", "NW")[int(((bearing + 22.5) % 360) // 45)]
    return {"distance_km": distance, "bearing_deg": bearing, "compass": compass}


__all__ = [
    "EXPLANATION_COLUMNS",
    "GROUP_KEYS",
    "back_trajectory_origin",
    "explain_fallback",
    "explain_registry_model",
    "fallback_weights",
    "feature_group",
    "group_contributions",
]
