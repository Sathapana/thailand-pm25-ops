"""Emission-source features from satellite fire detections and a simple back-trajectory.

All features at issue time ``t`` use only fire detections acquired at or before
``t - availability_lag_hours`` (FIRMS NRT latency) and winds valid at or before ``t``.

Features
--------
- ``fire_count_{50,100,200}km_24h``: detections within the radius in the last 24 h.
- ``fire_frp_200km_24h``: summed fire radiative power (MW) within 200 km, last 24 h.
- ``fire_upwind_count_200km_24h`` / ``fire_upwind_frp_200km_24h``: the same fires
  weighted by ``max(0, cos(bearing_to_fire - wind_from_direction(t)))``, so fires
  directly upwind count fully and fires downwind count zero.
- ``traj_dx_km_24h`` / ``traj_dy_km_24h``: where the air arriving at ``t`` was 24 h
  earlier (km east / north of the city), from a single-point back-trajectory that
  integrates the city's own hourly 10 m wind backwards.
- ``traj_fire_count_48h`` / ``traj_fire_frp_48h``: detections from the last 48 h within
  50 km of that 48 h back-trajectory (sampled every 3 h). This is the transboundary
  signal: smoke from Myanmar or Laos only counts when the air actually came that way.

Limitation: the back-trajectory uses wind at the city point only (no spatially varying
wind field, no vertical motion), so it is a direction-of-arrival proxy, not HYSPLIT.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from pm25_ops.ingestion.firms import is_low_confidence

KM_PER_DEG_LAT: float = 110.57
KM_PER_DEG_LON_EQUATOR: float = 111.32

FIRE_RADII_KM: tuple[int, ...] = (50, 100, 200)
FIRE_WINDOW_HOURS: int = 24
TRAJ_HOURS: int = 48
TRAJ_STEP_HOURS: int = 3
TRAJ_RADIUS_KM: float = 50.0
TRAJ_MAX_REACH_KM: float = 1200.0
DEFAULT_AVAILABILITY_LAG_HOURS: int = 3

FIRE_FEATURE_COLUMNS: tuple[str, ...] = (
    *(f"fire_count_{r}km_24h" for r in FIRE_RADII_KM),
    "fire_frp_200km_24h",
    "fire_upwind_count_200km_24h",
    "fire_upwind_frp_200km_24h",
    "traj_dx_km_24h",
    "traj_dy_km_24h",
    "traj_fire_count_48h",
    "traj_fire_frp_48h",
)


def _project(lat: np.ndarray, lon: np.ndarray, lat0: float, lon0: float) -> tuple[np.ndarray, np.ndarray]:
    """Equirectangular km offsets (east, north) from (lat0, lon0); fine at <= ~1000 km."""
    x = (lon - lon0) * KM_PER_DEG_LON_EQUATOR * np.cos(np.deg2rad(lat0))
    y = (lat - lat0) * KM_PER_DEG_LAT
    return x, y


def _hour_index(ts: pd.Series | pd.DatetimeIndex) -> np.ndarray:
    """Hours since the Unix epoch as float (UTC)."""
    values = pd.to_datetime(ts, utc=True)
    if isinstance(values, pd.Series):
        values = pd.DatetimeIndex(values)
    return values.as_unit("s").asi8.astype(float) / 3600.0


def back_trajectory_offsets(
    timestamps: pd.Series,
    wind_speed_kmh: pd.Series,
    wind_from_deg: pd.Series,
    hours_back: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Position (km east, km north) of the air parcel ``hours_back`` hours before each row.

    The parcel arriving at hour ``t`` moved with wind ``w(t-k+1)`` during hour
    ``t-k -> t-k+1``, so ``p_k = -sum_{j=t-k+1..t} w_j``. Rows whose window has a
    missing wind hour (or starts before the series) get ``NaN``.
    """
    ts = pd.to_datetime(timestamps, utc=True)
    hourly = pd.DataFrame(
        {"speed": wind_speed_kmh.to_numpy(dtype=float), "from": wind_from_deg.to_numpy(dtype=float)},
        index=pd.DatetimeIndex(ts),
    )
    hourly = hourly[~hourly.index.duplicated(keep="last")].sort_index()
    grid = pd.date_range(hourly.index.min(), hourly.index.max(), freq="h", tz="UTC")
    hourly = hourly.reindex(grid)
    rad = np.deg2rad(hourly["from"].to_numpy())
    # Meteorological "from" direction -> velocity the air moves toward (km/h).
    u = -hourly["speed"].to_numpy() * np.sin(rad)
    v = -hourly["speed"].to_numpy() * np.cos(rad)
    missing = np.isnan(u) | np.isnan(v)
    cu = np.concatenate([[0.0], np.cumsum(np.where(missing, 0.0, u))])
    cv = np.concatenate([[0.0], np.cumsum(np.where(missing, 0.0, v))])
    cm = np.concatenate([[0], np.cumsum(missing.astype(int))])

    pos = grid.get_indexer(pd.DatetimeIndex(ts))  # row index into grid
    end = pos + 1
    start = end - int(hours_back)
    valid = (pos >= 0) & (start >= 0)
    start_c = np.clip(start, 0, None)
    dx = -(cu[end] - cu[start_c])
    dy = -(cv[end] - cv[start_c])
    bad = ~valid | ((cm[end] - cm[start_c]) > 0)
    dx = np.where(bad, np.nan, dx)
    dy = np.where(bad, np.nan, dy)
    return dx, dy


def compute_fire_features(
    frame: pd.DataFrame,
    hotspots: pd.DataFrame,
    *,
    latitude: float,
    longitude: float,
    availability_lag_hours: int = DEFAULT_AVAILABILITY_LAG_HOURS,
    exclude_low_confidence: bool = True,
    coverage_start_utc: pd.Timestamp | str | None = None,
) -> pd.DataFrame:
    """Return ``frame`` (one city, hourly ``timestamp_utc``) with ``FIRE_FEATURE_COLUMNS`` added.

    Needs ``wind_speed_10m`` (km/h) and ``wind_direction_10m`` (degrees, from) for the
    upwind and trajectory features; without them those columns are ``NaN``.

    ``coverage_start_utc`` is when the supplied detections begin. Rows whose 48 h fire
    window starts earlier get ``NaN`` fire features: missing data is not "no fires".
    Defaults to the earliest detection supplied; with no detections and no explicit
    coverage, every fire feature is ``NaN``.
    """
    out = frame.copy()
    n = len(out)
    if n == 0:
        for col in FIRE_FEATURE_COLUMNS:
            out[col] = pd.Series(dtype=float)
        return out

    t_hours = _hour_index(out["timestamp_utc"])
    has_wind = {"wind_speed_10m", "wind_direction_10m"}.issubset(out.columns)
    wind_from = (
        out["wind_direction_10m"].to_numpy(dtype=float) if has_wind else np.full(n, np.nan)
    )

    # Trajectory: 24 h offsets as features, 3-hourly points to 48 h for fire matching.
    traj_points: list[tuple[np.ndarray, np.ndarray]] = []
    if has_wind:
        for k in range(TRAJ_STEP_HOURS, TRAJ_HOURS + 1, TRAJ_STEP_HOURS):
            traj_points.append(
                back_trajectory_offsets(
                    out["timestamp_utc"], out["wind_speed_10m"], out["wind_direction_10m"], k
                )
            )
        out["traj_dx_km_24h"], out["traj_dy_km_24h"] = back_trajectory_offsets(
            out["timestamp_utc"], out["wind_speed_10m"], out["wind_direction_10m"], 24
        )
    else:
        out["traj_dx_km_24h"] = np.nan
        out["traj_dy_km_24h"] = np.nan

    fires = hotspots if hotspots is not None else pd.DataFrame()
    if coverage_start_utc is None and not fires.empty:
        coverage_start_utc = pd.to_datetime(fires["acq_time_utc"], utc=True).min()
    fire_cols = [c for c in FIRE_FEATURE_COLUMNS if not c.startswith("traj_d")]
    if coverage_start_utc is None:
        for col in fire_cols:
            out[col] = np.nan
        return out
    covered = (
        t_hours - float(availability_lag_hours) - TRAJ_HOURS
        >= _hour_index(pd.DatetimeIndex([pd.Timestamp(coverage_start_utc)]))[0]
    )
    if not fires.empty and exclude_low_confidence and "confidence" in fires:
        fires = fires[~is_low_confidence(fires["confidence"])]
    if fires.empty:
        fires = pd.DataFrame(
            {"latitude": [], "longitude": [], "acq_time_utc": pd.to_datetime([], utc=True), "frp": []}
        )

    fx, fy = _project(
        fires["latitude"].to_numpy(dtype=float),
        fires["longitude"].to_numpy(dtype=float),
        latitude,
        longitude,
    )
    dist = np.hypot(fx, fy)
    keep = dist <= TRAJ_MAX_REACH_KM
    order = np.argsort(_hour_index(fires["acq_time_utc"])[keep], kind="stable")
    f_t = _hour_index(fires["acq_time_utc"])[keep][order]
    f_x, f_y, f_d = fx[keep][order], fy[keep][order], dist[keep][order]
    f_frp = np.nan_to_num(
        pd.to_numeric(fires["frp"], errors="coerce").to_numpy(dtype=float)[keep][order]
    ) if "frp" in fires else np.zeros(len(f_t))
    f_bearing = np.rad2deg(np.arctan2(f_x, f_y)) % 360.0

    # Window indices per row: (t - lag - W, t - lag]
    lag = float(availability_lag_hours)
    end_24 = np.searchsorted(f_t, t_hours - lag, side="right")
    start_24 = np.searchsorted(f_t, t_hours - lag - FIRE_WINDOW_HOURS, side="right")
    start_48 = np.searchsorted(f_t, t_hours - lag - TRAJ_HOURS, side="right")

    for r in FIRE_RADII_KM:
        within = np.concatenate([[0], np.cumsum(f_d <= r)])
        out[f"fire_count_{r}km_24h"] = (within[end_24] - within[start_24]).astype(float)
    frp_200 = np.concatenate([[0.0], np.cumsum(np.where(f_d <= 200, f_frp, 0.0))])
    out["fire_frp_200km_24h"] = frp_200[end_24] - frp_200[start_24]

    up_count = np.full(n, np.nan)
    up_frp = np.full(n, np.nan)
    tr_count = np.full(n, np.nan)
    tr_frp = np.full(n, np.nan)
    if has_wind:
        px = np.stack([p[0] for p in traj_points], axis=1)  # (n, n_points)
        py = np.stack([p[1] for p in traj_points], axis=1)
        for i in range(n):
            a, b = start_24[i], end_24[i]
            if not np.isnan(wind_from[i]):
                sl = slice(a, b)
                near = f_d[sl] <= 200
                w = np.clip(np.cos(np.deg2rad(f_bearing[sl][near] - wind_from[i])), 0.0, None)
                up_count[i] = float(w.sum())
                up_frp[i] = float((w * f_frp[sl][near]).sum())
            if not np.isnan(px[i]).any():
                sl = slice(start_48[i], b)
                if sl.stop > sl.start:
                    d2 = (f_x[sl, None] - px[i][None, :]) ** 2 + (f_y[sl, None] - py[i][None, :]) ** 2
                    hit = (d2.min(axis=1) <= TRAJ_RADIUS_KM**2) | (f_d[sl] <= TRAJ_RADIUS_KM)
                    tr_count[i] = float(hit.sum())
                    tr_frp[i] = float(f_frp[sl][hit].sum())
                else:
                    tr_count[i] = 0.0
                    tr_frp[i] = 0.0
    out["fire_upwind_count_200km_24h"] = up_count
    out["fire_upwind_frp_200km_24h"] = up_frp
    out["traj_fire_count_48h"] = tr_count
    out["traj_fire_frp_48h"] = tr_frp
    out.loc[~covered, fire_cols] = np.nan
    return out


def add_fire_features_by_city(
    frame: pd.DataFrame,
    hotspots: pd.DataFrame,
    city_coords: dict[str, tuple[float, float]],
    **kwargs,
) -> pd.DataFrame:
    """Apply ``compute_fire_features`` per ``city_id`` and preserve row order."""
    parts = []
    for city_id, part in frame.groupby("city_id", sort=False):
        lat, lon = city_coords[str(city_id)]
        parts.append(compute_fire_features(part, hotspots, latitude=lat, longitude=lon, **kwargs))
    return pd.concat(parts).loc[frame.index] if parts else frame.copy()


__all__ = [
    "FIRE_FEATURE_COLUMNS",
    "add_fire_features_by_city",
    "back_trajectory_offsets",
    "compute_fire_features",
]
