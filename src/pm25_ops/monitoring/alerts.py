"""Episode-level PM2.5 alert deduplication & hysteresis engine.

Enforces:
- ``persistence_hours`` (default 2h): minimum consecutive hours breaching a health
  threshold before firing an alert episode.
- ``cooldown_hours`` (default 6h): deduplicates repeated alerts within the cooldown
  window of an active or recently closed episode.
- CAMS 12h update boundary suppression (``00:00 UTC`` / ``12:00 UTC``): suppresses
  single-step spikes occurring strictly on CAMS assimilation boundaries unless
  sustained for ``persistence_hours``.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import asdict, dataclass
from datetime import datetime
from typing import Any, Literal

import pandas as pd

from pm25_ops.config import ThresholdConfig, load_thresholds

SeverityLevel = Literal["thai_pcd_orange", "us_epa_unhealthy", "thai_pcd_red"]

ALERT_COLUMNS: tuple[str, ...] = (
    "city_id",
    "severity",
    "start_utc",
    "end_utc",
    "peak_pm2_5",
    "status",
    "suppressed_boundary_spikes",
)

_SEVERITY_RANK: dict[str, int] = {
    "thai_pcd_orange": 1,
    "us_epa_unhealthy": 2,
    "thai_pcd_red": 3,
}


def classify_severity(
    pm2_5: float,
    *,
    thai_pcd_orange: float = 37.5,
    us_epa_unhealthy: float = 55.4,
    thai_pcd_red: float = 75.1,
) -> SeverityLevel | None:
    """Return the highest breached PM2.5 severity tier, or ``None`` if below Orange."""
    if pd.isna(pm2_5):
        return None
    val = float(pm2_5)
    if val >= thai_pcd_red:
        return "thai_pcd_red"
    if val > us_epa_unhealthy:
        return "us_epa_unhealthy"
    if val > thai_pcd_orange:
        return "thai_pcd_orange"
    return None


@dataclass
class AlertEpisode:
    """Structured representation of a deduplicated PM2.5 alert episode."""

    city_id: str
    severity: SeverityLevel
    start_utc: pd.Timestamp
    end_utc: pd.Timestamp
    peak_pm2_5: float
    status: Literal["active", "closed"]
    suppressed_boundary_spikes: int = 0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _is_cams_boundary(ts: pd.Timestamp, boundary_hours: Sequence[int]) -> bool:
    return int(ts.hour) in boundary_hours and int(ts.minute) == 0 and int(ts.second) == 0


def _empty_alerts_df() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "city_id": pd.Series(dtype="object"),
            "severity": pd.Series(dtype="object"),
            "start_utc": pd.Series(dtype="datetime64[ns, UTC]"),
            "end_utc": pd.Series(dtype="datetime64[ns, UTC]"),
            "peak_pm2_5": pd.Series(dtype="float64"),
            "status": pd.Series(dtype="object"),
            "suppressed_boundary_spikes": pd.Series(dtype="int64"),
        }
    )


class AlertEngine:
    """Stateful-per-evaluation episode alert engine with hysteresis and CAMS boundary guard."""

    def __init__(
        self,
        *,
        thresholds: ThresholdConfig | None = None,
        thai_pcd_orange: float | None = None,
        us_epa_unhealthy: float | None = None,
        thai_pcd_red: float | None = None,
        persistence_hours: int | None = None,
        cooldown_hours: int | None = None,
        cams_boundary_hours: Sequence[int] = (0, 12),
    ) -> None:
        cfg = thresholds
        if cfg is None and any(
            x is None
            for x in (
                thai_pcd_orange,
                us_epa_unhealthy,
                thai_pcd_red,
                persistence_hours,
                cooldown_hours,
            )
        ):
            try:
                cfg = load_thresholds()
            except FileNotFoundError:
                cfg = ThresholdConfig(
                    thai_pcd_orange=37.5,
                    thai_pcd_red=75.1,
                    us_epa_unhealthy=55.4,
                    persistence_hours=2,
                    cooldown_hours=6,
                    mae_ratio_threshold=1.25,
                    ss_cams_negative_hours=72,
                )

        self.thai_pcd_orange = float(
            thai_pcd_orange if thai_pcd_orange is not None else cfg.thai_pcd_orange  # type: ignore[union-attr]
        )
        self.us_epa_unhealthy = float(
            us_epa_unhealthy if us_epa_unhealthy is not None else cfg.us_epa_unhealthy  # type: ignore[union-attr]
        )
        self.thai_pcd_red = float(
            thai_pcd_red if thai_pcd_red is not None else cfg.thai_pcd_red  # type: ignore[union-attr]
        )
        self.persistence_hours = int(
            persistence_hours if persistence_hours is not None else cfg.persistence_hours  # type: ignore[union-attr]
        )
        self.cooldown_hours = int(
            cooldown_hours if cooldown_hours is not None else cfg.cooldown_hours  # type: ignore[union-attr]
        )
        self.cams_boundary_hours = tuple(int(h) for h in cams_boundary_hours)
        self.suppressed_boundary_spikes_by_city: dict[str, int] = {}

        if self.persistence_hours < 1:
            raise ValueError("persistence_hours must be >= 1")
        if self.cooldown_hours < 1:
            raise ValueError("cooldown_hours must be >= 1")

    def _classify(self, value: float) -> SeverityLevel | None:
        return classify_severity(
            value,
            thai_pcd_orange=self.thai_pcd_orange,
            us_epa_unhealthy=self.us_epa_unhealthy,
            thai_pcd_red=self.thai_pcd_red,
        )

    def _evaluate_city(
        self,
        city_id: str,
        city_df: pd.DataFrame,
        *,
        timestamp_col: str,
        value_col: str,
        as_of_utc: pd.Timestamp | None,
    ) -> list[AlertEpisode]:
        ordered = city_df.sort_values(timestamp_col).reset_index(drop=True)
        if ordered.empty:
            self.suppressed_boundary_spikes_by_city[city_id] = 0
            return []

        latest_ts = as_of_utc if as_of_utc is not None else ordered[timestamp_col].iloc[-1]
        cooldown_delta = pd.Timedelta(hours=self.cooldown_hours)
        step_delta = pd.Timedelta(hours=1)

        # Group contiguous breaching runs first.
        breach_runs: list[list[tuple[pd.Timestamp, float]]] = []
        current_run: list[tuple[pd.Timestamp, float]] = []

        for ts, raw_val in zip(ordered[timestamp_col], ordered[value_col], strict=True):
            if pd.isna(raw_val):
                if current_run:
                    breach_runs.append(current_run)
                    current_run = []
                continue

            val = float(raw_val)
            is_breach = self._classify(val) is not None
            if is_breach:
                if current_run and (ts - current_run[-1][0]) > step_delta:
                    breach_runs.append(current_run)
                    current_run = [(ts, val)]
                else:
                    current_run.append((ts, val))
            else:
                if current_run:
                    breach_runs.append(current_run)
                    current_run = []

        if current_run:
            breach_runs.append(current_run)

        suppressed_boundary = 0
        episodes: list[AlertEpisode] = []

        for run in breach_runs:
            run_len = len(run)
            run_start = run[0][0]
            run_end = run[-1][0]
            run_peak = max(v for _, v in run)
            run_sev = self._classify(run_peak)
            if run_sev is None:
                continue

            # Single-step spike strictly on a CAMS 12h update boundary (00:00 / 12:00 UTC)
            # is always suppressed unless sustained for >= max(2, persistence_hours).
            if run_len == 1 and _is_cams_boundary(run_start, self.cams_boundary_hours):
                suppressed_boundary += 1
                continue

            # Enforce minimum persistence_hours consecutive breach duration.
            if run_len < self.persistence_hours:
                if any(_is_cams_boundary(ts, self.cams_boundary_hours) for ts, _ in run):
                    suppressed_boundary += 1
                continue

            # Deduplicate / merge if within cooldown_hours of the previous episode.
            if episodes and (run_start - episodes[-1].end_utc) <= cooldown_delta:
                prev = episodes[-1]
                prev.end_utc = max(prev.end_utc, run_end)
                if run_peak > prev.peak_pm2_5:
                    prev.peak_pm2_5 = run_peak
                if _SEVERITY_RANK[run_sev] > _SEVERITY_RANK[prev.severity]:
                    prev.severity = run_sev
            else:
                episodes.append(
                    AlertEpisode(
                        city_id=city_id,
                        severity=run_sev,
                        start_utc=run_start,
                        end_utc=run_end,
                        peak_pm2_5=run_peak,
                        status="closed",
                        suppressed_boundary_spikes=0,
                    )
                )

        self.suppressed_boundary_spikes_by_city[city_id] = suppressed_boundary

        for idx, ep in enumerate(episodes):
            ep.suppressed_boundary_spikes = suppressed_boundary
            is_last = idx == len(episodes) - 1
            if is_last and (latest_ts - ep.end_utc) < cooldown_delta:
                ep.status = "active"
            else:
                ep.status = "closed"

        return episodes

    def evaluate(
        self,
        df: pd.DataFrame,
        *,
        timestamp_col: str = "timestamp_utc",
        value_col: str = "pm2_5",
        city_col: str = "city_id",
        as_of_utc: datetime | str | pd.Timestamp | None = None,
    ) -> pd.DataFrame:
        """Evaluate hourly PM2.5 observations/forecasts and return deduplicated alert episodes."""
        self.suppressed_boundary_spikes_by_city = {}
        if df.empty:
            return _empty_alerts_df()

        work = df.copy()
        if city_col not in work.columns:
            work[city_col] = "bangkok"
        if timestamp_col not in work.columns:
            raise KeyError(f"Missing timestamp column '{timestamp_col}'.")
        if value_col not in work.columns:
            raise KeyError(f"Missing PM2.5 value column '{value_col}'.")

        work[timestamp_col] = pd.to_datetime(work[timestamp_col], utc=True)
        resolved_as_of = (
            pd.Timestamp(as_of_utc).tz_convert("UTC")
            if as_of_utc is not None and pd.Timestamp(as_of_utc).tzinfo is not None
            else (
                pd.Timestamp(as_of_utc, tz="UTC")
                if as_of_utc is not None
                else None
            )
        )

        all_episodes: list[AlertEpisode] = []
        for city_id, group in work.groupby(city_col, sort=True):
            all_episodes.extend(
                self._evaluate_city(
                    str(city_id),
                    group,
                    timestamp_col=timestamp_col,
                    value_col=value_col,
                    as_of_utc=resolved_as_of,
                )
            )

        if not all_episodes:
            return _empty_alerts_df()

        out = pd.DataFrame([ep.to_dict() for ep in all_episodes], columns=list(ALERT_COLUMNS))
        out["start_utc"] = pd.to_datetime(out["start_utc"], utc=True)
        out["end_utc"] = pd.to_datetime(out["end_utc"], utc=True)
        out["peak_pm2_5"] = out["peak_pm2_5"].astype(float)
        out["suppressed_boundary_spikes"] = out["suppressed_boundary_spikes"].astype(int)
        return out.sort_values(["city_id", "start_utc"]).reset_index(drop=True)


def evaluate_alert_episodes(
    df: pd.DataFrame,
    *,
    timestamp_col: str = "timestamp_utc",
    value_col: str = "pm2_5",
    city_col: str = "city_id",
    persistence_hours: int | None = None,
    cooldown_hours: int | None = None,
    thai_pcd_orange: float | None = None,
    us_epa_unhealthy: float | None = None,
    thai_pcd_red: float | None = None,
    as_of_utc: datetime | str | pd.Timestamp | None = None,
    as_dicts: bool = False,
) -> pd.DataFrame | list[dict[str, Any]]:
    """Convenience functional interface for ``AlertEngine.evaluate``."""
    engine = AlertEngine(
        thai_pcd_orange=thai_pcd_orange,
        us_epa_unhealthy=us_epa_unhealthy,
        thai_pcd_red=thai_pcd_red,
        persistence_hours=persistence_hours,
        cooldown_hours=cooldown_hours,
    )
    episodes_df = engine.evaluate(
        df,
        timestamp_col=timestamp_col,
        value_col=value_col,
        city_col=city_col,
        as_of_utc=as_of_utc,
    )
    if as_dicts:
        return episodes_df.to_dict(orient="records")
    return episodes_df


__all__ = [
    "ALERT_COLUMNS",
    "AlertEngine",
    "AlertEpisode",
    "classify_severity",
    "evaluate_alert_episodes",
]
