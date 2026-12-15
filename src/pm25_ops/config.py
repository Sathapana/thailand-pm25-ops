"""Configuration loaders for city metadata and operational PM2.5 thresholds."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

DEFAULT_CITY: str = "bangkok"
DEFAULT_HORIZONS: tuple[int, ...] = (6, 24)

_REPO_ROOT = Path(__file__).resolve().parents[2]


def _resolve_config_path(filename: str, path: str | Path | None = None) -> Path:
    """Resolve a YAML config file path from explicit arg, env var, or repo defaults."""
    if path is not None:
        return Path(path)

    env_dir = os.environ.get("PM25_CONFIG_DIR")
    if env_dir:
        return Path(env_dir) / filename

    repo_candidate = _REPO_ROOT / "configs" / filename
    if repo_candidate.exists():
        return repo_candidate

    return Path("configs") / filename


def _read_yaml(path: Path) -> dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(f"Configuration file not found: {path}")
    with path.open("r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh)
    if not isinstance(data, dict):
        raise ValueError(f"Expected a YAML mapping in {path}")
    return data


@dataclass(frozen=True)
class CityConfig:
    """Geographic and rollout metadata for a monitored city."""

    city_id: str
    name: str
    latitude: float
    longitude: float
    timezone: str = "Asia/Bangkok"
    level: int = 1
    active: bool = False

    def __post_init__(self) -> None:
        if not self.city_id:
            raise ValueError("city_id must be non-empty")
        if not (-90.0 <= self.latitude <= 90.0):
            raise ValueError(f"Invalid latitude for {self.city_id}: {self.latitude}")
        if not (-180.0 <= self.longitude <= 180.0):
            raise ValueError(f"Invalid longitude for {self.city_id}: {self.longitude}")
        if self.level < 1:
            raise ValueError(f"Invalid rollout level for {self.city_id}: {self.level}")


@dataclass(frozen=True)
class ThresholdConfig:
    """Health alert thresholds, hysteresis windows, and drift-gate criteria."""

    thai_pcd_orange: float
    thai_pcd_red: float
    us_epa_unhealthy: float
    persistence_hours: int
    cooldown_hours: int
    mae_ratio_threshold: float
    ss_cams_negative_hours: int

    def __post_init__(self) -> None:
        if not (0.0 < self.thai_pcd_orange < self.us_epa_unhealthy < self.thai_pcd_red):
            raise ValueError(
                "Expected 0 < thai_pcd_orange < us_epa_unhealthy < thai_pcd_red"
            )
        if self.persistence_hours < 1 or self.cooldown_hours < 1:
            raise ValueError("Hysteresis hours must be >= 1")
        if self.mae_ratio_threshold <= 1.0:
            raise ValueError("mae_ratio_threshold must be > 1.0")
        if self.ss_cams_negative_hours < 1:
            raise ValueError("ss_cams_negative_hours must be >= 1")


def load_cities(path: str | Path | None = None) -> dict[str, CityConfig]:
    """Load city configurations keyed by canonical `city_id`."""
    resolved = _resolve_config_path("cities.yaml", path)
    raw = _read_yaml(resolved)
    cities_section = raw.get("cities")
    if not isinstance(cities_section, dict) or not cities_section:
        raise ValueError(f"Missing or empty 'cities' mapping in {resolved}")

    cities: dict[str, CityConfig] = {}
    for city_id, entry in cities_section.items():
        if not isinstance(entry, dict):
            raise ValueError(f"City entry '{city_id}' must be a mapping")
        cities[str(city_id)] = CityConfig(
            city_id=str(city_id),
            name=str(entry["name"]),
            latitude=float(entry["latitude"]),
            longitude=float(entry["longitude"]),
            timezone=str(entry.get("timezone", "Asia/Bangkok")),
            level=int(entry.get("level", 1)),
            active=bool(entry.get("active", False)),
        )
    return cities


def active_city_ids(path: str | Path | None = None) -> list[str]:
    """IDs of the cities marked ``active: true`` in ``cities.yaml``, in file order."""
    return [city_id for city_id, city in load_cities(path).items() if city.active]


def load_thresholds(path: str | Path | None = None) -> ThresholdConfig:
    """Load PM2.5 health thresholds, hysteresis settings, and drift gates."""
    resolved = _resolve_config_path("thresholds.yaml", path)
    raw = _read_yaml(resolved)

    health = raw.get("health_thresholds_ugm3", {})
    hysteresis = raw.get("alert_hysteresis", {})
    drift = raw.get("drift_gates", {})

    return ThresholdConfig(
        thai_pcd_orange=float(health["thai_pcd_orange"]),
        thai_pcd_red=float(health["thai_pcd_red"]),
        us_epa_unhealthy=float(health["us_epa_unhealthy"]),
        persistence_hours=int(hysteresis["persistence_hours"]),
        cooldown_hours=int(hysteresis["cooldown_hours"]),
        mae_ratio_threshold=float(drift["mae_ratio_threshold"]),
        ss_cams_negative_hours=int(drift["ss_cams_negative_hours"]),
    )


@dataclass(frozen=True)
class CityStations:
    """Ground-truth monitors whose hourly median PM2.5 is a city's forecast target."""

    city_id: str
    air4thai: tuple[str, ...] = ()
    openaq_location_ids: tuple[int, ...] = ()


@dataclass(frozen=True)
class StationTargetConfig:
    """Station-target settings loaded from ``configs/stations.yaml``."""

    cities: dict[str, CityStations]
    aggregation: str = "median"
    min_stations: int = 1
    max_valid_ugm3: float = 1000.0
    # Display names of monitors (station_id -> name), shown on the dashboard.
    station_names: dict[str, str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.aggregation not in {"median", "mean"}:
            raise ValueError(f"aggregation must be 'median' or 'mean', got {self.aggregation!r}")
        if self.min_stations < 1:
            raise ValueError("min_stations must be >= 1")
        if self.max_valid_ugm3 <= 0.0:
            raise ValueError("max_valid_ugm3 must be > 0")

    def for_city(self, city_id: str) -> CityStations:
        """Return the configured stations for ``city_id`` (empty if none configured)."""
        return self.cities.get(city_id, CityStations(city_id=city_id))


def load_station_targets(path: str | Path | None = None) -> StationTargetConfig:
    """Load ground-truth station mappings keyed by canonical ``city_id``."""
    resolved = _resolve_config_path("stations.yaml", path)
    raw = _read_yaml(resolved)
    section = raw.get("cities") or {}
    if not isinstance(section, dict):
        raise ValueError(f"'cities' must be a mapping in {resolved}")

    cities: dict[str, CityStations] = {}
    for city_id, entry in section.items():
        entry = entry or {}
        if not isinstance(entry, dict):
            raise ValueError(f"Station entry '{city_id}' must be a mapping")
        cities[str(city_id)] = CityStations(
            city_id=str(city_id),
            air4thai=tuple(str(s).strip() for s in entry.get("air4thai") or () if str(s).strip()),
            openaq_location_ids=tuple(int(x) for x in entry.get("openaq_location_ids") or ()),
        )

    return StationTargetConfig(
        cities=cities,
        aggregation=str(raw.get("aggregation", "median")),
        min_stations=int(raw.get("min_stations", 1)),
        max_valid_ugm3=float(raw.get("max_valid_ugm3", 1000.0)),
        station_names={str(k): str(v) for k, v in (raw.get("station_names") or {}).items()},
    )


__all__ = [
    "DEFAULT_CITY",
    "DEFAULT_HORIZONS",
    "CityConfig",
    "CityStations",
    "StationTargetConfig",
    "ThresholdConfig",
    "active_city_ids",
    "load_cities",
    "load_station_targets",
    "load_thresholds",
]
