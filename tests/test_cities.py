"""The active city list is the one place a city is turned on; everything else follows it."""

from __future__ import annotations

from pathlib import Path

import pytest
from app.content import CITY_NAMES, city_name, order_cities

from pm25_ops.config import active_city_ids, load_cities, load_station_targets
from pm25_ops.ingestion.open_meteo import load_city_coordinates

REPO = Path(__file__).resolve().parents[1]


def test_active_cities_in_file_order() -> None:
    assert active_city_ids() == ["bangkok", "chiang_mai", "chiang_rai", "nan", "khon_kaen", "hat_yai", "rayong"]


@pytest.mark.parametrize("city", active_city_ids())
def test_every_active_city_is_servable(city: str) -> None:
    stations = load_station_targets().for_city(city)
    assert stations.air4thai, f"{city} has no Air4Thai monitors in configs/stations.yaml"
    names = load_station_targets().station_names
    assert all(s in names for s in stations.air4thai), f"{city}: station without a display name"
    assert city in load_city_coordinates(REPO / "configs" / "cities.yaml")
    assert city in CITY_NAMES and CITY_NAMES[city]["th"] and CITY_NAMES[city]["en"]
    lat, lon = load_cities()[city].latitude, load_cities()[city].longitude
    assert 5.0 <= lat <= 21.0 and 97.0 <= lon <= 106.0  # inside Thailand


def test_city_names_and_dropdown_order() -> None:
    assert city_name("nan", "th") == "น่าน" and city_name("hat_yai", "en") == "Hat Yai"
    assert city_name("phuket", "en") == "Phuket"  # unknown IDs still read well
    assert order_cities({"rayong", "phuket", "bangkok", "chiang_rai"}) == ["bangkok", "chiang_rai", "rayong", "phuket"]


def test_hourly_cli_defaults_to_active_cities(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    from pm25_ops.scoring import hourly_job

    seen: dict[str, object] = {}

    def fake_run(**kwargs: object) -> object:
        seen.update(kwargs)
        raise SystemExit(0)

    monkeypatch.setattr(hourly_job, "run_hourly_job", fake_run)
    with pytest.raises(SystemExit):
        hourly_job.main(["--synthetic-smoke", "--ledger-dir", str(tmp_path)])
    assert list(seen["cities"]) == active_city_ids()
