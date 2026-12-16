"""Cross-layer contract parity tests between ``app/``, ``src/``, and ``configs/``."""

from __future__ import annotations

import pytest
from app.content import CITY_NAMES, GROUP_LABELS, PM25_LEVELS, classify_pm25, feature_label
from app.dashboard import (
    MODEL_LABELS,
    THAI_PCD_ORANGE,
    THAI_PCD_RED,
    US_EPA_UNHEALTHY,
    _model_kind_note,
)

from pm25_ops.config import active_city_ids, load_thresholds
from pm25_ops.features.regional import REGIONAL_FEATURE_COLUMNS
from pm25_ops.modeling.explain import GROUP_KEYS, feature_group
from pm25_ops.modeling.train import build_model_factories
from pm25_ops.monitoring.alerts import classify_severity
from pm25_ops.serving.api import classify_thai_pcd_aqi

POOLED_MODEL_KEYS: frozenset[str] = frozenset(
    {"pooled_ridge_plus_regional", "pooled_ridge_lgbm_hybrid"}
)


def test_group_labels_match_explain_group_keys() -> None:
    """Every explanation driver group key has Thai and English copy in ``app.content``."""
    assert set(GROUP_LABELS.keys()) == set(GROUP_KEYS)
    for key in GROUP_KEYS:
        entry = GROUP_LABELS[key]
        assert entry.get("th"), f"Missing Thai label for group {key!r}"
        assert entry.get("en"), f"Missing English label for group {key!r}"


def test_pm25_levels_match_api_classifier_and_thresholds_config() -> None:
    """Thai PCD AQI bands agree across ``app.content``, ``serving.api``, ``alerts``, and YAML."""
    thresholds = load_thresholds()

    # Dashboard constants match configs/thresholds.yaml
    assert THAI_PCD_ORANGE == pytest.approx(thresholds.thai_pcd_orange)
    assert THAI_PCD_RED == pytest.approx(thresholds.thai_pcd_red)
    assert US_EPA_UNHEALTHY == pytest.approx(thresholds.us_epa_unhealthy)

    # PM25_LEVELS upper bounds align with Thai PCD thresholds
    levels_by_key = {level["key"]: level for level in PM25_LEVELS}
    assert list(levels_by_key) == [
        "very_good",
        "good",
        "moderate",
        "unhealthy_sensitive",
        "unhealthy",
    ]
    assert levels_by_key["moderate"]["max"] == pytest.approx(thresholds.thai_pcd_orange)
    assert levels_by_key["unhealthy_sensitive"]["max"] < thresholds.thai_pcd_red

    # Every 0.1-resolution Thai PCD boundary maps consistently between app and API
    key_to_api = {
        "very_good": "Very Good",
        "good": "Good",
        "moderate": "Moderate",
        "unhealthy_sensitive": "Unhealthy for Sensitive Groups",
        "unhealthy": "Unhealthy",
    }
    for pm25 in (0.0, 15.0, 15.1, 25.0, 25.1, 37.5, 37.6, 75.0, 75.1, 100.0):
        app_level = classify_pm25(pm25)
        assert app_level is not None
        assert classify_thai_pcd_aqi(pm25) == key_to_api[app_level["key"]]

    # Exact Red onset (75.1) and sub-tenth value (75.05) agree between API and AlertEngine
    assert classify_thai_pcd_aqi(75.05) == "Unhealthy for Sensitive Groups"
    assert classify_severity(75.05) != "thai_pcd_red"
    assert classify_thai_pcd_aqi(thresholds.thai_pcd_red) == "Unhealthy"
    assert classify_severity(thresholds.thai_pcd_red) == "thai_pcd_red"


def test_city_names_match_active_cities_config() -> None:
    """``app.content.CITY_NAMES`` covers every active city in ``configs/cities.yaml``."""
    active = active_city_ids()
    assert set(CITY_NAMES.keys()) == set(active)
    for city_id in active:
        names = CITY_NAMES[city_id]
        assert names.get("th"), f"Missing Thai name for active city {city_id!r}"
        assert names.get("en"), f"Missing English name for active city {city_id!r}"


def test_model_labels_match_training_candidates() -> None:
    """``app.dashboard.MODEL_LABELS`` covers single-city and pooled training candidates."""
    factories = build_model_factories(["pm2_5_current"], has_cams=True)
    expected_keys = set(factories.keys()) | POOLED_MODEL_KEYS
    assert set(MODEL_LABELS.keys()) == expected_keys
    for model_key in expected_keys:
        labels = MODEL_LABELS[model_key]
        assert labels.get("th"), f"Missing Thai label for model {model_key!r}"
        assert labels.get("en"), f"Missing English label for model {model_key!r}"

    assert _model_kind_note("pooled_ridge_plus_regional@2026-12-15") == "why_model_ridge"
    assert _model_kind_note("pooled_ridge_lgbm_hybrid@2026-12-15") == "why_model_hybrid"


def test_regional_features_have_bilingual_labels_and_groups() -> None:
    """Every regional feature and city indicator has TH/EN copy and maps to a valid group."""
    for col in REGIONAL_FEATURE_COLUMNS:
        assert feature_group(col) == "recent_pm"
        for lang in ("th", "en"):
            label, unit = feature_label(col, lang)
            assert label != col, (col, lang)
            assert unit == "µg/m³"

    for cid in active_city_ids():
        col = f"city_is_{cid}"
        for lang in ("th", "en"):
            label, _ = feature_label(col, lang)
            assert label != col, (col, lang)
