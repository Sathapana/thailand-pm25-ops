"""Baselines, training pipeline, and Golden Reference Events evaluation."""

from pm25_ops.modeling.baselines import (
    PersistenceBaseline,
    RawCamsBaseline,
    RidgeBaseline,
    SeasonalNaive24hBaseline,
    compute_metrics,
)
from pm25_ops.modeling.golden_events import (
    BANGKOK_GOLDEN_EVENTS,
    GoldenEvent,
    evaluate_golden_events,
)

__all__ = [
    "BANGKOK_GOLDEN_EVENTS",
    "GoldenEvent",
    "PersistenceBaseline",
    "RawCamsBaseline",
    "RidgeBaseline",
    "SeasonalNaive24hBaseline",
    "compute_metrics",
    "evaluate_golden_events",
]
