"""Starter experimental model candidates compatible with ``pm25_ops`` estimators."""

from __future__ import annotations

from typing import Any

from pm25_ops.modeling.baselines import RidgeBaseline
from pm25_ops.modeling.train import LightGBMForecaster

from .eval_harness import ExperimentSpec
from .features_exp import add_experimental_features

_HUBER_LGBM_PARAMS: dict[str, Any] = {
    "objective": "huber",
    "alpha": 5.0,
    "n_estimators": 150,
    "learning_rate": 0.05,
    "num_leaves": 31,
    "min_child_samples": 20,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "random_state": 42,
    "n_jobs": -1,
    "verbose": -1,
}


def build_experimental_specs() -> list[ExperimentSpec]:
    """Return starter experimental candidates for ``eval_harness.run_benchmark``."""
    return [
        ExperimentSpec(
            name="exp_ridge_alpha_10",
            model_factory=lambda: RidgeBaseline(alpha=10.0),
            feature_fn=add_experimental_features,
            notes="Ridge(alpha=10.0) + causal momentum & ventilation features",
        ),
        ExperimentSpec(
            name="exp_lgbm_huber",
            model_factory=lambda: LightGBMForecaster(
                mode="direct", params=dict(_HUBER_LGBM_PARAMS)
            ),
            feature_fn=None,
            notes="LightGBM direct with Huber loss (alpha=5.0) on production features",
        ),
        ExperimentSpec(
            name="exp_lgbm_huber_plus_features",
            model_factory=lambda: LightGBMForecaster(
                mode="direct", params=dict(_HUBER_LGBM_PARAMS)
            ),
            feature_fn=add_experimental_features,
            notes="LightGBM direct with Huber loss (alpha=5.0) + causal experimental features",
        ),
    ]


__all__ = ["build_experimental_specs"]
