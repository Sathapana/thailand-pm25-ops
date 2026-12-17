"""Round-4 model improvement study: fix the cities where no single architecture wins.

The 7-city ablation (``03_7city_ablation_and_aci.ipynb``) returned ``NO_GO``: pooled
Ridge / Ridge+LGBM beat production in Bangkok, Chiang Mai and Chiang Rai but lost in
low-concentration Hat Yai and in Nan / Rayong, so no arm reached the 70% city win rate.
This module tests three targeted fixes against the EXACT production selection rule
(best of the 8 candidates that ``pm25_ops.modeling.hub_registry.train_champion`` ranks):

1. **Variance-stabilised pooled Ridge** (``log_target=True``): fits ``log1p(PM2.5)`` and
   ``log1p`` of every PM level feature, so high-PM cities stop dominating the pooled fit
   and low-PM cities such as Hat Yai keep their own scale.
2. **Recency + target-city weighting** (``half_life_days``, ``target_city_weight``):
   exponential sample weights follow the October -> December haze-season drift and
   up-weight the city being forecast inside the pooled panel.
3. **Honest per-city forecast combination** (``online_select``, ``stacked_ensemble``):
   for fold ``i`` the weights are fitted only on out-of-fold predictions of earlier folds
   whose ``target_time_utc`` is strictly before fold ``i`` starts (zero leakage), then a
   convex, shrunk combination of the top-k candidates is applied to fold ``i``.

Every arm and the production champion are scored on the same evaluation folds
(``folds[warmup_folds:]``), so the ensemble's warm-up fold never flatters any arm.
"""

from __future__ import annotations

import logging
import math
import os
import warnings
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.optimize import nnls
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from pm25_ops.features.pipeline import (
    CAMS_COL,
    TARGET_COL,
    build_features,
    get_feature_columns,
    select_trainable_rows,
)
from pm25_ops.modeling.baselines import compute_metrics
from pm25_ops.modeling.hub_registry import (
    _build_pooled_feature_frame,
    _cross_validate_pooled_candidates,
)
from pm25_ops.modeling.train import (
    build_model_factories,
    cross_validate_models,
    expanding_window_splits,
)

from .ablation import compute_oof_aci_coverage_90
from .drive_sync import WorkspacePaths, sync_results_to_drive
from .eval_harness import THAI_PCD_RED_LIMIT, _binary_f1_at, load_city_dataset
from .gpu_models import (
    _chronological_tail_split,
    _is_gpu_runtime_error,
    build_multicity_pooled_dataset,
    detect_gpu,
)

logger = logging.getLogger(__name__)

IMPROVE_DETAIL_COLUMNS: tuple[str, ...] = (
    "experiment_group",
    "city_id",
    "horizon_h",
    "arm_name",
    "arm_family",
    "prod_champ_name",
    "prod_champ_mae",
    "prod_champ_f1_37_5",
    "cv_mae",
    "delta_vs_prod_mae",
    "beats_prod_mae",
    "cv_rmse",
    "peak_mae_37_5",
    "exceedance_f1_37_5",
    "delta_vs_prod_f1_37_5",
    "exceedance_f1_75_1",
    "aci_coverage_90",
    "aci_mean_width_90",
    "n_eval_rows",
)

IMPROVE_SUMMARY_COLUMNS: tuple[str, ...] = (
    "horizon_h",
    "arm_name",
    "arm_family",
    "n_cities",
    "n_cities_beat_prod",
    "win_rate_mae",
    "mean_prod_mae",
    "mean_cv_mae",
    "mean_delta_mae",
    "median_delta_mae",
    "worst_city_delta_mae",
    "mean_f1_37_5",
    "mean_delta_f1_37_5",
    "mean_aci_cov_90",
    "mean_aci_width_90",
    "fleet_folds_won",
    "n_folds",
    "fleet_p_value",
    "p_threshold",
    "blocked_by",
    "promotion_ready",
)

WEIGHT_COLUMNS: tuple[str, ...] = ("city_id", "horizon_h", "fold_id", "candidate", "weight")

PROD_CANDIDATE_PREFIX = "prod:"
NEW_POOLED_ARMS: tuple[str, ...] = (
    "pooled_ridge_log",
    "pooled_ridge_recency",
    "pooled_ridge_log_recency",
    "pooled_hybrid_log_recency",
)
GPU_ARMS: tuple[str, ...] = ("pooled_hybrid_xgb_bag",)
ENSEMBLE_ARMS: tuple[str, ...] = ("online_select", "stacked_ensemble")

# Columns holding PM2.5 *levels* (log1p-transformed in log mode). Signed deltas, spreads
# and biases are left untouched because log1p is undefined / meaningless for them.
_LEVEL_TOKENS: tuple[str, ...] = ("pm2_5", "pm25")
_NON_LEVEL_TOKENS: tuple[str, ...] = ("std", "bias", "diff", "change", "delta", "interpolated")

# Promotion gates (shared with the 7-city ablation, plus F1 and calibration guards).
MIN_WIN_RATE = 0.70
MAX_F1_DROP = 0.02
MIN_ACI_COVERAGE = 0.85

# Per-city adoption gates. Picking the best of several arms on the same folds that score
# it (winner's curse) makes small gains look real, so a per-city switch must also beat
# production in every evaluation fold and pass a one-sided paired block-bootstrap test
# whose level is Bonferroni-corrected for the number of arms compared for that city.
MIN_GAIN_MAE = 0.05
PER_CITY_ALPHA = 0.05
MIN_FOLD_WIN_FRAC = 1.0
BOOTSTRAP_BLOCK_HOURS = 24
BOOTSTRAP_REPS = 2000

RECOMMENDATION_COLUMNS: tuple[str, ...] = (
    "city_id",
    "horizon_h",
    "prod_champ_name",
    "prod_champ_mae",
    "n_arms_compared",
    "best_arm",
    "best_arm_mae",
    "gain_mae",
    "gain_pct",
    "best_arm_folds_won",
    "best_arm_p_value",
    "best_arm_blocked_by",
    "p_threshold",
    "n_folds",
    "confirmed_arm",
    "confirmed_gain_mae",
    "confirmed_p_value",
    "recommendation",
)

VERDICTS: tuple[str, ...] = (
    "GO_PROMOTE",
    "CONDITIONAL_GO",
    "PER_CITY_ONLY",
    "NO_GO",
    "HOLD_SYNTHETIC_DATA",
)


def is_level_column(col: str) -> bool:
    """Return True for PM2.5 level features that are safe to ``log1p``-transform."""
    name = col.lower()
    return any(tok in name for tok in _LEVEL_TOKENS) and not any(
        tok in name for tok in _NON_LEVEL_TOKENS
    )


def recency_weights(
    issue_times: pd.Series,
    *,
    half_life_days: float | None,
    city_ids: pd.Series | None = None,
    target_city: str | None = None,
    target_city_weight: float = 1.0,
) -> np.ndarray:
    """Exponential-decay sample weights (newest row = 1.0) times a target-city multiplier.

    Weights are normalised to mean 1 so Ridge's ``alpha`` keeps the same meaning.
    """
    ts = pd.to_datetime(issue_times, utc=True)
    n = len(ts)
    weights = np.ones(n, dtype=float)
    if half_life_days is not None and half_life_days > 0 and n > 0:
        age_h = (ts.max() - ts).dt.total_seconds().to_numpy(dtype=float) / 3600.0
        weights *= np.power(0.5, age_h / (float(half_life_days) * 24.0))
    if city_ids is not None and target_city is not None and target_city_weight != 1.0:
        is_target = city_ids.astype(str).str.lower().to_numpy() == str(target_city).lower()
        weights[is_target] *= float(target_city_weight)
    mean_w = float(np.mean(weights)) if n else 1.0
    return weights / mean_w if mean_w > 0 else weights


def _finite_cols(X: pd.DataFrame, cols: Sequence[str]) -> list[str]:
    kept = [
        c
        for c in cols
        if c in X.columns
        and np.isfinite(pd.to_numeric(X[c], errors="coerce").to_numpy(float)).any()
    ]
    if not kept:
        raise ValueError("All candidate feature columns are empty/NaN in the training data.")
    return kept


class WeightedPooledRidge:
    """Pooled Ridge with optional log1p target/levels and recency + target-city weights."""

    accepts_dataframe = True

    def __init__(
        self,
        *,
        feature_cols: Sequence[str],
        alpha: float = 10.0,
        log_target: bool = False,
        half_life_days: float | None = None,
        target_city: str | None = None,
        target_city_weight: float = 1.0,
    ) -> None:
        self.feature_cols = list(feature_cols)
        self.alpha = float(alpha)
        self.log_target = bool(log_target)
        self.half_life_days = half_life_days
        self.target_city = target_city
        self.target_city_weight = float(target_city_weight)
        self.kept_feature_cols_: list[str] = []
        self.pipeline_: Pipeline | None = None

    def _matrix(self, X: pd.DataFrame) -> np.ndarray:
        mat = X[self.kept_feature_cols_].apply(pd.to_numeric, errors="coerce").astype(float)
        if self.log_target:
            for col in self.kept_feature_cols_:
                if is_level_column(col):
                    mat[col] = np.log1p(mat[col].clip(lower=0.0))
        return mat.to_numpy(dtype=float)

    def to_model_space(self, y: np.ndarray) -> np.ndarray:
        y = np.asarray(y, dtype=float)
        return np.log1p(np.clip(y, 0.0, None)) if self.log_target else y

    def from_model_space(self, z: np.ndarray) -> np.ndarray:
        z = np.asarray(z, dtype=float)
        out = np.expm1(np.clip(z, -10.0, 10.0)) if self.log_target else z
        return np.clip(out, 0.0, None)

    def sample_weights(self, X: pd.DataFrame) -> np.ndarray:
        return recency_weights(
            X["forecast_issue_time_utc"],
            half_life_days=self.half_life_days,
            city_ids=X["city_id"] if "city_id" in X.columns else None,
            target_city=self.target_city,
            target_city_weight=self.target_city_weight,
        )

    def fit(self, X: pd.DataFrame, y: pd.Series | np.ndarray) -> WeightedPooledRidge:
        self.kept_feature_cols_ = _finite_cols(X, self.feature_cols)
        self.pipeline_ = Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
                ("ridge", Ridge(alpha=self.alpha)),
            ]
        )
        self.pipeline_.fit(
            self._matrix(X),
            self.to_model_space(np.asarray(y, dtype=float)),
            ridge__sample_weight=self.sample_weights(X),
        )
        return self

    def predict_model_space(self, X: pd.DataFrame) -> np.ndarray:
        if self.pipeline_ is None:
            raise RuntimeError("WeightedPooledRidge must be fitted before predict().")
        return np.asarray(self.pipeline_.predict(self._matrix(X)), dtype=float)

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return self.from_model_space(self.predict_model_space(X))


class LogRidgeLGBMHybrid:
    """``WeightedPooledRidge`` + shallow LightGBM on its residual (in model space).

    A chronological inner tail picks the boosting rounds and a residual shrinkage weight
    from ``shrinkage_grid`` by MAE in ug/m^3; both stages are then refitted on all rows.
    """

    accepts_dataframe = True

    def __init__(
        self,
        ridge_kwargs: dict[str, Any],
        lgbm_params: dict[str, Any] | None = None,
        val_fraction: float = 0.15,
        shrinkage_grid: Sequence[float] = (0.0, 0.25, 0.5, 0.75, 1.0),
    ) -> None:
        self.ridge_kwargs = dict(ridge_kwargs)
        self.feature_cols = list(self.ridge_kwargs["feature_cols"])
        self.val_fraction = float(val_fraction)
        self.shrinkage_grid = tuple(float(s) for s in shrinkage_grid)
        self.lgbm_params: dict[str, Any] = {
            "objective": "huber",
            "alpha": 0.5,
            "n_estimators": 500,
            "learning_rate": 0.03,
            "num_leaves": 15,
            "max_depth": 4,
            "min_child_samples": 40,
            "subsample": 0.8,
            "subsample_freq": 1,
            "colsample_bytree": 0.8,
            "reg_lambda": 10.0,
            "random_state": 42,
            "n_jobs": -1,
            "verbose": -1,
        }
        if lgbm_params:
            self.lgbm_params.update(lgbm_params)
        self.ridge_: WeightedPooledRidge | None = None
        self.booster_: lgb.LGBMRegressor | None = None
        self.shrinkage_: float = 0.0
        self.best_iteration_: int | None = None

    def _fit_stages(
        self, X: pd.DataFrame, y: np.ndarray, n_estimators: int | None, eval_X: pd.DataFrame | None
    ) -> tuple[WeightedPooledRidge, lgb.LGBMRegressor, int]:
        ridge = WeightedPooledRidge(**self.ridge_kwargs).fit(X, y)
        resid = ridge.to_model_space(y) - ridge.predict_model_space(X)
        params = dict(self.lgbm_params)
        if n_estimators is not None:
            params["n_estimators"] = int(n_estimators)
        booster = lgb.LGBMRegressor(**params)
        cols = ridge.kept_feature_cols_
        fit_kwargs: dict[str, Any] = {"sample_weight": ridge.sample_weights(X)}
        if eval_X is not None:
            eval_resid = ridge.to_model_space(eval_X[TARGET_COL].to_numpy(float)) - (
                ridge.predict_model_space(eval_X)
            )
            fit_kwargs["eval_set"] = [(eval_X[cols].astype(float), eval_resid)]
            fit_kwargs["callbacks"] = [lgb.early_stopping(40, verbose=False)]
        with warnings.catch_warnings():
            # LightGBM >= 4.6 deprecates ``eval_set`` in favour of ``eval_X``/``eval_y``,
            # which older Colab images do not accept yet; keep the portable spelling quiet.
            warnings.filterwarnings("ignore", message=".*eval_set.*deprecated")
            booster.fit(X[cols].astype(float), resid, **fit_kwargs)
        best = getattr(booster, "best_iteration_", None)
        n_used = int(best) if best else int(params["n_estimators"])
        return ridge, booster, n_used

    def _combine(
        self, ridge: WeightedPooledRidge, booster: lgb.LGBMRegressor, X: pd.DataFrame, s: float
    ) -> np.ndarray:
        z = ridge.predict_model_space(X)
        z = z + s * np.asarray(booster.predict(X[ridge.kept_feature_cols_].astype(float)), float)
        return ridge.from_model_space(z)

    def fit(self, X: pd.DataFrame, y: pd.Series | np.ndarray) -> LogRidgeLGBMHybrid:
        work = X.assign(**{TARGET_COL: np.asarray(y, dtype=float)}).sort_values(
            "forecast_issue_time_utc", kind="mergesort"
        )
        work = work.reset_index(drop=True)
        y_all = work[TARGET_COL].to_numpy(float)
        tr_idx, va_idx = _chronological_tail_split(
            work, val_fraction=self.val_fraction, min_rows=200
        )

        n_estimators: int | None = None
        self.shrinkage_ = 0.5
        if va_idx.size > 0:
            tr, va = work.iloc[tr_idx], work.iloc[va_idx]
            ridge, booster, n_estimators = self._fit_stages(tr, y_all[tr_idx], None, va)
            y_va = y_all[va_idx]
            maes = {
                s: float(np.mean(np.abs(self._combine(ridge, booster, va, s) - y_va)))
                for s in self.shrinkage_grid
            }
            self.shrinkage_ = min(maes, key=lambda s: (maes[s], s))

        self.ridge_, self.booster_, self.best_iteration_ = self._fit_stages(
            work, y_all, n_estimators, None
        )
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        if self.ridge_ is None or self.booster_ is None:
            raise RuntimeError("LogRidgeLGBMHybrid must be fitted before predict().")
        return self._combine(self.ridge_, self.booster_, X, self.shrinkage_)


# Residual-stage search space for :class:`RidgeXGBBagHybrid`. Each config is early-stopped
# on the inner tail, so the grid is cheap on a CUDA GPU (one L4 fits all configs in seconds).
DEFAULT_XGB_GRID: tuple[dict[str, Any], ...] = (
    {"max_depth": 3, "min_child_weight": 20.0},
    {"max_depth": 5, "min_child_weight": 20.0},
    {"max_depth": 5, "min_child_weight": 80.0},
    {"max_depth": 7, "min_child_weight": 40.0},
    {"max_depth": 7, "min_child_weight": 160.0},
    {"max_depth": 9, "min_child_weight": 80.0},
)


class RidgeXGBBagHybrid:
    """Recency-weighted pooled Ridge + a tuned, bagged XGBoost residual stage.

    Built to use a CUDA GPU (``device="cuda"``) for work that is too slow to justify on
    CPU in every fold: on a chronological inner tail it early-stops every config in
    ``param_grid`` and picks the config and a residual shrinkage weight by MAE in
    ug/m^3; then it refits Ridge on all rows and averages ``n_bags`` boosters with
    different seeds (row/column subsampling), which lowers the variance of the residual
    stage on a short history. Falls back to CPU when CUDA is missing or fails.
    """

    accepts_dataframe = True

    def __init__(
        self,
        ridge_kwargs: dict[str, Any],
        *,
        use_gpu: bool = False,
        n_bags: int = 5,
        param_grid: Sequence[dict[str, Any]] = DEFAULT_XGB_GRID,
        xgb_params: dict[str, Any] | None = None,
        val_fraction: float = 0.15,
        shrinkage_grid: Sequence[float] = (0.0, 0.25, 0.5, 0.75, 1.0),
        early_stopping_rounds: int = 50,
        n_threads: int = -1,
        seed: int = 42,
    ) -> None:
        self.ridge_kwargs = dict(ridge_kwargs)
        self.feature_cols = list(self.ridge_kwargs["feature_cols"])
        self.use_gpu = bool(use_gpu)
        self.n_bags = max(1, int(n_bags))
        self.param_grid = tuple(dict(c) for c in param_grid) or ({},)
        self.val_fraction = float(val_fraction)
        self.shrinkage_grid = tuple(float(x) for x in shrinkage_grid)
        self.early_stopping_rounds = int(early_stopping_rounds)
        self.n_threads = int(n_threads)
        self.seed = int(seed)
        self.xgb_params: dict[str, Any] = {
            "objective": "reg:pseudohubererror",
            "huber_slope": 5.0,
            "n_estimators": 2000,
            "learning_rate": 0.03,
            "subsample": 0.8,
            "colsample_bytree": 0.8,
            "reg_lambda": 10.0,
            "tree_method": "hist",
            "verbosity": 0,
        }
        if xgb_params:
            self.xgb_params.update(xgb_params)
        self.ridge_: WeightedPooledRidge | None = None
        self.boosters_: list[Any] = []
        self.config_: dict[str, Any] = dict(self.param_grid[0])
        self.n_estimators_: int = 300
        self.shrinkage_: float = 0.5
        self.device_: str = "cuda" if self.use_gpu else "cpu"

    def _make(self, config: dict[str, Any], *, seed: int, n_estimators: int | None) -> Any:
        import xgboost as xgb  # type: ignore[import-not-found]

        params = {**self.xgb_params, **config, "random_state": seed, "device": self.device_}
        if self.device_ == "cpu":
            params["n_jobs"] = self.n_threads
        if n_estimators is not None:
            params["n_estimators"] = int(n_estimators)
        else:
            params["early_stopping_rounds"] = self.early_stopping_rounds
        return xgb.XGBRegressor(**params)

    def _fit_one(self, build: Any, *args: Any, **kwargs: Any) -> Any:
        mdl = build()
        try:
            mdl.fit(*args, verbose=False, **kwargs)
        except Exception as exc:  # pragma: no cover - needs a broken CUDA runtime
            if self.device_ != "cuda" or not _is_gpu_runtime_error(exc):
                raise
            logger.warning("XGBoost CUDA failed (%s); RidgeXGBBagHybrid falls back to CPU.", exc)
            self.device_ = "cpu"
            mdl = build()
            mdl.fit(*args, verbose=False, **kwargs)
        return mdl

    @staticmethod
    def _predict(mdl: Any, X: np.ndarray) -> np.ndarray:
        with warnings.catch_warnings():
            # Host-memory inputs on a CUDA booster trigger a harmless device-mismatch notice.
            warnings.filterwarnings("ignore", message=".*mismatched devices.*")
            return np.asarray(mdl.predict(X), dtype=float)

    def fit(self, X: pd.DataFrame, y: pd.Series | np.ndarray) -> RidgeXGBBagHybrid:
        work = (
            X.assign(**{TARGET_COL: np.asarray(y, dtype=float)})
            .sort_values("forecast_issue_time_utc", kind="mergesort")
            .reset_index(drop=True)
        )
        y_all = work[TARGET_COL].to_numpy(float)
        tr_idx, va_idx = _chronological_tail_split(
            work, val_fraction=self.val_fraction, min_rows=200
        )
        if va_idx.size > 0:
            tr, va = work.iloc[tr_idx], work.iloc[va_idx]
            ridge = WeightedPooledRidge(**self.ridge_kwargs).fit(tr, y_all[tr_idx])
            cols = ridge.kept_feature_cols_
            X_tr = tr[cols].to_numpy(dtype=np.float32)
            X_va = va[cols].to_numpy(dtype=np.float32)
            base_tr = ridge.predict_model_space(tr)
            base_va = ridge.predict_model_space(va)
            r_tr = ridge.to_model_space(y_all[tr_idx]) - base_tr
            r_va = ridge.to_model_space(y_all[va_idx]) - base_va
            w_tr = ridge.sample_weights(tr)
            y_va = y_all[va_idx]
            best = (math.inf, 0, self.shrinkage_, self.n_estimators_)
            for k, cfg in enumerate(self.param_grid):
                mdl = self._fit_one(
                    lambda cfg=cfg: self._make(cfg, seed=self.seed, n_estimators=None),
                    X_tr,
                    r_tr,
                    sample_weight=w_tr,
                    eval_set=[(X_va, r_va)],
                )
                raw_best = getattr(mdl, "best_iteration", None)
                n_best = int(raw_best) + 1 if raw_best is not None else self.n_estimators_
                resid_va = self._predict(mdl, X_va)
                for s_ in self.shrinkage_grid:
                    pred = ridge.from_model_space(base_va + s_ * resid_va)
                    mae = float(np.mean(np.abs(pred - y_va)))
                    if mae < best[0] - 1e-12:
                        best = (mae, k, s_, n_best)
            _, k_best, self.shrinkage_, self.n_estimators_ = best
            self.config_ = dict(self.param_grid[k_best])

        self.ridge_ = WeightedPooledRidge(**self.ridge_kwargs).fit(work, y_all)
        cols = self.ridge_.kept_feature_cols_
        X_all = work[cols].to_numpy(dtype=np.float32)
        r_all = self.ridge_.to_model_space(y_all) - self.ridge_.predict_model_space(work)
        w_all = self.ridge_.sample_weights(work)
        self.boosters_ = [
            self._fit_one(
                lambda b=b: self._make(
                    self.config_, seed=self.seed + b, n_estimators=self.n_estimators_
                ),
                X_all,
                r_all,
                sample_weight=w_all,
            )
            for b in range(self.n_bags)
        ]
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        if self.ridge_ is None or not self.boosters_:
            raise RuntimeError("RidgeXGBBagHybrid must be fitted before predict().")
        X_mat = X[self.ridge_.kept_feature_cols_].to_numpy(dtype=np.float32)
        resid = np.mean([self._predict(b, X_mat) for b in self.boosters_], axis=0)
        z = self.ridge_.predict_model_space(X) + self.shrinkage_ * resid
        return self.ridge_.from_model_space(z)


def fit_convex_weights(
    pred_matrix: np.ndarray, y_true: np.ndarray, shrinkage: float = 0.2
) -> np.ndarray:
    """Non-negative least-squares weights normalised to sum 1, shrunk toward equal weights."""
    preds = np.asarray(pred_matrix, dtype=float)
    y = np.asarray(y_true, dtype=float)
    k = preds.shape[1]
    uniform = np.full(k, 1.0 / k)
    valid = np.isfinite(y) & np.all(np.isfinite(preds), axis=1)
    if k == 1 or valid.sum() < max(10, k):
        return uniform
    try:
        raw, _ = nnls(preds[valid], y[valid])
    except (RuntimeError, ValueError):
        return uniform
    total = float(raw.sum())
    w = raw / total if total > 0 else uniform
    s = float(np.clip(shrinkage, 0.0, 1.0))
    return (1.0 - s) * w + s * uniform


@dataclass
class _FoldOOF:
    """Out-of-fold arrays for one CV fold of one (city, horizon)."""

    fold_id: int
    y_true: np.ndarray
    y_cams: np.ndarray | None
    target_time: np.ndarray
    val_start: pd.Timestamp
    preds: dict[str, np.ndarray] = field(default_factory=dict)


def combine_history(
    folds: Sequence[_FoldOOF],
    *,
    warmup_folds: int,
    candidates: Sequence[str],
    top_k: int,
    shrinkage: float,
) -> tuple[dict[str, list[np.ndarray]], list[dict[str, Any]]]:
    """Build ``online_select`` and ``stacked_ensemble`` predictions for eval folds.

    For eval fold ``i`` only rows of earlier folds whose ``target_time`` is strictly before
    fold ``i``'s first issue time are used, so no target observed after the forecast is
    issued can influence the weights.
    """
    out: dict[str, list[np.ndarray]] = {name: [] for name in ENSEMBLE_ARMS}
    weight_rows: list[dict[str, Any]] = []
    for i in range(warmup_folds, len(folds)):
        cur = folds[i]
        hist_y: list[np.ndarray] = []
        hist_p: dict[str, list[np.ndarray]] = {c: [] for c in candidates}
        cutoff = np.datetime64(cur.val_start.tz_convert(None))
        for prev in folds[:i]:
            known = prev.target_time < cutoff
            hist_y.append(prev.y_true[known])
            for c in candidates:
                hist_p[c].append(prev.preds[c][known])
        y_h = np.concatenate(hist_y) if hist_y else np.empty(0)
        p_h = {c: np.concatenate(v) if v else np.empty(0) for c, v in hist_p.items()}

        maes: dict[str, float] = {}
        for c in candidates:
            ok = np.isfinite(y_h) & np.isfinite(p_h[c])
            maes[c] = float(np.mean(np.abs(y_h[ok] - p_h[c][ok]))) if ok.any() else math.inf
        ranked = sorted(candidates, key=lambda c: (maes[c], c))
        best = ranked[0]
        out["online_select"].append(np.asarray(cur.preds[best], dtype=float))

        chosen = ranked[: max(1, int(top_k))]
        weights = fit_convex_weights(
            np.column_stack([p_h[c] for c in chosen]) if y_h.size else np.empty((0, len(chosen))),
            y_h,
            shrinkage=shrinkage,
        )
        blended = np.column_stack([cur.preds[c] for c in chosen]) @ weights
        out["stacked_ensemble"].append(np.clip(blended, 0.0, None))
        for c, w in zip(chosen, weights, strict=True):
            weight_rows.append({"fold_id": cur.fold_id, "candidate": c, "weight": float(w)})
    return out, weight_rows


def _score(
    y_parts: list[np.ndarray],
    p_parts: list[np.ndarray],
    cams_parts: list[np.ndarray] | None,
    aci_gamma: float,
) -> dict[str, float]:
    y = np.concatenate(y_parts)
    p = np.concatenate(p_parts)
    cams = np.concatenate(cams_parts) if cams_parts else None
    m = compute_metrics(y, p, y_cams=cams)
    aci = compute_oof_aci_coverage_90(y_parts, p_parts, alpha=0.10, gamma=aci_gamma)
    return {
        "cv_mae": float(m["mae"]),
        "cv_rmse": float(m["rmse"]),
        "peak_mae_37_5": float(m["peak_mae_37_5"]),
        "exceedance_f1_37_5": float(m["exceedance_f1_37_5"]),
        "exceedance_f1_75_1": float(_binary_f1_at(y, p, THAI_PCD_RED_LIMIT)),
        "aci_coverage_90": float(aci["aci_coverage_90"]),
        "aci_mean_width_90": float(aci["aci_mean_width_90"]),
        "n_eval_rows": int(y.size),
    }


def _new_arm_factories(
    pooled_cols: list[str],
    target_city: str,
    *,
    half_life_days: float,
    target_city_weight: float,
    include_hybrid: bool,
    lgbm_params: dict[str, Any] | None,
    include_xgb_bag: bool = False,
    use_gpu: bool = False,
    xgb_bags: int = 5,
    inner_threads: int = -1,
) -> dict[str, Any]:
    recency = {
        "half_life_days": half_life_days,
        "target_city": target_city,
        "target_city_weight": target_city_weight,
    }
    factories: dict[str, Any] = {
        "pooled_ridge_log": lambda: WeightedPooledRidge(feature_cols=pooled_cols, log_target=True),
        "pooled_ridge_recency": lambda: WeightedPooledRidge(feature_cols=pooled_cols, **recency),
        "pooled_ridge_log_recency": lambda: WeightedPooledRidge(
            feature_cols=pooled_cols, log_target=True, **recency
        ),
    }
    if include_hybrid:
        hybrid_params = {"n_jobs": inner_threads, **(lgbm_params or {})}
        factories["pooled_hybrid_log_recency"] = lambda: LogRidgeLGBMHybrid(
            {"feature_cols": pooled_cols, "log_target": True, **recency},
            lgbm_params=hybrid_params,
        )
    if include_xgb_bag:
        factories["pooled_hybrid_xgb_bag"] = lambda: RidgeXGBBagHybrid(
            {"feature_cols": pooled_cols, **recency},
            use_gpu=use_gpu,
            n_bags=xgb_bags,
            n_threads=inner_threads,
        )
    return factories


def _split_concat(arr: np.ndarray, sizes: Sequence[int]) -> list[np.ndarray]:
    bounds = np.cumsum([0, *sizes])
    return [np.asarray(arr[bounds[j] : bounds[j + 1]], dtype=float) for j in range(len(sizes))]


def evaluate_city_horizon(
    raw_df: pd.DataFrame,
    pooled_raw_df: pd.DataFrame | None,
    *,
    city_id: str,
    horizon_h: int,
    n_splits: int = 4,
    warmup_folds: int = 1,
    half_life_days: float = 21.0,
    target_city_weight: float = 3.0,
    ensemble_top_k: int = 4,
    ensemble_shrinkage: float = 0.2,
    aci_gamma: float = 0.05,
    include_hybrid: bool = True,
    lgbm_params: dict[str, Any] | None = None,
    include_xgb_bag: bool = False,
    use_gpu: bool = False,
    xgb_bags: int = 5,
    inner_threads: int = -1,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], pd.DataFrame]:
    """Score production candidates and Round-4 arms for one ``(city, horizon)``.

    Returns ``(detail_rows, weight_rows, oof_frame)``. ``oof_frame`` holds the evaluation
    folds' target times, truth and every candidate's prediction for diagnostics.
    """
    if not 0 < warmup_folds < n_splits:
        raise ValueError(f"warmup_folds must be in [1, n_splits), got {warmup_folds}/{n_splits}.")
    feat_df = select_trainable_rows(
        build_features(raw_df, horizon_h=horizon_h, include_target=True)
    )
    if feat_df.empty:
        raise ValueError(f"No trainable rows for {city_id} +{horizon_h}h.")
    feature_cols = get_feature_columns(feat_df, include_cams=True)
    has_cams = CAMS_COL in feat_df.columns and bool(feat_df[CAMS_COL].notna().all())
    folds = list(expanding_window_splits(feat_df, n_splits=n_splits, gap_hours=horizon_h))
    if len(folds) <= warmup_folds:
        raise ValueError(f"Only {len(folds)} folds for {city_id} +{horizon_h}h.")

    # 1. Production candidates, exactly as train_champion cross-validates them.
    factories = build_model_factories(feature_cols, has_cams=has_cams, lgbm_params=lgbm_params)
    prod_cv = cross_validate_models(feat_df, folds, factories, has_cams=has_cams)

    pooled_feat_df = pd.DataFrame()
    pooled_cols: list[str] = []
    if pooled_raw_df is not None and not pooled_raw_df.empty:
        pooled_feat_df, pooled_cols, _ = _build_pooled_feature_frame(
            raw_df,
            pooled_raw_df,
            city_id=city_id,
            horizon_h=horizon_h,
            target_feat_cols=feature_cols,
        )
        if not pooled_feat_df.empty:
            prod_cv.update(
                _cross_validate_pooled_candidates(
                    feat_df,
                    folds,
                    pooled_feat_df,
                    pooled_cols,
                    city_id=city_id,
                    has_cams=has_cams,
                    lgbm_params=lgbm_params,
                )
            )

    sizes = [int(len(f.val_idx)) for f in folds]
    feat_ts = pd.to_datetime(feat_df["forecast_issue_time_utc"], utc=True)
    target_ts = pd.to_datetime(feat_df["target_time_utc"], utc=True)
    fold_oof: list[_FoldOOF] = []
    for fold in folds:
        val = feat_df.iloc[fold.val_idx]
        fold_oof.append(
            _FoldOOF(
                fold_id=int(fold.fold_id),
                y_true=val[TARGET_COL].to_numpy(dtype=float),
                y_cams=val[CAMS_COL].to_numpy(dtype=float) if has_cams else None,
                target_time=target_ts.iloc[fold.val_idx].dt.tz_convert(None).to_numpy(),
                val_start=feat_ts.iloc[fold.val_idx].min(),
            )
        )
    for name, res in prod_cv.items():
        for j, part in enumerate(_split_concat(res["oof_pred"], sizes)):
            fold_oof[j].preds[PROD_CANDIDATE_PREFIX + name] = part

    # Production champion = what train_champion would ship (lowest all-fold CV MAE).
    prod_names = sorted(prod_cv, key=lambda n: float(prod_cv[n]["metrics"]["mae"]))
    prod_champ = prod_names[0]

    # 2. New pooled arms on identical, strictly causal pooled training windows.
    new_arms: list[str] = []
    if not pooled_feat_df.empty:
        pooled_ts = pd.to_datetime(pooled_feat_df["forecast_issue_time_utc"], utc=True)
        pooled_target_ts = pd.to_datetime(pooled_feat_df["target_time_utc"], utc=True)
        target_pooled = (
            pooled_feat_df.loc[pooled_feat_df["city_id"] == city_id]
            .drop_duplicates(subset=["forecast_issue_time_utc"], keep="last")
            .set_index("forecast_issue_time_utc")
        )
        arm_factories = _new_arm_factories(
            pooled_cols,
            city_id,
            half_life_days=half_life_days,
            target_city_weight=target_city_weight,
            include_hybrid=include_hybrid,
            lgbm_params=lgbm_params,
            include_xgb_bag=include_xgb_bag,
            use_gpu=use_gpu,
            xgb_bags=xgb_bags,
            inner_threads=inner_threads,
        )
        aligned = True
        fold_frames: list[tuple[pd.DataFrame, pd.DataFrame]] = []
        for fold in folds:
            train_end = feat_ts.iloc[fold.train_idx].max()
            val_ts = feat_ts.iloc[fold.val_idx]
            mask = (pooled_ts <= train_end) & (pooled_target_ts < val_ts.min())
            val_pooled = target_pooled.reindex(val_ts).reset_index()
            if not mask.any() or val_pooled[TARGET_COL].isna().any():
                aligned = False
                break
            fold_frames.append((pooled_feat_df.loc[mask], val_pooled))
        if aligned:
            for arm, factory in arm_factories.items():
                for j, (train_pooled, val_pooled) in enumerate(fold_frames):
                    mdl = factory().fit(train_pooled, train_pooled[TARGET_COL])
                    fold_oof[j].preds[arm] = np.asarray(mdl.predict(val_pooled), dtype=float)
                new_arms.append(arm)
        else:
            logger.warning(
                "%s +%dh: pooled rows misaligned; new pooled arms skipped.", city_id, horizon_h
            )

    # 3. Honest per-city combination over every candidate's out-of-fold predictions.
    candidates = [PROD_CANDIDATE_PREFIX + n for n in prod_cv] + new_arms
    ensemble_preds, weight_rows = combine_history(
        fold_oof,
        warmup_folds=warmup_folds,
        candidates=candidates,
        top_k=ensemble_top_k,
        shrinkage=ensemble_shrinkage,
    )

    eval_folds = fold_oof[warmup_folds:]
    y_parts = [f.y_true for f in eval_folds]
    cams_parts = [f.y_cams for f in eval_folds] if has_cams else None

    def arm_parts(name: str) -> list[np.ndarray]:
        return (
            ensemble_preds[name] if name in ensemble_preds else [f.preds[name] for f in eval_folds]
        )

    prod_scores = _score(
        y_parts, arm_parts(PROD_CANDIDATE_PREFIX + prod_champ), cams_parts, aci_gamma
    )
    detail_rows: list[dict[str, Any]] = []
    families = {
        **{a: "pooled_reweighted" for a in new_arms},
        **{a: "pooled_gpu" for a in GPU_ARMS},
        **{a: "ensemble" for a in ENSEMBLE_ARMS},
    }
    for arm in [*new_arms, *ENSEMBLE_ARMS]:
        scores = _score(y_parts, arm_parts(arm), cams_parts, aci_gamma)
        delta = scores["cv_mae"] - prod_scores["cv_mae"]
        detail_rows.append(
            {
                "city_id": city_id,
                "horizon_h": int(horizon_h),
                "arm_name": arm,
                "arm_family": families[arm],
                "prod_champ_name": prod_champ,
                "prod_champ_mae": prod_scores["cv_mae"],
                "prod_champ_f1_37_5": prod_scores["exceedance_f1_37_5"],
                **scores,
                "delta_vs_prod_mae": delta,
                "beats_prod_mae": bool(np.isfinite(delta) and delta < 0),
                "delta_vs_prod_f1_37_5": scores["exceedance_f1_37_5"]
                - prod_scores["exceedance_f1_37_5"],
            }
        )

    oof_frame = pd.DataFrame(
        {
            "city_id": city_id,
            "horizon_h": int(horizon_h),
            "fold_id": np.concatenate([np.full(f.y_true.size, f.fold_id) for f in eval_folds]),
            "target_time_utc": pd.to_datetime(
                np.concatenate([f.target_time for f in eval_folds]), utc=True
            ),
            "y_true": np.concatenate(y_parts),
            "prod_champion": np.concatenate(arm_parts(PROD_CANDIDATE_PREFIX + prod_champ)),
            **{arm: np.concatenate(arm_parts(arm)) for arm in [*new_arms, *ENSEMBLE_ARMS]},
        }
    )
    for row in weight_rows:
        row.update({"city_id": city_id, "horizon_h": int(horizon_h)})
    return detail_rows, weight_rows, oof_frame


def _nanmean(s: pd.Series) -> float:
    v = pd.to_numeric(s, errors="coerce").to_numpy(dtype=float)
    v = v[np.isfinite(v)]
    return float(v.mean()) if v.size else float("nan")


def _fleet_evidence(
    oof_h: pd.DataFrame,
    arm: str,
    *,
    block_len: int,
    n_boot: int,
    seed: int,
) -> tuple[int, int, float]:
    """``(folds_won, n_folds, p_value)`` of ``arm`` vs production across all cities.

    Per hour, the loss difference ``|err_prod| - |err_arm|`` is averaged over the cities
    observed at that hour, which keeps the cross-city correlation of the same haze episode
    inside one observation; the hourly series is then block-bootstrapped. A fold is won
    when the city-averaged fold-level gain is positive.
    """
    if oof_h.empty or arm not in oof_h.columns:
        return 0, 0, 1.0
    y = oof_h["y_true"].to_numpy(dtype=float)
    p_arm = oof_h[arm].to_numpy(dtype=float)
    p_prod = oof_h["prod_champion"].to_numpy(dtype=float)
    ok = np.isfinite(y) & np.isfinite(p_arm) & np.isfinite(p_prod)
    frame = pd.DataFrame(
        {
            "city_id": oof_h["city_id"].to_numpy()[ok],
            "fold_id": oof_h["fold_id"].to_numpy()[ok],
            "target_time_utc": oof_h["target_time_utc"].to_numpy()[ok],
            "diff": (np.abs(y - p_prod) - np.abs(y - p_arm))[ok],
        }
    )
    if frame.empty:
        return 0, 0, 1.0
    per_fold = frame.groupby(["fold_id", "city_id"])["diff"].mean().groupby("fold_id").mean()
    hourly = frame.groupby("target_time_utc", sort=True)["diff"].mean().to_numpy(dtype=float)
    p_val = paired_block_bootstrap_pvalue(hourly, block_len=block_len, n_boot=n_boot, seed=seed)
    return int((per_fold > 0.0).sum()), int(per_fold.size), p_val


def summarize_improvement(
    detail_df: pd.DataFrame,
    oof_df: pd.DataFrame | None,
    *,
    min_gain_mae: float = MIN_GAIN_MAE,
    alpha: float = PER_CITY_ALPHA,
    min_fold_win_frac: float = MIN_FOLD_WIN_FRAC,
    block_hours: int = BOOTSTRAP_BLOCK_HOURS,
    n_boot: int = BOOTSTRAP_REPS,
    seed: int = 0,
) -> pd.DataFrame:
    """Aggregate per-city rows and apply the fleet-wide promotion gate.

    The verdict picks the best of every ``(arm, horizon)`` on the same folds that score
    it, so ``promotion_ready`` requires evidence that survives that selection:

    * city win rate ``>= MIN_WIN_RATE`` (70%);
    * mean MAE gain over the production champions ``>= min_gain_mae`` (the same
      materiality floor as a per-city switch, not merely a negative sign);
    * the city-averaged gain is positive in at least ``min_fold_win_frac`` of the folds;
    * a paired block bootstrap of the city-averaged hourly loss difference rejects
      "no improvement" at ``alpha / n_tests``, where ``n_tests`` is the number of
      ``(arm, horizon)`` rows compared (Bonferroni);
    * Orange-alert F1@37.5 drops by no more than ``MAX_F1_DROP`` and ACI 90% coverage
      is at least ``MIN_ACI_COVERAGE``.

    ``blocked_by`` lists every gate a row failed; without ``oof_df`` nothing can pass.
    """
    if detail_df.empty:
        return pd.DataFrame(columns=list(IMPROVE_SUMMARY_COLUMNS))
    groups = list(detail_df.groupby(["horizon_h", "arm_name", "arm_family"], sort=True))
    p_threshold = float(alpha) / max(1, len(groups))
    rows: list[dict[str, Any]] = []
    for (h, arm, family), grp in groups:
        n = int(len(grp))
        n_beat = int(grp["beats_prod_mae"].astype(bool).sum())
        win = n_beat / n if n else float("nan")
        mean_delta = _nanmean(grp["delta_vs_prod_mae"])
        d_f1 = _nanmean(grp["delta_vs_prod_f1_37_5"])
        cov = _nanmean(grp["aci_coverage_90"])
        if oof_df is not None and not oof_df.empty:
            oof_h = oof_df[(oof_df["horizon_h"] == h) & oof_df["city_id"].isin(set(grp["city_id"]))]
            won, n_folds, p_val = _fleet_evidence(
                oof_h,
                str(arm),
                block_len=max(int(block_hours), 2 * int(h)),
                n_boot=n_boot,
                seed=seed,
            )
        else:
            won, n_folds, p_val = 0, 0, 1.0

        blocked: list[str] = []
        if not win >= MIN_WIN_RATE:
            blocked.append(f"win={n_beat}/{n}")
        if not (np.isfinite(mean_delta) and mean_delta <= -min_gain_mae):
            blocked.append(f"gain={-mean_delta:+.3f}<{min_gain_mae:g}")
        if n_folds == 0 or won < math.ceil(min_fold_win_frac * n_folds - 1e-9):
            blocked.append(f"folds {won}/{n_folds}")
        if not p_val < p_threshold:
            blocked.append(f"p={p_val:.3f}>={p_threshold:.4f}")
        if np.isfinite(d_f1) and d_f1 < -MAX_F1_DROP:
            blocked.append(f"dF1={d_f1:+.3f}")
        if np.isfinite(cov) and cov < MIN_ACI_COVERAGE:
            blocked.append(f"aci={cov:.3f}")

        deltas = pd.to_numeric(grp["delta_vs_prod_mae"], errors="coerce")
        rows.append(
            {
                "horizon_h": int(h),
                "arm_name": str(arm),
                "arm_family": str(family),
                "n_cities": n,
                "n_cities_beat_prod": n_beat,
                "win_rate_mae": win,
                "mean_prod_mae": _nanmean(grp["prod_champ_mae"]),
                "mean_cv_mae": _nanmean(grp["cv_mae"]),
                "mean_delta_mae": mean_delta,
                "median_delta_mae": float(deltas.median()),
                "worst_city_delta_mae": float(deltas.max()),
                "mean_f1_37_5": _nanmean(grp["exceedance_f1_37_5"]),
                "mean_delta_f1_37_5": d_f1,
                "mean_aci_cov_90": cov,
                "mean_aci_width_90": _nanmean(grp["aci_mean_width_90"]),
                "fleet_folds_won": won,
                "n_folds": n_folds,
                "fleet_p_value": p_val,
                "p_threshold": p_threshold,
                "blocked_by": "; ".join(blocked),
                "promotion_ready": not blocked,
            }
        )
    return pd.DataFrame(rows)[list(IMPROVE_SUMMARY_COLUMNS)].reset_index(drop=True)


def paired_block_bootstrap_pvalue(
    loss_diff: np.ndarray,
    *,
    block_len: int = BOOTSTRAP_BLOCK_HOURS,
    n_boot: int = BOOTSTRAP_REPS,
    seed: int = 0,
) -> float:
    """One-sided p-value for ``H0: mean(loss_diff) <= 0`` (no improvement).

    ``loss_diff`` is the time-ordered per-hour loss of production minus that of the arm,
    so a positive mean means the arm is better. Hourly forecast errors are strongly
    autocorrelated, which makes an i.i.d. test far too confident; a circular moving-block
    bootstrap of the centred differences keeps that dependence. Returns ``1.0`` when there
    is nothing to test or the observed mean gain is not positive.
    """
    d = np.asarray(loss_diff, dtype=float)
    d = d[np.isfinite(d)]
    n = int(d.size)
    if n < 2:
        return 1.0
    observed = float(d.mean())
    if observed <= 0.0:
        return 1.0
    L = int(min(max(1, block_len), n))
    n_blocks = math.ceil(n / L)
    rng = np.random.default_rng(seed)
    starts = rng.integers(0, n, size=(int(n_boot), n_blocks))
    idx = ((starts[:, :, None] + np.arange(L)) % n).reshape(int(n_boot), -1)[:, :n]
    boot_means = (d - observed)[idx].mean(axis=1)
    return float((1 + np.count_nonzero(boot_means >= observed)) / (int(n_boot) + 1))


def _arm_evidence(
    grp_oof: pd.DataFrame,
    arm: str,
    *,
    block_len: int,
    n_boot: int,
    seed: int,
) -> tuple[int, int, float]:
    """``(folds_won, n_folds, p_value)`` of ``arm`` vs production on evaluation rows."""
    df = grp_oof.sort_values("target_time_utc", kind="mergesort")
    y = df["y_true"].to_numpy(dtype=float)
    p_arm = df[arm].to_numpy(dtype=float)
    p_prod = df["prod_champion"].to_numpy(dtype=float)
    ok = np.isfinite(y) & np.isfinite(p_arm) & np.isfinite(p_prod)
    diff = np.abs(y - p_prod) - np.abs(y - p_arm)
    folds = df["fold_id"].to_numpy()
    fold_ids = sorted(pd.unique(folds[ok]))
    won = sum(1 for f in fold_ids if float(diff[ok & (folds == f)].mean()) > 0.0)
    p_val = paired_block_bootstrap_pvalue(diff[ok], block_len=block_len, n_boot=n_boot, seed=seed)
    return won, len(fold_ids), p_val


def recommend_per_city(
    detail_df: pd.DataFrame,
    oof_df: pd.DataFrame,
    *,
    min_gain_mae: float = MIN_GAIN_MAE,
    alpha: float = PER_CITY_ALPHA,
    min_fold_win_frac: float = MIN_FOLD_WIN_FRAC,
    block_hours: int = BOOTSTRAP_BLOCK_HOURS,
    n_boot: int = BOOTSTRAP_REPS,
    max_f1_drop: float = MAX_F1_DROP,
    min_aci_coverage: float = MIN_ACI_COVERAGE,
    seed: int = 0,
) -> pd.DataFrame:
    """Per ``(city, horizon)``: adopt an arm only if its gain survives the selection.

    ``best_arm`` is the naive pick (lowest evaluation MAE among all arms), reported for
    transparency. Because it was chosen as the best of ``n_arms_compared`` on the very
    folds that score it, its gain is optimistic. An arm is only *confirmed* when all of
    these hold for that city and horizon:

    * MAE gain over the production champion ``>= min_gain_mae``;
    * it beats production in at least ``min_fold_win_frac`` of the evaluation folds;
    * paired block bootstrap (blocks of ``max(block_hours, 2 * horizon)`` hours) rejects
      "no improvement" at ``alpha / n_arms_compared`` (Bonferroni over the arms compared);
    * Orange-alert F1@37.5 drops by no more than ``max_f1_drop`` and ACI 90% coverage is
      at least ``min_aci_coverage``.

    ``confirmed_arm`` is the lowest-MAE arm that passes; ``recommendation`` is that arm or
    ``keep_production``. ``best_arm_blocked_by`` lists the gates the naive pick failed.
    """
    if detail_df.empty:
        return pd.DataFrame(columns=list(RECOMMENDATION_COLUMNS))
    rows: list[dict[str, Any]] = []
    for (city, h), grp in detail_df.groupby(["city_id", "horizon_h"], sort=True):
        grp = grp.sort_values(["cv_mae", "arm_name"], kind="mergesort")
        city_oof = oof_df[(oof_df["city_id"] == city) & (oof_df["horizon_h"] == h)]
        n_arms = int(len(grp))
        p_threshold = float(alpha) / max(1, n_arms)
        block_len = max(int(block_hours), 2 * int(h))

        checked: list[dict[str, Any]] = []
        for _, arm_row in grp.iterrows():
            arm = str(arm_row["arm_name"])
            gain = -float(arm_row["delta_vs_prod_mae"])
            if arm in city_oof.columns and not city_oof.empty:
                won, n_folds, p_val = _arm_evidence(
                    city_oof, arm, block_len=block_len, n_boot=n_boot, seed=seed
                )
            else:
                won, n_folds, p_val = 0, 0, 1.0
            d_f1 = float(arm_row["delta_vs_prod_f1_37_5"])
            cov = float(arm_row["aci_coverage_90"])
            blocked: list[str] = []
            if not (np.isfinite(gain) and gain >= min_gain_mae):
                blocked.append(f"gain<{min_gain_mae:g}")
            if n_folds == 0 or won < math.ceil(min_fold_win_frac * n_folds - 1e-9):
                blocked.append(f"folds {won}/{n_folds}")
            if not p_val < p_threshold:
                blocked.append(f"p={p_val:.3f}>={p_threshold:.4f}")
            if np.isfinite(d_f1) and d_f1 < -max_f1_drop:
                blocked.append(f"dF1={d_f1:+.3f}")
            if np.isfinite(cov) and cov < min_aci_coverage:
                blocked.append(f"aci={cov:.3f}")
            checked.append(
                {
                    "arm": arm,
                    "mae": float(arm_row["cv_mae"]),
                    "gain": gain,
                    "won": won,
                    "n_folds": n_folds,
                    "p": p_val,
                    "blocked": blocked,
                }
            )

        best = checked[0]
        confirmed = next((c for c in checked if not c["blocked"]), None)
        prod_mae = float(grp["prod_champ_mae"].iloc[0])
        rows.append(
            {
                "city_id": city,
                "horizon_h": int(h),
                "prod_champ_name": grp["prod_champ_name"].iloc[0],
                "prod_champ_mae": prod_mae,
                "n_arms_compared": n_arms,
                "best_arm": best["arm"],
                "best_arm_mae": best["mae"],
                "gain_mae": best["gain"],
                "gain_pct": 100.0 * best["gain"] / prod_mae if prod_mae else float("nan"),
                "best_arm_folds_won": best["won"],
                "best_arm_p_value": best["p"],
                "best_arm_blocked_by": "; ".join(best["blocked"]),
                "p_threshold": p_threshold,
                "n_folds": best["n_folds"],
                "confirmed_arm": confirmed["arm"] if confirmed else None,
                "confirmed_gain_mae": confirmed["gain"] if confirmed else float("nan"),
                "confirmed_p_value": confirmed["p"] if confirmed else float("nan"),
                "recommendation": confirmed["arm"] if confirmed else "keep_production",
            }
        )
    return pd.DataFrame(rows, columns=list(RECOMMENDATION_COLUMNS))


def decide_verdict(
    summary_df: pd.DataFrame,
    recommendations: pd.DataFrame,
    *,
    horizons: Sequence[int],
    synthetic: bool = False,
) -> dict[str, Any]:
    """Map the study tables to one of :data:`VERDICTS`.

    * ``GO_PROMOTE``: some arm is ``promotion_ready`` on every horizon.
    * ``CONDITIONAL_GO``: some arm is ``promotion_ready`` on at least one horizon.
    * ``PER_CITY_ONLY``: no fleet-wide pass, but at least one ``(city, horizon)`` has a
      ``confirmed_arm`` (gain that survives the fold and selection-corrected tests).
    * ``NO_GO``: otherwise. Naive best-of-arms gains alone never earn ``PER_CITY_ONLY``,
      and ``promotion_ready`` (see :func:`summarize_improvement`) already carries the
      fleet-wide materiality, fold and selection-corrected bootstrap checks.
    """
    hs = [int(h) for h in horizons]
    ready_by_h: dict[str, list[str]] = {}
    for h in hs:
        rows = summary_df[(summary_df["horizon_h"] == h) & summary_df["promotion_ready"]]
        ready_by_h[str(h)] = sorted(rows["arm_name"].astype(str))
    ready_all = sorted(set.intersection(*(set(v) for v in ready_by_h.values()))) if hs else []
    recs = (
        recommendations
        if not recommendations.empty
        else pd.DataFrame(columns=list(RECOMMENDATION_COLUMNS))
    )
    adopt = recs[recs["recommendation"] != "keep_production"]
    old_gate = summary_df[
        (pd.to_numeric(summary_df["win_rate_mae"], errors="coerce") >= MIN_WIN_RATE)
        & (pd.to_numeric(summary_df["mean_delta_mae"], errors="coerce") < 0.0)
        & ~summary_df["promotion_ready"].astype(bool)
    ]
    fleet_rejected = [
        f"{r.arm_name} +{int(r.horizon_h)}h ({r.blocked_by})" for r in old_gate.itertuples()
    ]
    naive = recs[pd.to_numeric(recs["gain_mae"], errors="coerce") >= MIN_GAIN_MAE]
    unconfirmed = int(len(naive)) - int(len(adopt))

    if synthetic:
        verdict = "HOLD_SYNTHETIC_DATA"
        reason = "Synthetic fallback data; configure HF_DATASET_REPO and re-run."
    elif ready_all:
        verdict = "GO_PROMOTE"
        reason = f"Arms passing every fleet-wide gate on all horizons {hs}: {ready_all}."
    elif any(ready_by_h.values()):
        verdict = "CONDITIONAL_GO"
        reason = f"Fleet-wide gate passed on some horizons only: {ready_by_h}."
    elif not adopt.empty:
        verdict = "PER_CITY_ONLY"
        reason = (
            f"No arm passes the fleet-wide gate; {len(adopt)}/{len(recs)} (city, horizon) "
            "pairs have a gain confirmed in every fold and by a Bonferroni-corrected block "
            "bootstrap. Add only those arms as train_champion candidates."
        )
    else:
        verdict = "NO_GO"
        reason = "No arm passes the fleet-wide gate and no per-city gain survives the checks"
        if fleet_rejected:
            reason += (
                f"; {len(fleet_rejected)} arm/horizon(s) met the bare win-rate rule but were "
                f"rejected: {', '.join(fleet_rejected)}"
            )
        if unconfirmed > 0:
            reason += (
                f"; {unconfirmed} naive per-city best-of-arm gains >= {MIN_GAIN_MAE:g} ug/m^3 "
                "were rejected as selection noise"
            )
        reason += "."
    return {
        "verdict": verdict,
        "reason": reason,
        "promotion_ready_by_horizon": ready_by_h,
        "recommended_arms_all_horizons": ready_all,
        "n_pairs": int(len(recs)),
        "n_naive_gains": int(len(naive)),
        "n_confirmed": int(len(adopt)),
        "fleet_rejected": fleet_rejected,
        "per_city_adopt": adopt.reset_index(drop=True),
    }


@dataclass
class ImprovementResult:
    """All tables produced by :func:`run_improvement_study`."""

    detail: pd.DataFrame
    summary: pd.DataFrame
    weights: pd.DataFrame
    recommendations: pd.DataFrame
    oof: pd.DataFrame
    skipped: list[str]
    compute: dict[str, Any] = field(default_factory=dict)


def _evaluate_task(
    processed_dir: str,
    city: str,
    horizon_h: int,
    pooled_input: pd.DataFrame | None,
    kwargs: dict[str, Any],
) -> tuple[str, int, Any]:
    """Worker for one ``(city, horizon)``; returns the result or the ``ValueError`` text."""
    raw_df = load_city_dataset(Path(processed_dir), city)
    try:
        return (
            city,
            horizon_h,
            evaluate_city_horizon(
                raw_df, pooled_input, city_id=city, horizon_h=horizon_h, **kwargs
            ),
        )
    except ValueError as exc:
        return city, horizon_h, str(exc)


def resolve_compute(n_jobs: int | None = -1, use_gpu: bool | None = None) -> dict[str, Any]:
    """Resolve worker count and GPU use for :func:`run_improvement_study`.

    ``n_jobs=-1`` (or ``None``) uses every CPU core; ``use_gpu=None`` enables CUDA when
    :func:`gpu_models.detect_gpu` finds a GPU and ``xgboost`` is importable.
    """
    gpu = detect_gpu()
    cores = int(os.cpu_count() or 1)
    workers = cores if n_jobs in (None, -1) else max(1, int(n_jobs))
    try:
        import xgboost  # type: ignore[import-not-found]  # noqa: F401

        has_xgb = True
    except ImportError:
        has_xgb = False
    gpu_ok = bool(gpu.get("has_cuda")) and has_xgb
    return {
        "n_jobs": workers,
        "cpu_count": cores,
        "use_gpu": gpu_ok if use_gpu is None else bool(use_gpu) and has_xgb,
        "has_xgboost": has_xgb,
        "gpu_name": gpu.get("device_name"),
    }


def run_improvement_study(
    processed_dir: str | Path,
    cities: Sequence[str] | None = None,
    horizons: Sequence[int] = (6, 24),
    *,
    n_splits: int = 4,
    warmup_folds: int = 1,
    half_life_days: float = 21.0,
    target_city_weight: float = 3.0,
    ensemble_top_k: int = 4,
    ensemble_shrinkage: float = 0.2,
    aci_gamma: float = 0.05,
    include_hybrid: bool = True,
    include_xgb_bag: bool = True,
    xgb_bags: int = 5,
    use_gpu: bool | None = None,
    n_jobs: int | None = 1,
    lgbm_params: dict[str, Any] | None = None,
    min_target_hours: int = 24 * 21,
    min_gain_mae: float = MIN_GAIN_MAE,
    per_city_alpha: float = PER_CITY_ALPHA,
    bootstrap_reps: int = BOOTSTRAP_REPS,
    paths: WorkspacePaths | None = None,
    experiment_group: str = "round4_improve",
) -> ImprovementResult:
    """Run the Round-4 improvement study over every available city and horizon.

    ``(city, horizon)`` pairs are independent, so with ``n_jobs > 1`` (``-1`` = all cores)
    they run in separate processes; each pair is seeded, so results match a serial run up
    to floating-point noise. ``include_xgb_bag`` adds the ``pooled_hybrid_xgb_bag`` arm
    (needs ``xgboost``), trained on CUDA when ``use_gpu`` resolves to True (``None`` =
    auto-detect) and on CPU otherwise.

    With ``paths`` set, writes ``improve_detail.csv``, ``improve_summary.csv``,
    ``improve_weights.csv``, ``improve_recommendations.csv`` and ``improve_oof.parquet``
    to ``paths.results_dir`` and mirrors them to Google Drive.
    """
    processed = Path(processed_dir)
    compute = resolve_compute(n_jobs, use_gpu)
    if include_xgb_bag and not compute["has_xgboost"]:
        logger.warning("xgboost is not installed; pooled_hybrid_xgb_bag is skipped.")
        include_xgb_bag = False
    pooled_raw = build_multicity_pooled_dataset(
        processed, cities=cities, add_city_onehot=False, add_regional_features=False
    )
    city_list = sorted(pooled_raw["city_id"].astype(str).str.lower().unique())
    pooled_input = pooled_raw if len(city_list) >= 2 else None

    skipped: list[str] = []
    tasks: list[tuple[str, int]] = []
    for city in city_list:
        raw_df = load_city_dataset(processed, city)
        n_target = (
            int(pd.to_numeric(raw_df["pm2_5"], errors="coerce").notna().sum())
            if "pm2_5" in raw_df
            else 0
        )
        if n_target < min_target_hours:
            skipped.append(f"{city}: {n_target} target hours < {min_target_hours}")
            continue
        tasks.extend((city, int(h)) for h in horizons)

    workers = max(1, min(int(compute["n_jobs"]), len(tasks)))
    kwargs: dict[str, Any] = {
        "n_splits": n_splits,
        "warmup_folds": warmup_folds,
        "half_life_days": half_life_days,
        "target_city_weight": target_city_weight,
        "ensemble_top_k": ensemble_top_k,
        "ensemble_shrinkage": ensemble_shrinkage,
        "aci_gamma": aci_gamma,
        "include_hybrid": include_hybrid,
        "lgbm_params": lgbm_params,
        "include_xgb_bag": include_xgb_bag,
        "use_gpu": bool(compute["use_gpu"]),
        "xgb_bags": xgb_bags,
        # Split the cores between workers so nested LightGBM / XGBoost threads don't fight.
        "inner_threads": -1 if workers == 1 else max(1, int(compute["cpu_count"]) // workers),
    }
    if workers == 1:
        outputs = [
            _evaluate_task(str(processed), city, h, pooled_input, kwargs) for city, h in tasks
        ]
    else:
        outputs = Parallel(n_jobs=workers, backend="loky")(
            delayed(_evaluate_task)(str(processed), city, h, pooled_input, kwargs)
            for city, h in tasks
        )

    detail_rows: list[dict[str, Any]] = []
    weight_rows: list[dict[str, Any]] = []
    oof_parts: list[pd.DataFrame] = []
    for city, h, out in outputs:
        if isinstance(out, str):
            skipped.append(f"{city} +{h}h: {out}")
            logger.warning("Skipping %s +%sh: %s", city, h, out)
            continue
        rows, w_rows, oof = out
        for row in rows:
            row["experiment_group"] = experiment_group
        detail_rows.extend(rows)
        weight_rows.extend(w_rows)
        oof_parts.append(oof)

    detail = (
        pd.DataFrame(detail_rows, columns=list(IMPROVE_DETAIL_COLUMNS))
        .sort_values(["horizon_h", "city_id", "arm_name"], kind="mergesort")
        .reset_index(drop=True)
    )
    weights = pd.DataFrame(weight_rows, columns=list(WEIGHT_COLUMNS))
    oof = pd.concat(oof_parts, ignore_index=True) if oof_parts else pd.DataFrame()
    summary = summarize_improvement(
        detail, oof, min_gain_mae=min_gain_mae, alpha=per_city_alpha, n_boot=bootstrap_reps
    )
    recs = recommend_per_city(
        detail, oof, min_gain_mae=min_gain_mae, alpha=per_city_alpha, n_boot=bootstrap_reps
    )

    if paths is not None:
        paths.results_dir.mkdir(parents=True, exist_ok=True)
        detail.to_csv(paths.results_dir / "improve_detail.csv", index=False)
        summary.to_csv(paths.results_dir / "improve_summary.csv", index=False)
        weights.to_csv(paths.results_dir / "improve_weights.csv", index=False)
        recs.to_csv(paths.results_dir / "improve_recommendations.csv", index=False)
        if not oof.empty:
            oof.to_parquet(paths.results_dir / "improve_oof.parquet", index=False)
        sync_results_to_drive(paths)

    compute_used = {
        **compute,
        "n_jobs": workers,
        "inner_threads": kwargs["inner_threads"],
        "xgb_bag_arm": include_xgb_bag,
    }
    return ImprovementResult(detail, summary, weights, recs, oof, skipped, compute_used)


__all__ = [
    "ENSEMBLE_ARMS",
    "GPU_ARMS",
    "IMPROVE_DETAIL_COLUMNS",
    "IMPROVE_SUMMARY_COLUMNS",
    "NEW_POOLED_ARMS",
    "RECOMMENDATION_COLUMNS",
    "VERDICTS",
    "ImprovementResult",
    "LogRidgeLGBMHybrid",
    "RidgeXGBBagHybrid",
    "WeightedPooledRidge",
    "combine_history",
    "decide_verdict",
    "evaluate_city_horizon",
    "fit_convex_weights",
    "is_level_column",
    "paired_block_bootstrap_pvalue",
    "recency_weights",
    "recommend_per_city",
    "resolve_compute",
    "run_improvement_study",
    "summarize_improvement",
]
