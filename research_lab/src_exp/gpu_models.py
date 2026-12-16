"""GPU-accelerated experimental forecasters and multi-city pooled evaluation.

Provides optional GPU-backed model wrappers (XGBoost CUDA, CatBoost GPU, and a
PyTorch Residual MLP) plus strictly causal multi-city pooled expanding-window CV
that integrates directly with ``eval_harness.run_benchmark`` and ``pm25_ops``.
"""

from __future__ import annotations

import importlib.util
import logging
import os
import re
import subprocess
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler

from pm25_ops.features.pipeline import (
    CAMS_COL,
    TARGET_COL,
    build_features,
    get_feature_columns,
)
from pm25_ops.modeling.baselines import RidgeBaseline, compute_metrics
from pm25_ops.modeling.train import (
    LightGBMForecaster,
    build_model_factories,
    expanding_window_splits,
)

from .drive_sync import WorkspacePaths, sync_results_to_drive
from .eval_harness import (
    _NON_FEATURE_COLUMNS,
    _NON_FEATURE_PREFIXES,
    LEADERBOARD_COLUMNS,
    THAI_PCD_RED_LIMIT,
    ExperimentSpec,
    _binary_f1_at,
    _compute_oof_conformal_coverage_90,
    _detect_added_feature_cols,
    _evaluate_candidate_on_folds,
    _prepare_estimator,
    _trainable_row_mask,
    load_city_dataset,
)

logger = logging.getLogger(__name__)

_CUDA_VERSION_RE = re.compile(r"CUDA Version:\s*([0-9]+(?:\.[0-9]+)*)")
_SUPPORTED_MODES: frozenset[str] = frozenset({"direct", "cams_residual", "persistence_delta"})
_HYBRID_BACKENDS: frozenset[str] = frozenset({"xgboost", "catboost", "lightgbm"})
_NORTH_BASIN_CITIES: frozenset[str] = frozenset({"chiang_mai", "chiang_rai", "nan"})
REGIONAL_FEATURE_COLUMNS: tuple[str, ...] = (
    "regional_pm25_mean_t",
    "regional_pm25_max_t",
    "pm25_diff_vs_regional_t",
    "north_basin_pm25_t",
    "north_basin_pm25_lag6",
    "regional_pm25_change_6h",
)
_REGIONAL_FEATURE_SET: frozenset[str] = frozenset(REGIONAL_FEATURE_COLUMNS)


def detect_gpu() -> dict[str, Any]:
    """Inspect CUDA GPU availability and host CPU count without ever raising.

    Checks ``torch.cuda`` first (guarded against ``ImportError`` or runtime errors),
    then falls back to ``nvidia-smi``.
    """
    cpu_count = int(os.cpu_count() or 1)
    default_info: dict[str, Any] = {
        "has_cuda": False,
        "device_name": None,
        "vram_gb": None,
        "cuda_version": None,
        "cpu_count": cpu_count,
    }

    # 1. Preferred path: PyTorch CUDA runtime inspection
    try:
        import torch  # type: ignore[import-not-found]

        if torch.cuda.is_available():
            device_name = str(torch.cuda.get_device_name(0))
            props = torch.cuda.get_device_properties(0)
            vram_gb = round(float(props.total_memory) / (1024.0**3), 2)
            raw_cuda = getattr(getattr(torch, "version", None), "cuda", None)
            cuda_version = str(raw_cuda) if raw_cuda else None
            return {
                "has_cuda": True,
                "device_name": device_name,
                "vram_gb": vram_gb,
                "cuda_version": cuda_version,
                "cpu_count": cpu_count,
            }
    except Exception:
        pass

    # 2. Fallback path: nvidia-smi CLI probe
    try:
        query_proc = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=name,memory.total",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        if query_proc.returncode == 0 and query_proc.stdout.strip():
            first_line = query_proc.stdout.strip().splitlines()[0]
            parts = [p.strip() for p in first_line.split(",")]
            device_name = parts[0] if parts and parts[0] else None
            vram_gb: float | None = None
            if len(parts) >= 2:
                try:
                    vram_gb = round(float(parts[1]) / 1024.0, 2)
                except ValueError:
                    vram_gb = None

            cuda_version: str | None = None
            try:
                header_proc = subprocess.run(
                    ["nvidia-smi"],
                    capture_output=True,
                    text=True,
                    timeout=5,
                    check=False,
                )
                if header_proc.returncode == 0 and header_proc.stdout:
                    match = _CUDA_VERSION_RE.search(header_proc.stdout)
                    if match:
                        cuda_version = match.group(1)
            except Exception:
                cuda_version = None

            return {
                "has_cuda": True,
                "device_name": device_name,
                "vram_gb": vram_gb,
                "cuda_version": cuda_version,
                "cpu_count": cpu_count,
            }
    except Exception:
        pass

    return default_info


def _resolve_feature_columns(X: pd.DataFrame) -> list[str]:
    """Select numeric feature columns for standalone ``.fit()`` calls."""
    cols = get_feature_columns(X, include_cams=True)
    if cols:
        for col in X.columns:
            if col in cols or col in _NON_FEATURE_COLUMNS:
                continue
            if (
                col.startswith("exp_")
                or col.startswith("city_is_")
                or col in _REGIONAL_FEATURE_SET
            ) and pd.api.types.is_numeric_dtype(X[col]):
                cols.append(col)
        return cols

    fallback: list[str] = []
    for col in X.columns:
        if col in _NON_FEATURE_COLUMNS:
            continue
        if any(col.startswith(pref) for pref in _NON_FEATURE_PREFIXES):
            continue
        if pd.api.types.is_numeric_dtype(X[col]):
            fallback.append(col)
    if not fallback:
        raise ValueError("No numeric feature columns found in input DataFrame.")
    return fallback


def _is_gpu_runtime_error(exc: Exception) -> bool:
    msg = str(exc).lower()
    return any(tok in msg for tok in ("cuda", "gpu", "device", "driver", "cublas", "cudnn"))


def _has_valid_persistence_anchor(X: pd.DataFrame) -> bool:
    if "pm2_5_current" not in X.columns:
        return False
    vals = pd.to_numeric(X["pm2_5_current"], errors="coerce").to_numpy(dtype=float)
    return bool(np.any(np.isfinite(vals)))


def _resolve_effective_mode(X: pd.DataFrame, mode: str) -> str:
    if mode == "persistence_delta" and not _has_valid_persistence_anchor(X):
        return "direct"
    return mode


def _compute_target_array(
    X: pd.DataFrame,
    y: pd.Series | np.ndarray,
    mode: str,
) -> np.ndarray:
    y_arr = np.asarray(y, dtype=float)
    if mode == "cams_residual":
        if CAMS_COL not in X.columns:
            raise KeyError(f"CAMS residual mode requires '{CAMS_COL}' column.")
        return y_arr - X[CAMS_COL].to_numpy(dtype=float)
    if mode == "persistence_delta":
        if not _has_valid_persistence_anchor(X):
            return y_arr
        anchor = pd.to_numeric(X["pm2_5_current"], errors="coerce").to_numpy(dtype=float)
        return y_arr - anchor
    return y_arr


def _reconstruct_predictions(
    X: pd.DataFrame,
    raw_pred: np.ndarray,
    mode: str,
) -> np.ndarray:
    preds = np.asarray(raw_pred, dtype=float).reshape(-1)
    if mode == "cams_residual":
        if CAMS_COL not in X.columns:
            raise KeyError(f"CAMS residual mode requires '{CAMS_COL}' column.")
        preds = X[CAMS_COL].to_numpy(dtype=float) + preds
    elif mode == "persistence_delta":
        if _has_valid_persistence_anchor(X):
            anchor = pd.to_numeric(X["pm2_5_current"], errors="coerce").to_numpy(dtype=float)
            preds = anchor + preds
    return np.clip(preds, 0.0, None)


def _chronological_tail_split(
    X: pd.DataFrame,
    val_fraction: float = 0.15,
    min_rows: int = 60,
) -> tuple[np.ndarray, np.ndarray]:
    """Return strictly chronological ``(train_idx, val_idx)`` without shuffling.

    Returns ``(all_idx, empty_idx)`` when ``len(X) < min_rows`` or ``val_fraction``
    is outside ``(0, 0.5)``. When a timestamp column is present and monotonically
    non-decreasing (e.g., pooled multi-city frames), aligns the split boundary so
    identical timestamps never straddle train and validation.
    """
    n = len(X)
    all_idx = np.arange(n, dtype=int)
    if n < min_rows or val_fraction <= 0.0 or val_fraction >= 0.5:
        return all_idx, np.empty(0, dtype=int)

    split_pos = max(1, min(n - 1, int(n * (1.0 - val_fraction))))

    ts_col = (
        "forecast_issue_time_utc"
        if "forecast_issue_time_utc" in X.columns
        else ("timestamp_utc" if "timestamp_utc" in X.columns else None)
    )
    if ts_col is not None:
        ts_vals = pd.to_datetime(X[ts_col], utc=True).to_numpy()
        if np.all(ts_vals[:-1] <= ts_vals[1:]) and ts_vals[split_pos - 1] == ts_vals[split_pos]:
            boundary_ts = ts_vals[split_pos]
            left = int(np.searchsorted(ts_vals, boundary_ts, side="left"))
            right = int(np.searchsorted(ts_vals, boundary_ts, side="right"))
            if left >= 10 and (n - left) >= 5:
                split_pos = left
            elif right >= 10 and (n - right) >= 5:
                split_pos = right
            else:
                return all_idx, np.empty(0, dtype=int)

    if split_pos < 10 or (n - split_pos) < 5:
        return all_idx, np.empty(0, dtype=int)
    return np.arange(0, split_pos, dtype=int), np.arange(split_pos, n, dtype=int)


class XGBoostForecaster:
    """XGBoost regressor supporting ``direct``, ``cams_residual``, and ``persistence_delta`` modes."""

    def __init__(
        self,
        mode: str = "direct",
        params: dict[str, Any] | None = None,
        use_gpu: bool | None = None,
        feature_cols: list[str] | None = None,
        val_fraction: float = 0.15,
        early_stopping_rounds: int | None = 30,
    ) -> None:
        if mode not in _SUPPORTED_MODES:
            raise ValueError(
                f"mode must be one of {sorted(_SUPPORTED_MODES)}, got {mode!r}"
            )
        self.mode = mode
        self._effective_mode = mode
        self.use_gpu = bool(detect_gpu()["has_cuda"]) if use_gpu is None else bool(use_gpu)
        self.device = "cuda" if self.use_gpu else "cpu"
        self.name = f"xgb_{mode}"
        self.feature_cols = list(feature_cols) if feature_cols is not None else None
        self.val_fraction = float(val_fraction)

        self.params: dict[str, Any] = {
            "objective": "reg:pseudohubererror",
            "huber_slope": 5.0,
            "n_estimators": 600,
            "learning_rate": 0.03,
            "max_depth": 4,
            "min_child_weight": 20,
            "reg_alpha": 1.0,
            "reg_lambda": 10.0,
            "subsample": 0.8,
            "colsample_bytree": 0.8,
            "tree_method": "hist",
            "device": self.device,
            "random_state": 42,
            "verbosity": 0,
        }
        if early_stopping_rounds is not None:
            self.params["early_stopping_rounds"] = int(early_stopping_rounds)
        if not self.use_gpu:
            self.params["n_jobs"] = -1
        if params:
            self.params.update(params)

        es_val = self.params.get("early_stopping_rounds")
        self.early_stopping_rounds: int | None = int(es_val) if es_val is not None else None
        self.model: Any = None

    def fit(self, X: pd.DataFrame, y: pd.Series | np.ndarray) -> XGBoostForecaster:
        try:
            import xgboost as xgb  # type: ignore[import-not-found]
        except ImportError as exc:
            raise ImportError(
                "xgboost is required for XGBoostForecaster. Install via `pip install xgboost`."
            ) from exc

        if self.feature_cols is None:
            self.feature_cols = _resolve_feature_columns(X)

        self._effective_mode = _resolve_effective_mode(X, self.mode)
        target = _compute_target_array(X, y, self._effective_mode)
        valid_mask = np.isfinite(target)
        if not np.any(valid_mask):
            raise ValueError("No finite target values available to fit XGBoostForecaster.")

        X_valid = X.iloc[valid_mask]
        X_mat = X_valid[self.feature_cols].astype(float)
        target_valid = target[valid_mask]

        tr_idx, va_idx = _chronological_tail_split(
            X_valid, val_fraction=self.val_fraction, min_rows=60
        )
        es_rounds = self.params.get("early_stopping_rounds")
        use_es = bool(va_idx.size > 0 and es_rounds is not None and int(es_rounds) > 0)

        fit_params = dict(self.params)
        if use_es:
            fit_params["early_stopping_rounds"] = int(es_rounds)
            X_tr, y_tr = X_mat.iloc[tr_idx], target_valid[tr_idx]
            X_va, y_va = X_mat.iloc[va_idx], target_valid[va_idx]
        else:
            fit_params.pop("early_stopping_rounds", None)
            X_tr, y_tr = X_mat, target_valid
            X_va, y_va = None, None

        def _train_once(cfg: dict[str, Any]) -> Any:
            mdl = xgb.XGBRegressor(**cfg)
            if use_es and X_va is not None and y_va is not None:
                mdl.fit(X_tr, y_tr, eval_set=[(X_va, y_va)], verbose=False)
            else:
                mdl.fit(X_tr, y_tr)
            return mdl

        try:
            self.model = _train_once(fit_params)
        except Exception as exc:
            if fit_params.get("device") == "cuda" and _is_gpu_runtime_error(exc):
                logger.warning(
                    "XGBoost CUDA training failed (%s); falling back to CPU (n_jobs=-1).",
                    exc,
                )
                self.use_gpu = False
                self.device = "cpu"
                fit_params["device"] = "cpu"
                fit_params["n_jobs"] = -1
                self.params.update({"device": "cpu", "n_jobs": -1})
                self.model = _train_once(fit_params)
            else:
                raise
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        if self.model is None or self.feature_cols is None:
            raise RuntimeError("XGBoostForecaster must be fitted before calling predict().")
        X_mat = X[self.feature_cols].astype(float)
        raw_pred = np.asarray(self.model.predict(X_mat), dtype=float)
        return _reconstruct_predictions(X, raw_pred, self._effective_mode)


class CatBoostForecaster:
    """CatBoost regressor supporting ``direct``, ``cams_residual``, and ``persistence_delta`` modes."""

    def __init__(
        self,
        mode: str = "direct",
        params: dict[str, Any] | None = None,
        use_gpu: bool | None = None,
        feature_cols: list[str] | None = None,
        val_fraction: float = 0.15,
        early_stopping_rounds: int | None = 40,
    ) -> None:
        if mode not in _SUPPORTED_MODES:
            raise ValueError(
                f"mode must be one of {sorted(_SUPPORTED_MODES)}, got {mode!r}"
            )
        self.mode = mode
        self._effective_mode = mode
        self.use_gpu = bool(detect_gpu()["has_cuda"]) if use_gpu is None else bool(use_gpu)
        self.task_type = "GPU" if self.use_gpu else "CPU"
        self.name = f"catboost_{mode}"
        self.feature_cols = list(feature_cols) if feature_cols is not None else None
        self.val_fraction = float(val_fraction)

        self.params: dict[str, Any] = {
            "loss_function": "Huber:delta=5.0",
            "iterations": 800,
            "learning_rate": 0.03,
            "depth": 4,
            "l2_leaf_reg": 15.0,
            "random_seed": 42,
            "task_type": self.task_type,
            "verbose": 0,
            "allow_writing_files": False,
        }
        if early_stopping_rounds is not None:
            self.params["early_stopping_rounds"] = int(early_stopping_rounds)
        if not self.use_gpu:
            self.params["thread_count"] = -1
        if params:
            self.params.update(params)

        es_val = self.params.get("early_stopping_rounds")
        self.early_stopping_rounds: int | None = int(es_val) if es_val is not None else None
        self.model: Any = None

    def fit(self, X: pd.DataFrame, y: pd.Series | np.ndarray) -> CatBoostForecaster:
        try:
            from catboost import CatBoostRegressor  # type: ignore[import-not-found]
        except ImportError as exc:
            raise ImportError(
                "catboost is required for CatBoostForecaster. Install via `pip install catboost`."
            ) from exc

        if self.feature_cols is None:
            self.feature_cols = _resolve_feature_columns(X)

        self._effective_mode = _resolve_effective_mode(X, self.mode)
        target = _compute_target_array(X, y, self._effective_mode)
        valid_mask = np.isfinite(target)
        if not np.any(valid_mask):
            raise ValueError("No finite target values available to fit CatBoostForecaster.")

        X_valid = X.iloc[valid_mask]
        X_mat = X_valid[self.feature_cols].astype(float)
        target_valid = target[valid_mask]

        tr_idx, va_idx = _chronological_tail_split(
            X_valid, val_fraction=self.val_fraction, min_rows=60
        )
        es_rounds = self.params.get("early_stopping_rounds")
        use_es = bool(va_idx.size > 0 and es_rounds is not None and int(es_rounds) > 0)

        fit_params = dict(self.params)
        if use_es:
            fit_params["early_stopping_rounds"] = int(es_rounds)
            X_tr, y_tr = X_mat.iloc[tr_idx], target_valid[tr_idx]
            X_va, y_va = X_mat.iloc[va_idx], target_valid[va_idx]
        else:
            fit_params.pop("early_stopping_rounds", None)
            X_tr, y_tr = X_mat, target_valid
            X_va, y_va = None, None

        def _train_once(cfg: dict[str, Any]) -> Any:
            mdl = CatBoostRegressor(**cfg)
            if use_es and X_va is not None and y_va is not None:
                mdl.fit(X_tr, y_tr, eval_set=(X_va, y_va), use_best_model=True)
            else:
                mdl.fit(X_tr, y_tr)
            return mdl

        try:
            self.model = _train_once(fit_params)
        except Exception as exc:
            if str(fit_params.get("task_type", "")).upper() == "GPU" and _is_gpu_runtime_error(exc):
                logger.warning(
                    "CatBoost GPU training failed (%s); falling back to CPU.",
                    exc,
                )
                self.use_gpu = False
                self.task_type = "CPU"
                fit_params["task_type"] = "CPU"
                fit_params["thread_count"] = -1
                self.params.update({"task_type": "CPU", "thread_count": -1})
                self.model = _train_once(fit_params)
            else:
                raise
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        if self.model is None or self.feature_cols is None:
            raise RuntimeError("CatBoostForecaster must be fitted before calling predict().")
        X_mat = X[self.feature_cols].astype(float)
        raw_pred = np.asarray(self.model.predict(X_mat), dtype=float)
        return _reconstruct_predictions(X, raw_pred, self._effective_mode)


class PyTorchTimeSeriesForecaster:
    """Residual MLP time-series regressor in PyTorch with leak-free chronological early stopping."""

    def __init__(
        self,
        mode: str = "direct",
        hidden_dim: int = 64,
        epochs: int = 60,
        batch_size: int = 256,
        lr: float = 1e-3,
        dropout: float = 0.2,
        weight_decay: float = 1e-2,
        val_fraction: float = 0.15,
        patience: int = 8,
        use_gpu: bool | None = None,
        random_state: int = 42,
        feature_cols: list[str] | None = None,
    ) -> None:
        if mode not in _SUPPORTED_MODES:
            raise ValueError(
                f"mode must be one of {sorted(_SUPPORTED_MODES)}, got {mode!r}"
            )
        if hidden_dim < 1:
            raise ValueError(f"hidden_dim must be >= 1, got {hidden_dim}")
        if epochs < 1:
            raise ValueError(f"epochs must be >= 1, got {epochs}")
        if batch_size < 1:
            raise ValueError(f"batch_size must be >= 1, got {batch_size}")
        if patience < 1:
            raise ValueError(f"patience must be >= 1, got {patience}")

        self.mode = mode
        self._effective_mode = mode
        self.hidden_dim = int(hidden_dim)
        self.epochs = int(epochs)
        self.batch_size = int(batch_size)
        self.lr = float(lr)
        self.dropout = float(dropout)
        self.weight_decay = float(weight_decay)
        self.val_fraction = float(val_fraction)
        self.patience = int(patience)
        self.use_gpu = bool(detect_gpu()["has_cuda"]) if use_gpu is None else bool(use_gpu)
        self.device_str = "cuda" if self.use_gpu else "cpu"
        self.random_state = int(random_state)
        self.name = f"pytorch_resmlp_{mode}"
        self.feature_cols = list(feature_cols) if feature_cols is not None else None

        self._imputer: SimpleImputer | None = None
        self._scaler: StandardScaler | None = None
        self.model: Any = None
        self._device: Any = None
        self.best_epoch_: int | None = None

    @staticmethod
    def _build_resmlp(in_features: int, hidden_dim: int, dropout: float) -> Any:
        import torch  # type: ignore[import-not-found]
        import torch.nn as nn  # type: ignore[import-not-found]

        class _ResidualBlock(nn.Module):
            def __init__(self, dim: int, p: float) -> None:
                super().__init__()
                self.block = nn.Sequential(
                    nn.Linear(dim, dim),
                    nn.LayerNorm(dim),
                    nn.GELU(),
                    nn.Dropout(p),
                )

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                return x + self.block(x)

        class _ResidualMLP(nn.Module):
            def __init__(self, in_dim: int, h_dim: int, p: float) -> None:
                super().__init__()
                self.input_proj = nn.Sequential(
                    nn.Linear(in_dim, h_dim),
                    nn.LayerNorm(h_dim),
                    nn.GELU(),
                    nn.Dropout(p),
                )
                self.res1 = _ResidualBlock(h_dim, p)
                self.res2 = _ResidualBlock(h_dim, p)
                self.head = nn.Linear(h_dim, 1)

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                h = self.input_proj(x)
                h = self.res1(h)
                h = self.res2(h)
                return self.head(h).squeeze(-1)

        return _ResidualMLP(in_features, hidden_dim, dropout)

    def _clean_feature_matrix(self, X: pd.DataFrame) -> np.ndarray:
        assert self.feature_cols is not None
        arr = X[self.feature_cols].to_numpy(dtype=np.float64, copy=True)
        arr[~np.isfinite(arr)] = np.nan
        return arr

    def fit(self, X: pd.DataFrame, y: pd.Series | np.ndarray) -> PyTorchTimeSeriesForecaster:
        try:
            import torch  # type: ignore[import-not-found]
            import torch.nn as nn  # type: ignore[import-not-found]
            from torch.utils.data import DataLoader, TensorDataset  # type: ignore[import-not-found]
        except ImportError as exc:
            raise ImportError(
                "PyTorch (torch) is required for PyTorchTimeSeriesForecaster. "
                "Install PyTorch or run on a Google Colab GPU runtime where torch is preinstalled."
            ) from exc

        if self.feature_cols is None:
            self.feature_cols = _resolve_feature_columns(X)

        self._effective_mode = _resolve_effective_mode(X, self.mode)
        target = _compute_target_array(X, y, self._effective_mode)
        valid_mask = np.isfinite(target)
        if not np.any(valid_mask):
            raise ValueError("No finite target values available to fit PyTorchTimeSeriesForecaster.")

        X_valid = X.iloc[valid_mask]
        raw_X = self._clean_feature_matrix(X_valid)
        target_valid = target[valid_mask]

        tr_idx, va_idx = _chronological_tail_split(
            X_valid, val_fraction=self.val_fraction, min_rows=60
        )
        has_val = va_idx.size > 0

        # Fit median imputer + standard scaler strictly on inner-train slice (zero leakage)
        self._imputer = SimpleImputer(strategy="median", keep_empty_features=True)
        self._scaler = StandardScaler()
        X_tr_imp = self._imputer.fit_transform(raw_X[tr_idx])
        X_tr_scaled = self._scaler.fit_transform(X_tr_imp)
        X_tr_scaled = np.nan_to_num(X_tr_scaled, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
        y_tr_vec = target_valid[tr_idx].astype(np.float32)

        X_va_scaled: np.ndarray | None = None
        y_va_vec: np.ndarray | None = None
        if has_val:
            X_va_imp = self._imputer.transform(raw_X[va_idx])
            X_va_scaled = self._scaler.transform(X_va_imp)
            X_va_scaled = np.nan_to_num(X_va_scaled, nan=0.0, posinf=0.0, neginf=0.0).astype(
                np.float32
            )
            y_va_vec = target_valid[va_idx].astype(np.float32)

        torch.manual_seed(self.random_state)
        use_cuda = bool(self.use_gpu and torch.cuda.is_available())
        if use_cuda:
            torch.cuda.manual_seed_all(self.random_state)
        self.device_str = "cuda" if use_cuda else "cpu"
        self._device = torch.device(self.device_str)

        model = self._build_resmlp(
            in_features=X_tr_scaled.shape[1],
            hidden_dim=self.hidden_dim,
            dropout=self.dropout,
        ).to(self._device)

        dataset = TensorDataset(
            torch.from_numpy(X_tr_scaled),
            torch.from_numpy(y_tr_vec),
        )
        eff_batch = max(1, min(self.batch_size, len(dataset)))
        generator = torch.Generator()
        generator.manual_seed(self.random_state)
        loader = DataLoader(dataset, batch_size=eff_batch, shuffle=True, generator=generator)

        criterion = nn.SmoothL1Loss(beta=5.0)
        optimizer = torch.optim.AdamW(
            model.parameters(), lr=self.lr, weight_decay=self.weight_decay
        )
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=max(1, self.epochs)
        )

        X_va_t = torch.from_numpy(X_va_scaled).to(self._device) if X_va_scaled is not None else None
        y_va_t = torch.from_numpy(y_va_vec).to(self._device) if y_va_vec is not None else None

        best_val_loss = float("inf")
        best_state: dict[str, Any] | None = None
        no_improve = 0
        self.best_epoch_ = self.epochs

        for epoch in range(1, self.epochs + 1):
            model.train()
            for xb, yb in loader:
                xb = xb.to(self._device)
                yb = yb.to(self._device)
                optimizer.zero_grad(set_to_none=True)
                preds = model(xb)
                loss = criterion(preds, yb)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
                optimizer.step()
            scheduler.step()

            if has_val and X_va_t is not None and y_va_t is not None:
                model.eval()
                with torch.no_grad():
                    val_preds = model(X_va_t)
                    val_loss = float(criterion(val_preds, y_va_t).item())
                if val_loss < best_val_loss - 1e-6:
                    best_val_loss = val_loss
                    best_state = {
                        k: v.detach().cpu().clone() for k, v in model.state_dict().items()
                    }
                    self.best_epoch_ = epoch
                    no_improve = 0
                else:
                    no_improve += 1
                    if no_improve >= self.patience:
                        break

        if best_state is not None:
            model.load_state_dict(best_state)
            model.to(self._device)

        model.eval()
        self.model = model
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        if (
            self.model is None
            or self._imputer is None
            or self._scaler is None
            or self.feature_cols is None
        ):
            raise RuntimeError(
                "PyTorchTimeSeriesForecaster must be fitted before calling predict()."
            )

        import torch  # type: ignore[import-not-found]

        raw_X = self._clean_feature_matrix(X)
        X_imp = self._imputer.transform(raw_X)
        X_scaled = self._scaler.transform(X_imp)
        X_scaled = np.nan_to_num(X_scaled, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)

        self.model.eval()
        preds_chunks: list[np.ndarray] = []
        n_rows = len(X_scaled)
        step = max(1, self.batch_size * 4)
        with torch.no_grad():
            for start in range(0, n_rows, step):
                xb = torch.from_numpy(X_scaled[start : start + step]).to(self._device)
                out = self.model(xb).detach().cpu().numpy().reshape(-1)
                preds_chunks.append(out)

        raw_pred = (
            np.concatenate(preds_chunks).astype(float)
            if preds_chunks
            else np.empty(0, dtype=float)
        )
        return _reconstruct_predictions(X, raw_pred, self._effective_mode)


class RidgeResidualHybridForecaster:
    """Two-stage Ridge + regularized GBDT residual hybrid with chronological shrinkage.

    Combines linear extrapolation stability from ``RidgeBaseline`` with shallow
    nonlinear GBDT residual corrections. On folds with ``len(X) >= 60``, an inner
    chronological validation tail selects early-stopping iteration count and an
    optimal shrinkage weight ``w in {0.0, 0.25, 0.5, 0.75, 1.0}`` minimizing MAE,
    ensuring the hybrid never degrades Ridge on out-of-sample tails.
    """

    _SHRINKAGE_GRID: tuple[float, ...] = (0.0, 0.25, 0.5, 0.75, 1.0)

    def __init__(
        self,
        backend: str = "xgboost",
        ridge_alpha: float = 10.0,
        use_gpu: bool | None = None,
        residual_params: dict[str, Any] | None = None,
        val_fraction: float = 0.2,
        feature_cols: list[str] | None = None,
    ) -> None:
        backend_norm = backend.strip().lower()
        if backend_norm not in _HYBRID_BACKENDS:
            raise ValueError(
                f"backend must be one of {sorted(_HYBRID_BACKENDS)}, got {backend!r}"
            )
        self.backend = backend_norm
        self.ridge_alpha = float(ridge_alpha)
        self.use_gpu = bool(detect_gpu()["has_cuda"]) if use_gpu is None else bool(use_gpu)
        self.residual_params = dict(residual_params) if residual_params else {}
        self.val_fraction = float(val_fraction)
        self.feature_cols = list(feature_cols) if feature_cols is not None else None
        self.name = f"ridge_{self.backend}_hybrid"

        self.ridge_model_: RidgeBaseline | None = None
        self.residual_model_: Any = None
        self.shrinkage_weight_: float = 0.0
        self.best_iteration_: int | None = None

    def _default_residual_params(self) -> dict[str, Any]:
        if self.backend == "lightgbm":
            cfg: dict[str, Any] = {
                "objective": "huber",
                "alpha": 5.0,
                "n_estimators": 400,
                "learning_rate": 0.03,
                "num_leaves": 15,
                "max_depth": 4,
                "min_child_samples": 25,
                "reg_alpha": 1.0,
                "reg_lambda": 10.0,
                "subsample": 0.8,
                "colsample_bytree": 0.8,
                "random_state": 42,
                "n_jobs": -1,
                "verbose": -1,
            }
        elif self.backend == "xgboost":
            cfg = {
                "objective": "reg:pseudohubererror",
                "huber_slope": 5.0,
                "n_estimators": 400,
                "learning_rate": 0.03,
                "max_depth": 3,
                "min_child_weight": 25,
                "reg_alpha": 1.0,
                "reg_lambda": 15.0,
                "subsample": 0.8,
                "colsample_bytree": 0.8,
                "tree_method": "hist",
                "device": "cuda" if self.use_gpu else "cpu",
                "random_state": 42,
                "verbosity": 0,
            }
            if not self.use_gpu:
                cfg["n_jobs"] = -1
        else:  # catboost
            cfg = {
                "loss_function": "Huber:delta=5.0",
                "iterations": 500,
                "learning_rate": 0.03,
                "depth": 4,
                "l2_leaf_reg": 20.0,
                "random_seed": 42,
                "task_type": "GPU" if self.use_gpu else "CPU",
                "verbose": 0,
                "allow_writing_files": False,
            }
            if not self.use_gpu:
                cfg["thread_count"] = -1

        if self.residual_params:
            cfg.update(self.residual_params)
        return cfg

    def _fit_residual_model(
        self,
        X_tr: pd.DataFrame,
        r_tr: np.ndarray,
        X_va: pd.DataFrame | None = None,
        r_va: np.ndarray | None = None,
        *,
        fixed_n_trees: int | None = None,
    ) -> tuple[Any, int]:
        cfg = self._default_residual_params()
        use_es = X_va is not None and r_va is not None and fixed_n_trees is None

        if self.backend == "lightgbm":
            import lightgbm as lgb

            es_rounds = int(cfg.pop("early_stopping_rounds", 30))
            if fixed_n_trees is not None:
                cfg["n_estimators"] = max(1, int(fixed_n_trees))
            mdl = lgb.LGBMRegressor(**cfg)
            if use_es and X_va is not None and r_va is not None:
                mdl.fit(
                    X_tr,
                    r_tr,
                    eval_set=[(X_va, r_va)],
                    callbacks=[lgb.early_stopping(es_rounds, verbose=False)],
                )
                raw_best = getattr(mdl, "best_iteration_", None)
                best_n = (
                    int(raw_best)
                    if raw_best is not None and int(raw_best) > 0
                    else int(cfg["n_estimators"])
                )
            else:
                mdl.fit(X_tr, r_tr)
                best_n = int(cfg["n_estimators"])
            return mdl, max(1, best_n)

        if self.backend == "xgboost":
            try:
                import xgboost as xgb  # type: ignore[import-not-found]
            except ImportError as exc:
                raise ImportError(
                    "xgboost is required for RidgeResidualHybridForecaster(backend='xgboost')."
                ) from exc

            es_rounds = int(cfg.pop("early_stopping_rounds", 30))
            if fixed_n_trees is not None:
                cfg["n_estimators"] = max(1, int(fixed_n_trees))
            elif use_es:
                cfg["early_stopping_rounds"] = es_rounds

            def _fit_xgb(params_dict: dict[str, Any]) -> Any:
                mdl = xgb.XGBRegressor(**params_dict)
                if use_es and X_va is not None and r_va is not None:
                    mdl.fit(X_tr, r_tr, eval_set=[(X_va, r_va)], verbose=False)
                else:
                    mdl.fit(X_tr, r_tr)
                return mdl

            try:
                mdl = _fit_xgb(cfg)
            except Exception as exc:
                if cfg.get("device") == "cuda" and _is_gpu_runtime_error(exc):
                    logger.warning(
                        "Hybrid XGBoost CUDA training failed (%s); falling back to CPU.",
                        exc,
                    )
                    self.use_gpu = False
                    cfg["device"] = "cpu"
                    cfg["n_jobs"] = -1
                    mdl = _fit_xgb(cfg)
                else:
                    raise

            raw_best = getattr(mdl, "best_iteration", None)
            if use_es and raw_best is not None and int(raw_best) >= 0:
                best_n = int(raw_best) + 1
            else:
                best_n = int(cfg["n_estimators"])
            return mdl, max(1, best_n)

        # catboost
        try:
            from catboost import CatBoostRegressor  # type: ignore[import-not-found]
        except ImportError as exc:
            raise ImportError(
                "catboost is required for RidgeResidualHybridForecaster(backend='catboost')."
            ) from exc

        es_rounds = int(cfg.pop("early_stopping_rounds", 40))
        if fixed_n_trees is not None:
            cfg["iterations"] = max(1, int(fixed_n_trees))
        elif use_es:
            cfg["early_stopping_rounds"] = es_rounds

        def _fit_cb(params_dict: dict[str, Any]) -> Any:
            mdl = CatBoostRegressor(**params_dict)
            if use_es and X_va is not None and r_va is not None:
                mdl.fit(X_tr, r_tr, eval_set=(X_va, r_va), use_best_model=True)
            else:
                mdl.fit(X_tr, r_tr)
            return mdl

        try:
            mdl = _fit_cb(cfg)
        except Exception as exc:
            if str(cfg.get("task_type", "")).upper() == "GPU" and _is_gpu_runtime_error(exc):
                logger.warning(
                    "Hybrid CatBoost GPU training failed (%s); falling back to CPU.",
                    exc,
                )
                self.use_gpu = False
                cfg["task_type"] = "CPU"
                cfg["thread_count"] = -1
                mdl = _fit_cb(cfg)
            else:
                raise

        get_best = getattr(mdl, "get_best_iteration", None)
        raw_best = get_best() if callable(get_best) else getattr(mdl, "best_iteration_", None)
        if use_es and raw_best is not None and int(raw_best) >= 0:
            best_n = int(raw_best) + 1
        else:
            best_n = int(cfg["iterations"])
        return mdl, max(1, best_n)

    def fit(self, X: pd.DataFrame, y: pd.Series | np.ndarray) -> RidgeResidualHybridForecaster:
        if self.feature_cols is None:
            self.feature_cols = _resolve_feature_columns(X)

        y_arr = np.asarray(y, dtype=float)
        valid_mask = np.isfinite(y_arr)
        if not np.any(valid_mask):
            raise ValueError("No finite target values available to fit RidgeResidualHybridForecaster.")

        X_valid = X.iloc[valid_mask]
        y_valid = y_arr[valid_mask]
        X_mat = X_valid[self.feature_cols].astype(float)

        tr_idx, va_idx = _chronological_tail_split(
            X_valid, val_fraction=self.val_fraction, min_rows=60
        )

        if va_idx.size > 0:
            X_tr_df, X_va_df = X_valid.iloc[tr_idx], X_valid.iloc[va_idx]
            y_tr, y_va = y_valid[tr_idx], y_valid[va_idx]
            X_tr_mat, X_va_mat = X_mat.iloc[tr_idx], X_mat.iloc[va_idx]

            inner_ridge = RidgeBaseline(
                alpha=self.ridge_alpha, feature_cols=self.feature_cols
            ).fit(X_tr_df, y_tr)
            ridge_pred_tr = inner_ridge.predict(X_tr_df)
            ridge_pred_va = inner_ridge.predict(X_va_df)

            r_tr = y_tr - ridge_pred_tr
            r_va = y_va - ridge_pred_va

            inner_resid_model, best_n = self._fit_residual_model(
                X_tr_mat, r_tr, X_va_mat, r_va
            )
            resid_pred_va = np.asarray(
                inner_resid_model.predict(X_va_mat), dtype=float
            ).reshape(-1)

            best_w = 0.0
            best_mae = float("inf")
            for w in self._SHRINKAGE_GRID:
                cand_pred = np.clip(ridge_pred_va + w * resid_pred_va, 0.0, None)
                mae = float(np.mean(np.abs(y_va - cand_pred)))
                if mae < best_mae - 1e-12:
                    best_mae = mae
                    best_w = float(w)

            self.shrinkage_weight_ = best_w
            self.best_iteration_ = best_n

            # Refit Stage 1 Ridge on full fold, and Stage 2 residual model if shrinkage > 0
            self.ridge_model_ = RidgeBaseline(
                alpha=self.ridge_alpha, feature_cols=self.feature_cols
            ).fit(X_valid, y_valid)
            if self.shrinkage_weight_ > 0.0:
                r_full = y_valid - self.ridge_model_.predict(X_valid)
                self.residual_model_, _ = self._fit_residual_model(
                    X_mat, r_full, fixed_n_trees=best_n
                )
            else:
                self.residual_model_ = None
        else:
            # Too few rows for chronological inner tail split: conservative refit
            self.ridge_model_ = RidgeBaseline(
                alpha=self.ridge_alpha, feature_cols=self.feature_cols
            ).fit(X_valid, y_valid)
            r_full = y_valid - self.ridge_model_.predict(X_valid)
            fallback_trees = min(50, int(self._default_residual_params().get("n_estimators", 50)))
            self.residual_model_, self.best_iteration_ = self._fit_residual_model(
                X_mat, r_full, fixed_n_trees=fallback_trees
            )
            self.shrinkage_weight_ = 0.5

        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        if self.ridge_model_ is None or self.feature_cols is None:
            raise RuntimeError(
                "RidgeResidualHybridForecaster must be fitted before calling predict()."
            )
        base_pred = self.ridge_model_.predict(X)
        if self.residual_model_ is not None and self.shrinkage_weight_ > 0.0:
            X_mat = X[self.feature_cols].astype(float)
            resid_pred = np.asarray(self.residual_model_.predict(X_mat), dtype=float).reshape(-1)
            pred = base_pred + self.shrinkage_weight_ * resid_pred
        else:
            pred = base_pred
        return np.clip(pred, 0.0, None)


def add_causal_regional_features(pooled_df: pd.DataFrame) -> pd.DataFrame:
    """Attach strictly causal (``<= t``) cross-city regional PM2.5 features.

    Every column at timestamp ``t`` for city ``c`` uses ONLY observations at
    timestamps ``<= t`` and excludes city ``c`` from leave-one-city-out regional
    aggregates. Time lags (``t - 6h``) use exact timestamp-indexed lookups and
    never row-shift across missing hours.

    Columns added:
      - ``regional_pm25_mean_t``: leave-one-city-out mean ``pm2_5`` across other cities at ``t``.
      - ``regional_pm25_max_t``: leave-one-city-out max ``pm2_5`` across other cities at ``t``.
      - ``pm25_diff_vs_regional_t``: ``pm2_5 - regional_pm25_mean_t``.
      - ``north_basin_pm25_t``: northern Thai basin (``chiang_mai``, ``chiang_rai``, ``nan``)
        mean ``pm2_5`` at ``t`` (excluding self when other northern basin cities exist).
      - ``north_basin_pm25_lag6``: ``north_basin_pm25_t`` strictly at ``t - 6h``.
      - ``regional_pm25_change_6h``: ``regional_pm25_mean_t(t) - regional_pm25_mean_t(t - 6h)``.
    """
    out = pooled_df.copy()
    if out.empty:
        for col in REGIONAL_FEATURE_COLUMNS:
            out[col] = pd.Series(dtype="float64")
        return out

    if "city_id" not in out.columns:
        raise KeyError("pooled_df must contain a 'city_id' column.")
    ts_col = "timestamp_utc" if "timestamp_utc" in out.columns else "forecast_issue_time_utc"
    if ts_col not in out.columns:
        raise KeyError("pooled_df must contain 'timestamp_utc' or 'forecast_issue_time_utc'.")
    pm_col = "pm2_5" if "pm2_5" in out.columns else "pm2_5_current"
    if pm_col not in out.columns:
        raise KeyError("pooled_df must contain 'pm2_5' or 'pm2_5_current'.")

    ts = pd.to_datetime(out[ts_col], utc=True)
    cid = out["city_id"].astype(str).str.strip().str.lower()
    pm25 = pd.to_numeric(out[pm_col], errors="coerce").astype(float)

    tmp = pd.DataFrame({"_ts": ts, "_cid": cid, "_pm25": pm25})
    pivot = tmp.pivot_table(
        index="_ts", columns="_cid", values="_pm25", aggfunc="mean", dropna=False
    )
    if pivot.empty:
        for col in REGIONAL_FEATURE_COLUMNS:
            out[col] = np.nan
        return out

    all_cities = list(pivot.columns)
    basin_cities = [c for c in all_cities if c in _NORTH_BASIN_CITIES]

    reg_mean_cols: dict[str, pd.Series] = {}
    reg_max_cols: dict[str, pd.Series] = {}
    nb_cols: dict[str, pd.Series] = {}

    for city in all_cities:
        other_cities = [c for c in all_cities if c != city]
        if other_cities:
            other_frame = pivot[other_cities]
            reg_mean_cols[city] = other_frame.mean(axis=1)
            reg_max_cols[city] = other_frame.max(axis=1)
        else:
            reg_mean_cols[city] = pd.Series(np.nan, index=pivot.index, dtype=float)
            reg_max_cols[city] = pd.Series(np.nan, index=pivot.index, dtype=float)

        other_basin = [c for c in basin_cities if c != city]
        nb_source = other_basin if other_basin else basin_cities
        if nb_source:
            nb_cols[city] = pivot[nb_source].mean(axis=1)
        else:
            nb_cols[city] = pd.Series(np.nan, index=pivot.index, dtype=float)

    reg_mean_wide = pd.DataFrame(reg_mean_cols, index=pivot.index)[all_cities]
    reg_max_wide = pd.DataFrame(reg_max_cols, index=pivot.index)[all_cities]
    nb_wide = pd.DataFrame(nb_cols, index=pivot.index)[all_cities]

    mi = pd.MultiIndex.from_product([pivot.index, all_cities])
    reg_mean_s = pd.Series(reg_mean_wide.to_numpy(dtype=float).ravel(), index=mi)
    reg_max_s = pd.Series(reg_max_wide.to_numpy(dtype=float).ravel(), index=mi)
    nb_s = pd.Series(nb_wide.to_numpy(dtype=float).ravel(), index=mi)

    keys_t = pd.MultiIndex.from_arrays([ts, cid])
    keys_lag6 = pd.MultiIndex.from_arrays([ts - pd.Timedelta(hours=6), cid])

    reg_mean_t = reg_mean_s.reindex(keys_t).to_numpy(dtype=float)
    reg_max_t = reg_max_s.reindex(keys_t).to_numpy(dtype=float)
    reg_mean_lag6 = reg_mean_s.reindex(keys_lag6).to_numpy(dtype=float)
    nb_t = nb_s.reindex(keys_t).to_numpy(dtype=float)
    nb_lag6 = nb_s.reindex(keys_lag6).to_numpy(dtype=float)

    out["regional_pm25_mean_t"] = reg_mean_t
    out["regional_pm25_max_t"] = reg_max_t
    out["pm25_diff_vs_regional_t"] = pm25.to_numpy(dtype=float) - reg_mean_t
    out["north_basin_pm25_t"] = nb_t
    out["north_basin_pm25_lag6"] = nb_lag6
    out["regional_pm25_change_6h"] = reg_mean_t - reg_mean_lag6
    return out


def build_gpu_experimental_specs(
    use_gpu: bool | None = None,
    include_pytorch: bool = True,
    include_hybrid: bool = True,
    has_cams: bool = True,
) -> list[ExperimentSpec]:
    """Build Round-2 ``ExperimentSpec`` candidates for hybrid, GPU, and DL backends.

    Checks optional library availability via ``importlib.util.find_spec`` so local
    environments without ``xgboost``, ``catboost``, or ``torch`` never crash.
    """
    gpu_enabled = bool(detect_gpu()["has_cuda"]) if use_gpu is None else bool(use_gpu)
    device_tag = "GPU (CUDA)" if gpu_enabled else "CPU"
    specs: list[ExperimentSpec] = []

    if include_hybrid:
        specs.append(
            ExperimentSpec(
                name="exp_ridge_lgbm_hybrid",
                model_factory=lambda: RidgeResidualHybridForecaster(
                    backend="lightgbm", use_gpu=False
                ),
                feature_fn=None,
                notes="Ridge + regularized LightGBM residual hybrid (chronological shrinkage)",
            )
        )

    if importlib.util.find_spec("xgboost") is not None:
        if include_hybrid:
            specs.append(
                ExperimentSpec(
                    name="exp_ridge_xgb_hybrid_gpu",
                    model_factory=lambda g=gpu_enabled: RidgeResidualHybridForecaster(
                        backend="xgboost", use_gpu=g
                    ),
                    feature_fn=None,
                    notes=f"Ridge + XGBoost residual hybrid on {device_tag}",
                )
            )
        specs.append(
            ExperimentSpec(
                name="exp_xgb_delta_gpu",
                model_factory=lambda g=gpu_enabled: XGBoostForecaster(
                    mode="persistence_delta", use_gpu=g
                ),
                feature_fn=None,
                notes=f"XGBoost persistence-delta (in-fold early stopping) on {device_tag}",
            )
        )
        if has_cams:
            specs.append(
                ExperimentSpec(
                    name="exp_xgb_cams_resid_gpu",
                    model_factory=lambda g=gpu_enabled: XGBoostForecaster(
                        mode="cams_residual", use_gpu=g
                    ),
                    feature_fn=None,
                    notes=f"XGBoost CAMS-residual (in-fold early stopping) on {device_tag}",
                )
            )

    if importlib.util.find_spec("catboost") is not None:
        if include_hybrid:
            specs.append(
                ExperimentSpec(
                    name="exp_ridge_catboost_hybrid_gpu",
                    model_factory=lambda g=gpu_enabled: RidgeResidualHybridForecaster(
                        backend="catboost", use_gpu=g
                    ),
                    feature_fn=None,
                    notes=f"Ridge + CatBoost residual hybrid on {device_tag}",
                )
            )
        specs.append(
            ExperimentSpec(
                name="exp_catboost_delta_gpu",
                model_factory=lambda g=gpu_enabled: CatBoostForecaster(
                    mode="persistence_delta", use_gpu=g
                ),
                feature_fn=None,
                notes=f"CatBoost persistence-delta (in-fold early stopping) on {device_tag}",
            )
        )

    if include_pytorch and importlib.util.find_spec("torch") is not None:
        specs.append(
            ExperimentSpec(
                name="exp_pytorch_delta_gpu",
                model_factory=lambda g=gpu_enabled: PyTorchTimeSeriesForecaster(
                    mode="persistence_delta", use_gpu=g
                ),
                feature_fn=None,
                notes=f"PyTorch Residual MLP persistence-delta (early stopping) on {device_tag}",
            )
        )

    return specs


def build_multicity_pooled_dataset(
    processed_dir: str | Path,
    cities: Sequence[str] | None = None,
    add_city_onehot: bool = True,
    add_regional_features: bool = True,
) -> pd.DataFrame:
    """Load and concatenate hourly city datasets into one chronologically sorted table.

    Parameters
    ----------
    processed_dir:
        Directory containing per-city ``<city_id>.parquet`` (or ``.csv``) files.
    cities:
        Optional sequence of city IDs to include. When ``None``, loads all
        available city parquets (and CSVs without a matching parquet) in
        ``processed_dir``.
    add_city_onehot:
        When ``True``, appends numeric ``city_is_<city_id>`` 0/1 indicator columns.
    add_regional_features:
        When ``True`` and at least two cities are present, attaches strictly causal
        cross-city regional PM2.5 features via ``add_causal_regional_features``.
    """
    base = Path(processed_dir)
    if not base.exists():
        raise FileNotFoundError(f"Processed directory does not exist: {base}")

    available_slugs: set[str] = {p.stem.lower() for p in base.glob("*.parquet")}
    available_slugs.update(p.stem.lower() for p in base.glob("*.csv"))

    if cities is not None:
        requested = [str(c).strip().lower() for c in cities if str(c).strip()]
        selected_slugs = sorted({c for c in requested if c in available_slugs})
    else:
        selected_slugs = sorted(available_slugs)

    if not selected_slugs:
        raise FileNotFoundError(
            f"No matching city datasets found in {base} (requested={cities!r})."
        )

    frames: list[pd.DataFrame] = []
    for slug in selected_slugs:
        city_df = load_city_dataset(base, slug).copy()
        if "city_id" not in city_df.columns:
            city_df["city_id"] = slug
        else:
            city_df["city_id"] = city_df["city_id"].fillna(slug).astype(str).str.strip().str.lower()
        if "timestamp_utc" in city_df.columns:
            city_df["timestamp_utc"] = pd.to_datetime(city_df["timestamp_utc"], utc=True)
        frames.append(city_df)

    pooled = pd.concat(frames, ignore_index=True)

    if add_city_onehot:
        unique_cities = sorted(pooled["city_id"].astype(str).unique())
        for cid in unique_cities:
            pooled[f"city_is_{cid}"] = (pooled["city_id"] == cid).astype("int8")

    sort_cols = [c for c in ("timestamp_utc", "city_id") if c in pooled.columns]
    if sort_cols:
        pooled = pooled.sort_values(sort_cols, kind="mergesort").reset_index(drop=True)

    if add_regional_features and int(pooled["city_id"].nunique()) >= 2:
        pooled = add_causal_regional_features(pooled)

    return pooled


def _build_per_city_features(
    pooled_df: pd.DataFrame,
    horizon_h: int,
) -> pd.DataFrame:
    """Run ``pm25_ops.features.pipeline.build_features`` independently per city."""
    parts: list[pd.DataFrame] = []
    for _, city_grp in pooled_df.groupby("city_id", sort=False):
        feat = build_features(city_grp.copy(), horizon_h=horizon_h, include_target=True)
        if not feat.empty:
            parts.append(feat)
    if not parts:
        return pd.DataFrame()
    return pd.concat(parts, ignore_index=True)


def _apply_feature_fn_per_city(
    raw_feat_df: pd.DataFrame,
    trainable_mask: pd.Series,
    feature_fn: Any,
    horizon_h: int,
) -> pd.DataFrame:
    """Apply an experimental ``feature_fn`` per city so lags/rollings never cross cities."""
    parts: list[pd.DataFrame] = []
    for _, idx in raw_feat_df.groupby("city_id", sort=False).groups.items():
        city_raw = raw_feat_df.loc[idx].reset_index(drop=True)
        city_mask = trainable_mask.loc[idx].reset_index(drop=True)
        exp_city = feature_fn(city_raw.copy(), horizon_h)
        if len(exp_city) == len(city_raw):
            exp_city_trainable = exp_city.loc[city_mask].reset_index(drop=True)
        else:
            city_trainable = city_raw.loc[city_mask].reset_index(drop=True)
            exp_city_trainable = feature_fn(city_trainable.copy(), horizon_h).reset_index(drop=True)
            if len(exp_city_trainable) != len(city_trainable):
                raise ValueError(
                    "Experimental feature_fn changed trainable row count for a city; "
                    "CV folds must stay aligned."
                )
        parts.append(exp_city_trainable)
    return pd.concat(parts, ignore_index=True)


def evaluate_multicity_pooled(
    pooled_df: pd.DataFrame,
    target_city: str,
    horizon_h: int,
    experiments: Sequence[ExperimentSpec],
    include_conformal: bool = True,
    paths: WorkspacePaths | None = None,
    experiment_group: str = "multicity_pooled_gpu",
    n_splits: int = 3,
) -> pd.DataFrame:
    """Evaluate models trained on pooled multi-city past rows and scored strictly on ``target_city``.

    Guarantees zero temporal leakage across all cities:
    1. Expanding-window CV folds are constructed on ``target_city`` using
       ``pm25_ops.modeling.train.expanding_window_splits(..., gap_hours=horizon_h)``.
    2. On each fold, models train ONLY on rows across all cities whose
       ``timestamp_utc <= fold_train_end_utc`` (and ``target_time_utc < val_start_utc``).
    3. Predictions, MAE/RMSE, Exceedance F1 (`37.5` / `75.1`), and leak-free 90%
       Split Conformal coverage are scored strictly on ``target_city``'s validation folds.
    4. Single-city production champion MAE on ``target_city`` is computed on the exact
       same folds to populate ``delta_vs_prod_champion_mae`` and ``beats_prod_champion``.
    """
    if pooled_df.empty:
        raise ValueError("pooled_df must not be empty.")
    if "city_id" not in pooled_df.columns:
        raise KeyError("pooled_df must contain a 'city_id' column.")

    target_slug = target_city.strip().lower()
    work = pooled_df.copy()
    work["city_id"] = work["city_id"].astype(str).str.strip().str.lower()
    if target_slug not in set(work["city_id"].unique()):
        raise ValueError(
            f"target_city={target_city!r} not found in pooled_df cities "
            f"{sorted(work['city_id'].unique())}."
        )

    n_cities = int(work["city_id"].nunique())

    # 1. Build strictly causal per-city feature tables
    raw_pooled_feat = _build_per_city_features(work, horizon_h=horizon_h)
    if raw_pooled_feat.empty:
        raise ValueError("Pooled DataFrame produced an empty feature table.")

    trainable_mask = _trainable_row_mask(raw_pooled_feat)
    pooled_feat_df = raw_pooled_feat.loc[trainable_mask].reset_index(drop=True)

    # Extract target_city trainable feature table sorted strictly by forecast_issue_time_utc
    target_feat_df = (
        pooled_feat_df.loc[pooled_feat_df["city_id"] == target_slug]
        .sort_values("forecast_issue_time_utc", kind="mergesort")
        .reset_index(drop=True)
    )
    if target_feat_df.empty:
        raise ValueError(f"No trainable rows available for target_city={target_city!r}.")

    prod_feature_cols = get_feature_columns(target_feat_df, include_cams=True)
    city_indicator_cols = [
        c
        for c in pooled_feat_df.columns
        if c.startswith("city_is_")
        and c not in prod_feature_cols
        and pd.api.types.is_numeric_dtype(pooled_feat_df[c])
    ]
    regional_feature_cols = [
        c
        for c in REGIONAL_FEATURE_COLUMNS
        if c in pooled_feat_df.columns
        and c not in prod_feature_cols
        and c not in city_indicator_cols
        and pd.api.types.is_numeric_dtype(pooled_feat_df[c])
    ]
    pooled_base_feature_cols = [
        *prod_feature_cols,
        *city_indicator_cols,
        *regional_feature_cols,
    ]

    has_cams = CAMS_COL in target_feat_df.columns and bool(target_feat_df[CAMS_COL].notna().all())

    # 2. Construct expanding-window CV folds strictly on target_city
    folds = list(
        expanding_window_splits(target_feat_df, n_splits=n_splits, gap_hours=horizon_h)
    )
    if not folds:
        raise RuntimeError(
            f"No valid expanding-window CV folds produced for {target_slug} +{horizon_h}h."
        )

    # 3. Single-city production champion baseline MAE on target_city (exact apples-to-apples)
    prod_factories = build_model_factories(prod_feature_cols, has_cams=has_cams)
    prod_maes: list[float] = []
    for factory in prod_factories.values():
        scores = _evaluate_candidate_on_folds(
            target_feat_df,
            folds,
            factory,
            prod_feature_cols,
            has_cams=has_cams,
            include_conformal=False,
        )
        mae = float(scores["cv_mae"])
        if np.isfinite(mae):
            prod_maes.append(mae)
    prod_champion_mae = float(min(prod_maes)) if prod_maes else float("nan")

    # 4. Evaluate each experimental candidate with pooled strictly causal training
    rows: list[dict[str, Any]] = []
    for spec in experiments:
        if spec.feature_fn is not None:
            exp_pooled_df = _apply_feature_fn_per_city(
                raw_pooled_feat, trainable_mask, spec.feature_fn, horizon_h
            )
            exp_feature_cols = _detect_added_feature_cols(
                pooled_feat_df, exp_pooled_df, pooled_base_feature_cols
            )
        else:
            exp_pooled_df = pooled_feat_df
            exp_feature_cols = pooled_base_feature_cols

        exp_target_df = (
            exp_pooled_df.loc[exp_pooled_df["city_id"] == target_slug]
            .sort_values("forecast_issue_time_utc", kind="mergesort")
            .reset_index(drop=True)
        )
        if len(exp_target_df) != len(target_feat_df):
            raise ValueError(
                f"Experiment '{spec.name}' changed target_city row count "
                f"({len(exp_target_df)} != {len(target_feat_df)}); folds must stay aligned."
            )

        if spec.model_factory is not None:
            factory = spec.model_factory
        else:
            default_mode = "cams_residual" if has_cams else "direct"
            factory = lambda mode=default_mode, cols=exp_feature_cols: LightGBMForecaster(  # noqa: E731
                mode=mode, feature_cols=cols
            )

        pooled_ts = pd.to_datetime(exp_pooled_df["timestamp_utc"], utc=True)
        pooled_target_ts = pd.to_datetime(exp_pooled_df["target_time_utc"], utc=True)

        fold_true: list[np.ndarray] = []
        fold_pred: list[np.ndarray] = []
        fold_cams: list[np.ndarray] = []

        for fold in folds:
            target_train_slice = exp_target_df.iloc[fold.train_idx]
            target_val_slice = exp_target_df.iloc[fold.val_idx]

            fold_train_end_utc = pd.to_datetime(
                target_train_slice["forecast_issue_time_utc"], utc=True
            ).max()
            val_start_utc = pd.to_datetime(
                target_val_slice["forecast_issue_time_utc"], utc=True
            ).min()

            # Strictly causal across ALL cities: issue_time <= fold_train_end_utc
            # and target_time < val_start_utc (zero temporal leakage!)
            causal_mask = (pooled_ts <= fold_train_end_utc) & (pooled_target_ts < val_start_utc)
            pooled_train_df = exp_pooled_df.loc[causal_mask].sort_values(
                ["timestamp_utc", "city_id"], kind="mergesort"
            )

            model = _prepare_estimator(factory(), exp_feature_cols)
            if (
                getattr(model, "mode", None) == "cams_residual"
                and CAMS_COL in pooled_train_df.columns
            ):
                pooled_train_df = pooled_train_df.loc[pooled_train_df[CAMS_COL].notna()]

            model.fit(pooled_train_df, pooled_train_df[TARGET_COL])

            fold_true.append(target_val_slice[TARGET_COL].to_numpy(dtype=float))
            fold_pred.append(np.asarray(model.predict(target_val_slice), dtype=float))
            if has_cams:
                fold_cams.append(target_val_slice[CAMS_COL].to_numpy(dtype=float))

        y_true_all = np.concatenate(fold_true)
        y_pred_all = np.concatenate(fold_pred)
        y_cams_all = np.concatenate(fold_cams) if has_cams else None

        metrics = compute_metrics(y_true_all, y_pred_all, y_cams=y_cams_all)
        f1_75_1 = _binary_f1_at(y_true_all, y_pred_all, THAI_PCD_RED_LIMIT)
        cov_90 = (
            _compute_oof_conformal_coverage_90(fold_true, fold_pred)
            if include_conformal
            else float("nan")
        )

        cv_mae = float(metrics["mae"])
        note_text = (
            f"{spec.notes} | pooled {n_cities} cities"
            if spec.notes
            else f"pooled {n_cities} cities"
        )
        rows.append(
            {
                "experiment_group": experiment_group,
                "city_id": target_slug,
                "horizon_h": int(horizon_h),
                "model_name": spec.name,
                "is_experimental": True,
                "cv_mae": cv_mae,
                "cv_rmse": float(metrics["rmse"]),
                "exceedance_f1_37_5": float(metrics["exceedance_f1_37_5"]),
                "exceedance_f1_75_1": float(f1_75_1),
                "conformal_coverage_90": float(cov_90),
                "delta_vs_prod_champion_mae": cv_mae - prod_champion_mae,
                "beats_prod_champion": bool(
                    np.isfinite(cv_mae)
                    and np.isfinite(prod_champion_mae)
                    and cv_mae < prod_champion_mae
                ),
                "notes": note_text,
            }
        )

    if not rows:
        return pd.DataFrame(columns=list(LEADERBOARD_COLUMNS))

    result_df = (
        pd.DataFrame(rows)[list(LEADERBOARD_COLUMNS)]
        .sort_values("cv_mae", ascending=True, na_position="last")
        .reset_index(drop=True)
    )

    if paths is not None:
        paths.results_dir.mkdir(parents=True, exist_ok=True)
        leaderboard_path = paths.results_dir / "leaderboard.csv"
        if leaderboard_path.exists() and leaderboard_path.stat().st_size > 0:
            existing = pd.read_csv(leaderboard_path)
            combined = pd.concat([existing, result_df], ignore_index=True)
            combined.to_csv(leaderboard_path, index=False)
        else:
            result_df.to_csv(leaderboard_path, index=False)
        sync_results_to_drive(paths)

    return result_df


__all__ = [
    "REGIONAL_FEATURE_COLUMNS",
    "CatBoostForecaster",
    "PyTorchTimeSeriesForecaster",
    "RidgeResidualHybridForecaster",
    "XGBoostForecaster",
    "add_causal_regional_features",
    "build_gpu_experimental_specs",
    "build_multicity_pooled_dataset",
    "detect_gpu",
    "evaluate_multicity_pooled",
]
