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
from pm25_ops.modeling.baselines import compute_metrics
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
            if (col.startswith("exp_") or col.startswith("city_is_")) and pd.api.types.is_numeric_dtype(
                X[col]
            ):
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
    return np.clip(preds, 0.0, None)


class XGBoostForecaster:
    """XGBoost regressor supporting ``direct`` and ``cams_residual`` modes on GPU or CPU."""

    def __init__(
        self,
        mode: str = "direct",
        params: dict[str, Any] | None = None,
        use_gpu: bool | None = None,
        feature_cols: list[str] | None = None,
    ) -> None:
        if mode not in {"direct", "cams_residual"}:
            raise ValueError(f"mode must be 'direct' or 'cams_residual', got {mode!r}")
        self.mode = mode
        self.use_gpu = bool(detect_gpu()["has_cuda"]) if use_gpu is None else bool(use_gpu)
        self.device = "cuda" if self.use_gpu else "cpu"
        self.name = f"xgb_{mode}"
        self.feature_cols = list(feature_cols) if feature_cols is not None else None

        self.params: dict[str, Any] = {
            "objective": "reg:pseudohubererror",
            "huber_slope": 5.0,
            "n_estimators": 300,
            "learning_rate": 0.05,
            "max_depth": 6,
            "min_child_weight": 10,
            "subsample": 0.8,
            "colsample_bytree": 0.8,
            "tree_method": "hist",
            "device": self.device,
            "random_state": 42,
            "verbosity": 0,
        }
        if not self.use_gpu:
            self.params["n_jobs"] = -1
        if params:
            self.params.update(params)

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

        X_mat = X[self.feature_cols].astype(float)
        target = _compute_target_array(X, y, self.mode)
        fit_params = dict(self.params)

        try:
            self.model = xgb.XGBRegressor(**fit_params)
            self.model.fit(X_mat, target)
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
                self.model = xgb.XGBRegressor(**fit_params)
                self.model.fit(X_mat, target)
            else:
                raise
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        if self.model is None or self.feature_cols is None:
            raise RuntimeError("XGBoostForecaster must be fitted before calling predict().")
        X_mat = X[self.feature_cols].astype(float)
        raw_pred = np.asarray(self.model.predict(X_mat), dtype=float)
        return _reconstruct_predictions(X, raw_pred, self.mode)


class CatBoostForecaster:
    """CatBoost regressor supporting ``direct`` and ``cams_residual`` modes on GPU or CPU."""

    def __init__(
        self,
        mode: str = "direct",
        params: dict[str, Any] | None = None,
        use_gpu: bool | None = None,
        feature_cols: list[str] | None = None,
    ) -> None:
        if mode not in {"direct", "cams_residual"}:
            raise ValueError(f"mode must be 'direct' or 'cams_residual', got {mode!r}")
        self.mode = mode
        self.use_gpu = bool(detect_gpu()["has_cuda"]) if use_gpu is None else bool(use_gpu)
        self.task_type = "GPU" if self.use_gpu else "CPU"
        self.name = f"catboost_{mode}"
        self.feature_cols = list(feature_cols) if feature_cols is not None else None

        self.params: dict[str, Any] = {
            "loss_function": "Huber:delta=5.0",
            "iterations": 500,
            "learning_rate": 0.05,
            "depth": 6,
            "l2_leaf_reg": 3.0,
            "random_seed": 42,
            "task_type": self.task_type,
            "verbose": 0,
            "allow_writing_files": False,
        }
        if not self.use_gpu:
            self.params["thread_count"] = -1
        if params:
            self.params.update(params)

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

        X_mat = X[self.feature_cols].astype(float)
        target = _compute_target_array(X, y, self.mode)
        fit_params = dict(self.params)

        try:
            self.model = CatBoostRegressor(**fit_params)
            self.model.fit(X_mat, target)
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
                self.model = CatBoostRegressor(**fit_params)
                self.model.fit(X_mat, target)
            else:
                raise
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        if self.model is None or self.feature_cols is None:
            raise RuntimeError("CatBoostForecaster must be fitted before calling predict().")
        X_mat = X[self.feature_cols].astype(float)
        raw_pred = np.asarray(self.model.predict(X_mat), dtype=float)
        return _reconstruct_predictions(X, raw_pred, self.mode)


class PyTorchTimeSeriesForecaster:
    """Residual MLP time-series regressor in PyTorch with leak-free fold preprocessing."""

    def __init__(
        self,
        mode: str = "direct",
        hidden_dim: int = 128,
        epochs: int = 40,
        batch_size: int = 256,
        lr: float = 1e-3,
        dropout: float = 0.15,
        use_gpu: bool | None = None,
        random_state: int = 42,
        feature_cols: list[str] | None = None,
    ) -> None:
        if mode not in {"direct", "cams_residual"}:
            raise ValueError(f"mode must be 'direct' or 'cams_residual', got {mode!r}")
        if hidden_dim < 1:
            raise ValueError(f"hidden_dim must be >= 1, got {hidden_dim}")
        if epochs < 1:
            raise ValueError(f"epochs must be >= 1, got {epochs}")
        if batch_size < 1:
            raise ValueError(f"batch_size must be >= 1, got {batch_size}")

        self.mode = mode
        self.hidden_dim = int(hidden_dim)
        self.epochs = int(epochs)
        self.batch_size = int(batch_size)
        self.lr = float(lr)
        self.dropout = float(dropout)
        self.use_gpu = bool(detect_gpu()["has_cuda"]) if use_gpu is None else bool(use_gpu)
        self.device_str = "cuda" if self.use_gpu else "cpu"
        self.random_state = int(random_state)
        self.name = f"pytorch_resmlp_{mode}"
        self.feature_cols = list(feature_cols) if feature_cols is not None else None

        self._imputer: SimpleImputer | None = None
        self._scaler: StandardScaler | None = None
        self.model: Any = None
        self._device: Any = None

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

        raw_X = self._clean_feature_matrix(X)
        target = _compute_target_array(X, y, self.mode)
        valid_mask = np.isfinite(target)
        if not np.any(valid_mask):
            raise ValueError("No finite target values available to fit PyTorchTimeSeriesForecaster.")

        raw_X = raw_X[valid_mask]
        target = target[valid_mask]

        # Fit median imputer + standard scaler strictly inside .fit() (zero fold leakage)
        self._imputer = SimpleImputer(strategy="median", keep_empty_features=True)
        self._scaler = StandardScaler()
        X_imp = self._imputer.fit_transform(raw_X)
        X_scaled = self._scaler.fit_transform(X_imp)
        X_scaled = np.nan_to_num(X_scaled, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
        y_vec = target.astype(np.float32)

        torch.manual_seed(self.random_state)
        use_cuda = bool(self.use_gpu and torch.cuda.is_available())
        if use_cuda:
            torch.cuda.manual_seed_all(self.random_state)
        self.device_str = "cuda" if use_cuda else "cpu"
        self._device = torch.device(self.device_str)

        model = self._build_resmlp(
            in_features=X_scaled.shape[1],
            hidden_dim=self.hidden_dim,
            dropout=self.dropout,
        ).to(self._device)

        dataset = TensorDataset(
            torch.from_numpy(X_scaled),
            torch.from_numpy(y_vec),
        )
        eff_batch = max(1, min(self.batch_size, len(dataset)))
        generator = torch.Generator()
        generator.manual_seed(self.random_state)
        loader = DataLoader(dataset, batch_size=eff_batch, shuffle=True, generator=generator)

        criterion = nn.SmoothL1Loss(beta=5.0)
        optimizer = torch.optim.AdamW(model.parameters(), lr=self.lr, weight_decay=1e-4)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=max(1, self.epochs)
        )

        model.train()
        for _ in range(self.epochs):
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
        return _reconstruct_predictions(X, raw_pred, self.mode)


def build_gpu_experimental_specs(
    use_gpu: bool | None = None,
    include_pytorch: bool = True,
) -> list[ExperimentSpec]:
    """Build ``ExperimentSpec`` candidates for installed GPU/DL backends.

    Checks library availability via ``importlib.util.find_spec`` so local
    environments without ``xgboost``, ``catboost``, or ``torch`` never crash.
    """
    gpu_enabled = bool(detect_gpu()["has_cuda"]) if use_gpu is None else bool(use_gpu)
    device_tag = "GPU (CUDA)" if gpu_enabled else "CPU"
    specs: list[ExperimentSpec] = []

    if importlib.util.find_spec("xgboost") is not None:
        specs.append(
            ExperimentSpec(
                name="exp_xgb_huber_gpu",
                model_factory=lambda g=gpu_enabled: XGBoostForecaster(
                    mode="direct", use_gpu=g
                ),
                feature_fn=None,
                notes=f"XGBoost hist Pseudo-Huber on {device_tag}",
            )
        )

    if importlib.util.find_spec("catboost") is not None:
        specs.append(
            ExperimentSpec(
                name="exp_catboost_huber_gpu",
                model_factory=lambda g=gpu_enabled: CatBoostForecaster(
                    mode="direct", use_gpu=g
                ),
                feature_fn=None,
                notes=f"CatBoost Huber (delta=5.0) on {device_tag}",
            )
        )

    if include_pytorch and importlib.util.find_spec("torch") is not None:
        specs.append(
            ExperimentSpec(
                name="exp_pytorch_resmlp_gpu",
                model_factory=lambda g=gpu_enabled: PyTorchTimeSeriesForecaster(
                    mode="direct", use_gpu=g
                ),
                feature_fn=None,
                notes=f"PyTorch Residual MLP SmoothL1 (beta=5.0) on {device_tag}",
            )
        )

    return specs


def build_multicity_pooled_dataset(
    processed_dir: str | Path,
    cities: Sequence[str] | None = None,
    add_city_onehot: bool = True,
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
    pooled_base_feature_cols = [*prod_feature_cols, *city_indicator_cols]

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
    "CatBoostForecaster",
    "PyTorchTimeSeriesForecaster",
    "XGBoostForecaster",
    "build_gpu_experimental_specs",
    "build_multicity_pooled_dataset",
    "detect_gpu",
    "evaluate_multicity_pooled",
]
