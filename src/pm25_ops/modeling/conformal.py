"""Distribution-free conformal prediction intervals for hourly PM2.5 forecasts.

Implements:
  - ``SplitConformalInterval``: finite-sample split conformal 80% / 90% intervals
    with physical non-negativity clamping (``0 <= lower <= pred <= upper``).
  - ``AdaptiveConformalInterval``: online EnbPI / Adaptive Conformal Inference (ACI)
    updating ``alpha_t`` sequentially on a rolling residual window to maintain
    target coverage under non-exchangeable meteorological regime shifts.
  - ``compute_interval_coverage``: empirical coverage and mean interval width.
"""

from __future__ import annotations

from collections import deque
from collections.abc import Sequence

import numpy as np
import pandas as pd


class SplitConformalInterval:
    """Split conformal predictor producing nested non-negative prediction intervals.

    Parameters
    ----------
    alphas:
        Miscoverage levels (e.g. ``(0.20, 0.10)`` for 80% and 90% intervals).
    """

    def __init__(self, alphas: Sequence[float] = (0.20, 0.10)) -> None:
        if not alphas:
            raise ValueError("alphas must be a non-empty sequence of miscoverage levels.")
        cleaned: list[float] = []
        for a in alphas:
            af = float(a)
            if not (0.0 < af < 1.0):
                raise ValueError(f"Each alpha must be strictly in (0, 1), got {a!r}.")
            cleaned.append(af)
        self.alphas: tuple[float, ...] = tuple(cleaned)
        self.quantiles_: dict[float, float] = {}
        self.n_calib_: int = 0

    def fit(
        self,
        y_true: Sequence[float] | np.ndarray | pd.Series,
        y_pred: Sequence[float] | np.ndarray | pd.Series,
    ) -> SplitConformalInterval:
        """Fit finite-sample absolute residual quantiles on a calibration fold."""
        yt = np.asarray(y_true, dtype=float)
        yp = np.asarray(y_pred, dtype=float)
        if yt.ndim != 1 or yp.ndim != 1 or yt.shape != yp.shape:
            raise ValueError(
                f"y_true and y_pred must be 1D arrays of equal length, got {yt.shape} and {yp.shape}."
            )
        mask = np.isfinite(yt) & np.isfinite(yp)
        residuals = np.abs(yt[mask] - yp[mask])
        n = int(residuals.size)
        if n == 0:
            raise ValueError("Calibration fold contains no finite (y_true, y_pred) pairs.")

        self.n_calib_ = n
        self.quantiles_ = {}
        for alpha in self.alphas:
            # Finite-sample conformal quantile: ceil((n + 1) * (1 - alpha)) / n
            q_level = float(min(1.0, np.ceil((n + 1) * (1.0 - alpha)) / n))
            self.quantiles_[alpha] = float(np.quantile(residuals, q_level, method="higher"))
        return self

    def predict(
        self,
        y_pred: Sequence[float] | np.ndarray | pd.Series,
    ) -> pd.DataFrame:
        """Return non-negative interval bounds around point predictions.

        For default ``alphas=(0.20, 0.10)``, columns are:
        ``pred_lower_80``, ``pred_upper_80``, ``pred_lower_90``, ``pred_upper_90``.
        """
        if not self.quantiles_:
            raise RuntimeError("SplitConformalInterval must be fitted before calling predict().")

        preds = np.clip(np.asarray(y_pred, dtype=float), 0.0, None)
        if preds.ndim != 1:
            raise ValueError(f"y_pred must be 1D, got shape {preds.shape}.")

        out: dict[str, np.ndarray] = {}
        for alpha in self.alphas:
            pct = int(round((1.0 - alpha) * 100))
            q = self.quantiles_[alpha]
            lower = np.clip(preds - q, 0.0, None)
            upper = preds + q
            out[f"pred_lower_{pct}"] = lower
            out[f"pred_upper_{pct}"] = upper

        return pd.DataFrame(out)


class AdaptiveConformalInterval:
    """Online Adaptive Conformal Inference (ACI / EnbPI-style) interval predictor.

    Sequentially updates the effective miscoverage level ``alpha_t`` after each
    observed actual:

        alpha_{t+1} = clip(alpha_t + gamma * (alpha - err_t), 0.005, 0.5)

    where ``err_t = 1`` if ``y_true`` falls outside the issued interval and ``0``
    otherwise, while maintaining a rolling window of recent absolute residuals.
    """

    def __init__(
        self,
        alpha: float = 0.10,
        gamma: float = 0.05,
        window: int = 168,
        alpha_min: float = 0.005,
        alpha_max: float = 0.5,
    ) -> None:
        if not (0.0 < alpha < 1.0):
            raise ValueError(f"alpha must be strictly in (0, 1), got {alpha!r}.")
        if gamma < 0.0:
            raise ValueError(f"gamma must be >= 0, got {gamma!r}.")
        if window < 1:
            raise ValueError(f"window must be >= 1, got {window!r}.")
        if not (0.0 < alpha_min < alpha_max < 1.0):
            raise ValueError(
                f"Expected 0 < alpha_min < alpha_max < 1, got ({alpha_min}, {alpha_max})."
            )

        self.alpha = float(alpha)
        self.gamma = float(gamma)
        self.window = int(window)
        self.alpha_min = float(alpha_min)
        self.alpha_max = float(alpha_max)

        self.alpha_t: float = float(alpha)
        self.residuals_: deque[float] = deque(maxlen=self.window)

    def fit(
        self,
        y_true: Sequence[float] | np.ndarray | pd.Series,
        y_pred: Sequence[float] | np.ndarray | pd.Series,
    ) -> AdaptiveConformalInterval:
        """Seed the rolling residual buffer with an initial calibration fold."""
        yt = np.asarray(y_true, dtype=float)
        yp = np.asarray(y_pred, dtype=float)
        if yt.ndim != 1 or yp.ndim != 1 or yt.shape != yp.shape:
            raise ValueError(
                f"y_true and y_pred must be 1D arrays of equal length, got {yt.shape} and {yp.shape}."
            )
        mask = np.isfinite(yt) & np.isfinite(yp)
        residuals = np.abs(yt[mask] - yp[mask])
        self.residuals_.clear()
        for r in residuals[-self.window :]:
            self.residuals_.append(float(r))
        self.alpha_t = float(self.alpha)
        return self

    def current_radius(self) -> float:
        """Return the current half-width quantile from the rolling residual window."""
        if not self.residuals_:
            return 0.0
        arr = np.asarray(self.residuals_, dtype=float)
        q_level = float(np.clip(1.0 - self.alpha_t, 0.0, 1.0))
        return float(np.quantile(arr, q_level, method="higher"))

    def predict_one(self, y_pred: float) -> tuple[float, float]:
        """Compute non-negative ``(lower, upper)`` bounds for a single point prediction."""
        pred = max(0.0, float(y_pred))
        radius = self.current_radius()
        lower = max(0.0, pred - radius)
        upper = pred + radius
        return lower, upper

    def update(self, y_true: float, y_pred: float) -> dict[str, float]:
        """Issue causal interval for ``y_pred``, observe ``y_true``, and update ``alpha_t``."""
        pred = max(0.0, float(y_pred))
        true_val = float(y_true)
        radius = self.current_radius()
        lower = max(0.0, pred - radius)
        upper = pred + radius

        err_t = 0.0 if (lower <= true_val <= upper) else 1.0
        alpha_used = self.alpha_t
        self.alpha_t = float(
            np.clip(
                self.alpha_t + self.gamma * (self.alpha - err_t),
                self.alpha_min,
                self.alpha_max,
            )
        )
        if np.isfinite(true_val) and np.isfinite(pred):
            self.residuals_.append(abs(true_val - pred))

        return {
            "pred_lower": lower,
            "pred_upper": upper,
            "radius": radius,
            "err_t": err_t,
            "alpha_used": alpha_used,
            "alpha_t": self.alpha_t,
        }

    def predict_and_update_batch(
        self,
        y_true: Sequence[float] | np.ndarray | pd.Series,
        y_pred: Sequence[float] | np.ndarray | pd.Series,
    ) -> pd.DataFrame:
        """Run online causal prediction and ACI updates sequentially over a series."""
        yt = np.asarray(y_true, dtype=float)
        yp = np.asarray(y_pred, dtype=float)
        if yt.ndim != 1 or yp.ndim != 1 or yt.shape != yp.shape:
            raise ValueError(
                f"y_true and y_pred must be 1D arrays of equal length, got {yt.shape} and {yp.shape}."
            )

        rows: list[dict[str, float]] = []
        for t_val, p_val in zip(yt, yp, strict=True):
            step = self.update(float(t_val), float(p_val))
            step["y_true"] = float(t_val)
            step["y_pred"] = max(0.0, float(p_val))
            rows.append(step)

        return pd.DataFrame(rows)


def compute_interval_coverage(
    y_true: Sequence[float] | np.ndarray | pd.Series,
    lower: Sequence[float] | np.ndarray | pd.Series,
    upper: Sequence[float] | np.ndarray | pd.Series,
) -> dict[str, float]:
    """Compute empirical interval coverage and mean interval width."""
    yt = np.asarray(y_true, dtype=float)
    lo = np.asarray(lower, dtype=float)
    hi = np.asarray(upper, dtype=float)
    if not (yt.ndim == lo.ndim == hi.ndim == 1 and yt.shape == lo.shape == hi.shape):
        raise ValueError(
            f"y_true, lower, and upper must be 1D arrays of equal length, "
            f"got {yt.shape}, {lo.shape}, {hi.shape}."
        )
    mask = np.isfinite(yt) & np.isfinite(lo) & np.isfinite(hi)
    if not np.any(mask):
        return {"empirical_coverage": float("nan"), "mean_width": float("nan")}

    covered = (yt[mask] >= lo[mask]) & (yt[mask] <= hi[mask])
    widths = hi[mask] - lo[mask]
    return {
        "empirical_coverage": float(np.mean(covered)),
        "mean_width": float(np.mean(widths)),
    }
