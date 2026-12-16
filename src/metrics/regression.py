"""Regression metrics for numeric targets."""
from __future__ import annotations

import math

import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from src.metrics.uncertainty import paired_bootstrap_degradation_intervals


def compute_regression_metrics(y_true, y_pred) -> dict[str, float | None]:
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    if y_true.size == 0:
        raise ValueError("Cannot compute regression metrics on an empty set.")
    mae = float(mean_absolute_error(y_true, y_pred))
    rmse = float(math.sqrt(mean_squared_error(y_true, y_pred)))
    # R2 is undefined for fewer than 2 rows or a constant target.
    if y_true.size < 2 or float(np.var(y_true)) == 0.0:
        r2 = None
    else:
        r2 = float(r2_score(y_true, y_pred))
    return {"mae": mae, "rmse": rmse, "r2": r2}


def regression_degradation_intervals(
    y_true,
    baseline_pred,
    candidate_pred,
    *,
    confidence_level: float = 0.95,
    n_resamples: int = 1000,
    seed: int = 0,
) -> dict[str, dict]:
    """Estimate paired bootstrap intervals for regression metric degradation."""
    return paired_bootstrap_degradation_intervals(
        y_true,
        baseline_pred,
        candidate_pred,
        compute_regression_metrics,
        {
            "mae": "lower_is_better",
            "rmse": "lower_is_better",
            "r2": "higher_is_better",
        },
        confidence_level=confidence_level,
        n_resamples=n_resamples,
        seed=seed,
    )


def residual_summary(y_true, y_pred) -> dict[str, float]:
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    residuals = y_true - y_pred
    return {
        "mean_residual": float(np.mean(residuals)),
        "max_abs_error": float(np.max(np.abs(residuals))),
        "mean_abs_error": float(np.mean(np.abs(residuals))),
    }
