"""Regression metrics for numeric targets."""
from __future__ import annotations

import math

import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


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


def residual_summary(y_true, y_pred) -> dict[str, float]:
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    residuals = y_true - y_pred
    return {
        "mean_residual": float(np.mean(residuals)),
        "max_abs_error": float(np.max(np.abs(residuals))),
        "mean_abs_error": float(np.mean(np.abs(residuals))),
    }
