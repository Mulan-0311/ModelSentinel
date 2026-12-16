"""Paired bootstrap confidence intervals for baseline/candidate metric changes."""
from __future__ import annotations

from collections.abc import Callable, Sequence

import numpy as np

MetricFunction = Callable[[np.ndarray, np.ndarray], dict[str, float | None]]


def paired_bootstrap_degradation_intervals(
    y_true: Sequence,
    baseline_predictions: Sequence,
    candidate_predictions: Sequence,
    metric_function: MetricFunction,
    directions: dict[str, str],
    *,
    confidence_level: float = 0.95,
    n_resamples: int = 1000,
    seed: int = 0,
) -> dict[str, dict]:
    """Estimate percentile intervals for paired, direction-adjusted metric degradation."""
    truth = np.asarray(y_true)
    baseline = np.asarray(baseline_predictions)
    candidate = np.asarray(candidate_predictions)
    if not (len(truth) == len(baseline) == len(candidate)):
        raise ValueError("Targets and both prediction arrays must have equal lengths.")
    if not 0 < confidence_level < 1:
        raise ValueError("confidence_level must be between 0 and 1.")
    if n_resamples < 1:
        raise ValueError("n_resamples must be at least 1.")
    if any(direction not in ("higher_is_better", "lower_is_better") for direction in directions.values()):
        raise ValueError("Metric directions must be 'higher_is_better' or 'lower_is_better'.")

    estimates: dict[str, list[float]] = {name: [] for name in directions}
    if len(truth) >= 2:
        rng = np.random.default_rng(seed)
        for _ in range(n_resamples):
            indices = rng.integers(0, len(truth), size=len(truth))
            baseline_metrics = metric_function(truth[indices], baseline[indices])
            candidate_metrics = metric_function(truth[indices], candidate[indices])
            for name, direction in directions.items():
                baseline_value = baseline_metrics.get(name)
                candidate_value = candidate_metrics.get(name)
                if baseline_value is None or candidate_value is None:
                    continue
                if not np.isfinite(baseline_value) or not np.isfinite(candidate_value):
                    continue
                degradation = (
                    baseline_value - candidate_value
                    if direction == "higher_is_better"
                    else candidate_value - baseline_value
                )
                estimates[name].append(float(degradation))

    alpha = (1 - confidence_level) / 2
    intervals: dict[str, dict] = {}
    for name, values in estimates.items():
        lower = upper = None
        if len(values) >= 2:
            lower, upper = (float(value) for value in np.quantile(values, [alpha, 1 - alpha]))
        intervals[name] = {
            "method": "paired_bootstrap_percentile",
            "confidence_level": confidence_level,
            "lower": lower,
            "upper": upper,
            "valid_resamples": len(values),
            "total_resamples": n_resamples,
            "seed": seed,
        }
    return intervals
