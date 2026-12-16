import math

import pytest

from src.metrics.regression import (
    compute_regression_metrics,
    regression_degradation_intervals,
    residual_summary,
)


def test_hand_calculated_example():
    # Errors: 0, 0, -1 -> MAE = 1/3, RMSE = sqrt(1/3)
    # R2 = 1 - SSE/SST = 1 - 1/2 = 0.5
    m = compute_regression_metrics([1, 2, 3], [1, 2, 4])
    assert m["mae"] == pytest.approx(1 / 3)
    assert m["rmse"] == pytest.approx(math.sqrt(1 / 3))
    assert m["r2"] == pytest.approx(0.5)


def test_r2_is_none_for_constant_target():
    m = compute_regression_metrics([5, 5, 5], [5, 4, 6])
    assert m["r2"] is None
    assert m["mae"] == pytest.approx(2 / 3)


def test_residual_summary():
    s = residual_summary([10, 20], [9, 24])
    assert s["mean_residual"] == pytest.approx(-1.5)
    assert s["max_abs_error"] == pytest.approx(4.0)


def test_regression_intervals_skip_undefined_bootstrap_r2_samples():
    intervals = regression_degradation_intervals(
        [1, 2, 4, 8],
        [1, 2, 4, 8],
        [1, 3, 4, 10],
        n_resamples=100,
    )

    assert intervals["mae"]["valid_resamples"] == 100
    assert intervals["mae"]["lower"] >= 0
    assert intervals["mae"]["upper"] > 0
    assert 0 < intervals["r2"]["valid_resamples"] <= 100
