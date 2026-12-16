import math

import pytest

from src.metrics.regression import compute_regression_metrics, residual_summary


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
