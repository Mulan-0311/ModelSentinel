import pytest

from src.metrics.uncertainty import paired_bootstrap_degradation_intervals


def _mean_absolute_error(y_true, y_pred):
    return {"mae": sum(abs(true - pred) for true, pred in zip(y_true, y_pred)) / len(y_true)}


def test_paired_bootstrap_interval_is_deterministic_and_direction_adjusted():
    kwargs = {
        "y_true": [1, 2, 3, 4],
        "baseline_predictions": [1, 2, 3, 4],
        "candidate_predictions": [2, 2, 3, 5],
        "metric_function": _mean_absolute_error,
        "directions": {"mae": "lower_is_better"},
        "n_resamples": 50,
        "seed": 12,
    }

    first = paired_bootstrap_degradation_intervals(**kwargs)["mae"]
    second = paired_bootstrap_degradation_intervals(**kwargs)["mae"]

    assert first == second
    assert first["method"] == "paired_bootstrap_percentile"
    assert first["confidence_level"] == 0.95
    assert first["lower"] <= 0.5 <= first["upper"]
    assert first["valid_resamples"] == 50
    assert first["seed"] == 12


def test_bootstrap_returns_unavailable_interval_when_too_few_rows():
    intervals = paired_bootstrap_degradation_intervals(
        [1], [1], [2], _mean_absolute_error, {"mae": "lower_is_better"}, n_resamples=5
    )

    assert intervals["mae"]["lower"] is None
    assert intervals["mae"]["upper"] is None
    assert intervals["mae"]["valid_resamples"] == 0


@pytest.mark.parametrize(
    "kwargs",
    [
        {"y_true": [1, 2], "baseline_predictions": [1], "candidate_predictions": [1, 2]},
        {"y_true": [1, 2], "baseline_predictions": [1, 2], "candidate_predictions": [1, 2], "confidence_level": 1},
        {"y_true": [1, 2], "baseline_predictions": [1, 2], "candidate_predictions": [1, 2], "n_resamples": 0},
    ],
)
def test_bootstrap_rejects_invalid_inputs(kwargs):
    params = {
        "y_true": [1, 2],
        "baseline_predictions": [1, 2],
        "candidate_predictions": [1, 2],
        "metric_function": _mean_absolute_error,
        "directions": {"mae": "lower_is_better"},
    }
    params.update(kwargs)

    with pytest.raises(ValueError):
        paired_bootstrap_degradation_intervals(**params)
