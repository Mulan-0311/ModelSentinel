import pytest

from src.metrics.classification import (
    classification_degradation_intervals,
    compute_classification_metrics,
    confusion,
)


def test_perfect_predictions():
    m = compute_classification_metrics(["a", "b", "a"], ["a", "b", "a"])
    assert m["accuracy"] == 1.0
    assert m["precision"] == 1.0
    assert m["recall"] == 1.0
    assert m["macro_f1"] == 1.0


def test_hand_calculated_binary_example():
    # Class a: tp=1, fp=0, fn=1 -> P=1.0, R=0.5, F1=2/3
    # Class b: tp=2, fp=1, fn=0 -> P=2/3, R=1.0, F1=0.8
    y_true = ["a", "a", "b", "b"]
    y_pred = ["a", "b", "b", "b"]
    m = compute_classification_metrics(y_true, y_pred)
    assert m["accuracy"] == pytest.approx(0.75)
    assert m["precision"] == pytest.approx((1.0 + 2 / 3) / 2)
    assert m["recall"] == pytest.approx((0.5 + 1.0) / 2)
    assert m["macro_f1"] == pytest.approx((2 / 3 + 0.8) / 2)


def test_confusion_matrix_counts():
    cm = confusion(["a", "a", "b"], ["a", "b", "b"])
    assert cm["labels"] == ["a", "b"]
    assert cm["matrix"] == [[1, 1], [0, 1]]


def test_empty_input_is_rejected():
    with pytest.raises(ValueError):
        compute_classification_metrics([], [])


def test_classification_intervals_keep_full_label_set_and_measure_degradation():
    intervals = classification_degradation_intervals(
        ["a", "a", "b", "b"],
        ["a", "a", "b", "b"],
        ["a", "b", "b", "b"],
        n_resamples=100,
    )

    assert intervals["macro_f1"]["valid_resamples"] == 100
    assert intervals["macro_f1"]["lower"] >= 0
    assert intervals["macro_f1"]["upper"] > 0
