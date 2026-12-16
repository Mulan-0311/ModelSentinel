import pandas as pd
import pytest

from src.data.validation import (
    ValidationError,
    align_frames,
    validate_evaluation_data,
    validate_predictions,
)


def test_valid_classification_data_passes():
    df = pd.DataFrame({"row_id": ["r1", "r2"], "target": ["a", "b"], "segment": ["x", "y"]})
    out = validate_evaluation_data(df, "classification")
    assert out["row_id"].tolist() == ["r1", "r2"]
    assert out["target"].tolist() == ["a", "b"]


def test_missing_column_is_rejected():
    df = pd.DataFrame({"row_id": ["r1"], "label": ["a"]})
    with pytest.raises(ValidationError) as exc:
        validate_evaluation_data(df, "classification")
    assert "target" in str(exc.value)


def test_duplicate_row_ids_are_rejected():
    df = pd.DataFrame({"row_id": ["r1", "r1"], "target": [1, 2]})
    with pytest.raises(ValidationError) as exc:
        validate_evaluation_data(df, "regression")
    assert "duplicate" in str(exc.value).lower()


def test_missing_and_non_numeric_targets_are_rejected():
    df = pd.DataFrame({"row_id": ["r1", "r2"], "target": [1.0, None]})
    with pytest.raises(ValidationError) as exc:
        validate_evaluation_data(df, "regression")
    assert "empty target" in str(exc.value)

    df = pd.DataFrame({"row_id": ["r1"], "target": ["not-a-number"]})
    with pytest.raises(ValidationError) as exc:
        validate_evaluation_data(df, "regression")
    assert "not numeric" in str(exc.value)


def test_missing_prediction_is_rejected():
    df = pd.DataFrame({"row_id": ["r1", "r2"], "prediction": ["a", None]})
    with pytest.raises(ValidationError) as exc:
        validate_predictions(df, "classification", "baseline_predictions")
    assert "baseline_predictions" in str(exc.value)
    assert "empty prediction" in str(exc.value)


def test_align_handles_different_row_order():
    truth = validate_evaluation_data(pd.DataFrame({"row_id": ["r1", "r2", "r3"], "target": ["a", "b", "a"]}), "classification")
    base = validate_predictions(pd.DataFrame({"row_id": ["r3", "r1", "r2"], "prediction": ["a", "a", "b"]}), "classification", "b")
    cand = validate_predictions(pd.DataFrame({"row_id": ["r2", "r3", "r1"], "prediction": ["a", "a", "a"]}), "classification", "c")
    merged = align_frames(truth, base, cand)
    assert merged["row_id"].tolist() == ["r1", "r2", "r3"]
    assert merged["baseline_pred"].tolist() == ["a", "b", "a"]
    assert merged["candidate_pred"].tolist() == ["a", "a", "a"]


def test_align_rejects_missing_or_extra_ids():
    truth = validate_evaluation_data(pd.DataFrame({"row_id": ["r1", "r2"], "target": ["a", "b"]}), "classification")
    base = validate_predictions(pd.DataFrame({"row_id": ["r1"], "prediction": ["a"]}), "classification", "baseline_predictions")
    cand = validate_predictions(pd.DataFrame({"row_id": ["r1", "r2", "r3"], "prediction": ["a", "b", "a"]}), "classification", "candidate_predictions")
    with pytest.raises(ValidationError) as exc:
        align_frames(truth, base, cand)
    message = str(exc.value)
    assert "baseline_predictions: missing 1 row_id" in message
    assert "candidate_predictions: 1 row_id" in message
