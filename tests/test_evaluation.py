import pandas as pd

from src.detection.rules import RegressionRule
from src.evaluation import run_evaluation


def test_evaluation_includes_intervals_for_every_metric():
    evaluation = pd.DataFrame({"row_id": ["1", "2", "3", "4"], "target": ["a", "a", "b", "b"]})
    baseline = pd.DataFrame({"row_id": ["1", "2", "3", "4"], "prediction": ["a", "a", "b", "b"]})
    candidate = pd.DataFrame({"row_id": ["1", "2", "3", "4"], "prediction": ["a", "b", "b", "b"]})

    result = run_evaluation(evaluation, baseline, candidate, "classification", min_rows=1)

    assert result["decision"] == "REGRESSION"
    for metric in result["metrics"].values():
        interval = metric["confidence_interval"]
        assert interval["method"] == "paired_bootstrap_percentile"
        assert interval["confidence_level"] == 0.95
        assert interval["total_resamples"] == 1000


def test_confidence_interval_does_not_change_configured_rule_decision():
    evaluation = pd.DataFrame({"row_id": ["1", "2", "3", "4"], "target": ["a", "a", "b", "b"]})
    baseline = pd.DataFrame({"row_id": ["1", "2", "3", "4"], "prediction": ["a", "a", "b", "b"]})
    candidate = pd.DataFrame({"row_id": ["1", "2", "3", "4"], "prediction": ["a", "b", "b", "b"]})

    result = run_evaluation(
        evaluation,
        baseline,
        candidate,
        "classification",
        rules=[RegressionRule("accuracy", 0.2)],
        min_rows=1,
    )

    interval = result["metrics"]["accuracy"]["confidence_interval"]
    assert interval["lower"] == 0
    assert interval["upper"] > 0
    assert result["decision"] == "REGRESSION"
