import pandas as pd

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
