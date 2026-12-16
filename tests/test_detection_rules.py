import pytest

from src.detection.rules import (
    INCONCLUSIVE,
    PASS,
    REGRESSION,
    RegressionRule,
    decide,
    default_rules,
    evaluate_rule,
)


def _deltas(metric, base, cand):
    from src.comparison.delta import compute_deltas

    return compute_deltas({metric: base}, {metric: cand})


def test_drop_exactly_at_threshold_is_pass():
    rule = RegressionRule("macro_f1", 0.03, "absolute")
    result = evaluate_rule(rule, _deltas("macro_f1", 0.90, 0.87), 100)
    assert result["breached"] is False
    assert result["observed"] == pytest.approx(0.03)


def test_drop_above_threshold_is_regression():
    rule = RegressionRule("macro_f1", 0.03, "absolute")
    result = evaluate_rule(rule, _deltas("macro_f1", 0.90, 0.869), 100)
    assert result["breached"] is True
    assert result["observed"] == pytest.approx(0.031)


def test_improvement_is_never_a_regression():
    rule = RegressionRule("macro_f1", 0.03, "absolute")
    result = evaluate_rule(rule, _deltas("macro_f1", 0.80, 0.95), 100)
    assert result["breached"] is False
    assert result["observed"] == 0.0


def test_percentage_threshold_for_lower_is_better_metric():
    rule = RegressionRule("mae", 0.10, "percentage")
    at_limit = evaluate_rule(rule, _deltas("mae", 50000, 55000), 100)
    assert at_limit["breached"] is False
    above = evaluate_rule(rule, _deltas("mae", 50000, 55001), 100)
    assert above["breached"] is True
    assert above["observed"] == pytest.approx(0.10002)


def test_percentage_threshold_when_baseline_metric_is_zero():
    rule = RegressionRule("mae", 0.10, "percentage")
    result = evaluate_rule(rule, _deltas("mae", 0.0, 1.0), 100)
    assert result["breached"] is True
    assert result["observed"] is None


def test_unknown_metric_and_negative_threshold_are_rejected():
    with pytest.raises(ValueError):
        RegressionRule("not_a_metric", 0.1)
    with pytest.raises(ValueError):
        RegressionRule("mae", -0.1)


def test_decision_regression_and_pass():
    rule = RegressionRule("macro_f1", 0.03, "absolute")
    failed = [evaluate_rule(rule, _deltas("macro_f1", 0.90, 0.80), 100)]
    assert decide(failed, 100, 20, 1)[0] == REGRESSION
    passed = [evaluate_rule(rule, _deltas("macro_f1", 0.90, 0.89), 100)]
    assert decide(passed, 100, 20, 1)[0] == PASS


def test_small_sample_is_inconclusive_even_if_rule_breached():
    rule = RegressionRule("macro_f1", 0.03, "absolute")
    failed = [evaluate_rule(rule, _deltas("macro_f1", 0.90, 0.70), 10)]
    decision, reasons = decide(failed, 10, 20, 1)
    assert decision == INCONCLUSIVE
    assert "at least 20" in reasons[0]


def test_disabled_rules_are_inconclusive():
    rule = RegressionRule("macro_f1", 0.03, "absolute", enabled=False)
    results = [evaluate_rule(rule, _deltas("macro_f1", 0.90, 0.80), 100)]
    assert decide(results, 100, 20, 0)[0] == INCONCLUSIVE


def test_default_rules_follow_prd_examples():
    cls = default_rules("classification")[0]
    assert (cls.metric_name, cls.threshold, cls.threshold_type) == ("macro_f1", 0.03, "absolute")
    reg = default_rules("regression")[0]
    assert (reg.metric_name, reg.threshold, reg.threshold_type) == ("mae", 0.10, "percentage")
