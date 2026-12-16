"""Evaluation service: validate inputs, calculate metrics, apply rules, build diagnostics."""
from __future__ import annotations

import pandas as pd

from src.comparison.delta import compute_deltas
from src.data.validation import (
    CLASSIFICATION,
    REGRESSION,
    align_frames,
    validate_evaluation_data,
    validate_predictions,
    validate_task_type,
)
from src.detection.rules import RegressionRule, decide, default_rules, evaluate_rule
from src.diagnostics.errors import build_diagnostics
from src.metrics.classification import (
    classification_degradation_intervals,
    compute_classification_metrics,
)
from src.metrics.regression import (
    compute_regression_metrics,
    regression_degradation_intervals,
)

DEFAULT_MIN_ROWS = 20


def _metrics_for(df: pd.DataFrame, pred_col: str, task_type: str) -> dict:
    if task_type == CLASSIFICATION:
        return compute_classification_metrics(df["y_true"], df[pred_col])
    return compute_regression_metrics(df["y_true"], df[pred_col])


def run_evaluation(
    eval_df: pd.DataFrame,
    baseline_df: pd.DataFrame,
    candidate_df: pd.DataFrame,
    task_type: str,
    rules: list[RegressionRule] | None = None,
    min_rows: int = DEFAULT_MIN_ROWS,
) -> dict:
    """Run a full baseline-versus-candidate evaluation and return the result dict."""
    validate_task_type(task_type)
    eval_clean = validate_evaluation_data(eval_df, task_type)
    base_clean = validate_predictions(baseline_df, task_type, "baseline_predictions")
    cand_clean = validate_predictions(candidate_df, task_type, "candidate_predictions")
    merged = align_frames(eval_clean, base_clean, cand_clean)

    rules = list(rules) if rules is not None else default_rules(task_type)
    n_rows = int(len(merged))

    baseline_metrics = _metrics_for(merged, "baseline_pred", task_type)
    candidate_metrics = _metrics_for(merged, "candidate_pred", task_type)
    deltas = compute_deltas(baseline_metrics, candidate_metrics)
    if task_type == CLASSIFICATION:
        confidence_intervals = classification_degradation_intervals(
            merged["y_true"], merged["baseline_pred"], merged["candidate_pred"]
        )
    else:
        confidence_intervals = regression_degradation_intervals(
            merged["y_true"], merged["baseline_pred"], merged["candidate_pred"]
        )
    for metric_name, interval in confidence_intervals.items():
        deltas[metric_name]["confidence_interval"] = interval

    rule_results = [evaluate_rule(rule, deltas, n_rows) for rule in rules]
    calculated = sum(1 for r in rule_results if r["enabled"] and r["available"])
    decision, reasons = decide(rule_results, n_rows, min_rows, calculated)
    diagnostics = build_diagnostics(merged, task_type)

    return {
        "task_type": task_type,
        "n_rows": n_rows,
        "min_rows": int(min_rows),
        "baseline_metrics": baseline_metrics,
        "candidate_metrics": candidate_metrics,
        "metrics": deltas,
        "rules": rule_results,
        "decision": decision,
        "reasons": reasons,
        "diagnostics": diagnostics,
    }
