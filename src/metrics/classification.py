"""Classification metrics. Precision, recall and F1 are macro-averaged."""
from __future__ import annotations

from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score

from src.metrics.uncertainty import paired_bootstrap_degradation_intervals


def sorted_labels(y_true, y_pred) -> list[str]:
    return sorted({str(v) for v in y_true} | {str(v) for v in y_pred})


def compute_classification_metrics(y_true, y_pred, labels: list[str] | None = None) -> dict[str, float]:
    y_true = [str(v) for v in y_true]
    y_pred = [str(v) for v in y_pred]
    if not y_true:
        raise ValueError("Cannot compute classification metrics on an empty set.")
    labels = labels or sorted_labels(y_true, y_pred)
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)),
        "macro_f1": float(f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)),
    }


def classification_degradation_intervals(
    y_true,
    baseline_pred,
    candidate_pred,
    *,
    confidence_level: float = 0.95,
    n_resamples: int = 1000,
    seed: int = 0,
) -> dict[str, dict]:
    """Estimate paired bootstrap intervals using the full evaluation label set."""
    labels = sorted_labels(y_true, list(baseline_pred) + list(candidate_pred))
    return paired_bootstrap_degradation_intervals(
        y_true,
        baseline_pred,
        candidate_pred,
        lambda truth, pred: compute_classification_metrics(truth, pred, labels=labels),
        {
            "accuracy": "higher_is_better",
            "precision": "higher_is_better",
            "recall": "higher_is_better",
            "macro_f1": "higher_is_better",
        },
        confidence_level=confidence_level,
        n_resamples=n_resamples,
        seed=seed,
    )


def confusion(y_true, y_pred, labels: list[str] | None = None) -> dict:
    y_true = [str(v) for v in y_true]
    y_pred = [str(v) for v in y_pred]
    labels = labels or sorted_labels(y_true, y_pred)
    matrix = confusion_matrix(y_true, y_pred, labels=labels)
    return {"labels": labels, "matrix": [[int(v) for v in row] for row in matrix]}
