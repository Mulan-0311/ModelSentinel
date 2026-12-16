"""Classification metrics. Precision, recall and F1 are macro-averaged."""
from __future__ import annotations

from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score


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


def confusion(y_true, y_pred, labels: list[str] | None = None) -> dict:
    y_true = [str(v) for v in y_true]
    y_pred = [str(v) for v in y_pred]
    labels = labels or sorted_labels(y_true, y_pred)
    matrix = confusion_matrix(y_true, y_pred, labels=labels)
    return {"labels": labels, "matrix": [[int(v) for v in row] for row in matrix]}
