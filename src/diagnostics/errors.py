"""Diagnostics: confusion matrices, residual summaries and sample error rows."""
from __future__ import annotations

import pandas as pd

from src.data.validation import CLASSIFICATION
from src.metrics.classification import confusion
from src.metrics.regression import residual_summary

_SYSTEM_COLUMNS = {"row_id", "y_true", "baseline_pred", "candidate_pred"}


def _segment_columns(df: pd.DataFrame) -> list[str]:
    return [c for c in df.columns if c not in _SYSTEM_COLUMNS]


def _records(df: pd.DataFrame, extra: dict | None = None) -> list[dict]:
    rows: list[dict] = []
    segs = _segment_columns(df)
    for _, row in df.iterrows():
        item = {
            "row_id": str(row["row_id"]),
            "y_true": row["y_true"],
            "baseline_pred": row["baseline_pred"],
            "candidate_pred": row["candidate_pred"],
        }
        if extra:
            for key, col in extra.items():
                item[key] = row[col]
        for seg in segs:
            value = row[seg]
            item[seg] = None if pd.isna(value) else value
        rows.append(item)
    return rows


def build_diagnostics(merged: pd.DataFrame, task_type: str, top_n: int = 10) -> dict:
    if task_type == CLASSIFICATION:
        y_true = merged["y_true"].astype(str).tolist()
        base = merged["baseline_pred"].astype(str).tolist()
        cand = merged["candidate_pred"].astype(str).tolist()
        labels = sorted(set(y_true) | set(base) | set(cand))

        was_correct = [t == b for t, b in zip(y_true, base)]
        now_correct = [t == c for t, c in zip(y_true, cand)]
        merged = merged.copy()
        merged["_was_correct"] = was_correct
        merged["_now_correct"] = now_correct

        new_errors = merged[merged["_was_correct"] & ~merged["_now_correct"]]
        fixed = merged[~merged["_was_correct"] & merged["_now_correct"]]
        still_wrong = merged[~merged["_was_correct"] & ~merged["_now_correct"]]

        base_cm = confusion(y_true, base, labels)
        cand_cm = confusion(y_true, cand, labels)
        return {
            "confusion_matrix": {"labels": labels, "baseline": base_cm["matrix"], "candidate": cand_cm["matrix"]},
            "new_errors": _records(new_errors.head(top_n)),
            "fixed_errors": _records(fixed.head(top_n)),
            "counts": {
                "new_errors": int(len(new_errors)),
                "fixed_errors": int(len(fixed)),
                "still_wrong": int(len(still_wrong)),
                "both_correct": int(sum(w and n for w, n in zip(was_correct, now_correct))),
            },
        }

    true = merged["y_true"].astype(float)
    base_err = (true - merged["baseline_pred"].astype(float)).abs()
    cand_err = (true - merged["candidate_pred"].astype(float)).abs()

    work = merged.copy()
    work["_base_error"] = base_err
    work["_cand_error"] = cand_err
    work["_error_increase"] = cand_err - base_err
    worse = work[work["_error_increase"] > 0].sort_values("_error_increase", ascending=False)

    return {
        "residuals": {
            "baseline": residual_summary(true, merged["baseline_pred"].astype(float)),
            "candidate": residual_summary(true, merged["candidate_pred"].astype(float)),
        },
        "largest_increases": _records(
            worse.head(top_n),
            extra={"baseline_error": "_base_error", "candidate_error": "_cand_error"},
        ),
        "counts": {
            "worse_errors": int((work["_error_increase"] > 0).sum()),
            "better_errors": int((work["_error_increase"] < 0).sum()),
            "same_error": int((work["_error_increase"] == 0).sum()),
        },
    }
