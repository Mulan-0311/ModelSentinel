"""Validate uploaded evaluation and prediction CSV files and align them by row_id."""
from __future__ import annotations

import pandas as pd

CLASSIFICATION = "classification"
REGRESSION = "regression"
TASK_TYPES = (CLASSIFICATION, REGRESSION)
MAX_ROWS = 100_000

EVAL_REQUIRED = ["row_id", "target"]
PRED_REQUIRED = ["row_id", "prediction"]


class ValidationError(ValueError):
    """Raised when uploaded data does not meet the documented schema rules."""

    def __init__(self, errors: list[str]):
        self.errors = list(errors)
        super().__init__(" ".join(self.errors))


def _check_row_id(df: pd.DataFrame, name: str, errors: list[str]) -> pd.Series | None:
    if "row_id" not in df.columns:
        return None
    if df["row_id"].isna().any():
        errors.append(f"{name}: {int(df['row_id'].isna().sum())} row(s) have an empty row_id.")
    ids = df["row_id"].astype(str).str.strip()
    dupes = ids[ids.duplicated()].unique().tolist()
    if dupes:
        shown = ", ".join(dupes[:5]) + (" ..." if len(dupes) > 5 else "")
        errors.append(f"{name}: {len(dupes)} duplicate row_id value(s): {shown}.")
    empty = ids[ids == ""]
    if len(empty) and not df["row_id"].isna().any():
        errors.append(f"{name}: {len(empty)} row(s) have an empty row_id.")
    return ids


def _check_common(df: pd.DataFrame, name: str, required: list[str], errors: list[str]) -> None:
    if len(df) == 0:
        errors.append(f"{name}: file has no data rows.")
    if len(df) > MAX_ROWS:
        errors.append(f"{name}: file has {len(df)} rows; the limit is {MAX_ROWS} rows.")
    missing = [c for c in required if c not in df.columns]
    if missing:
        errors.append(
            f"{name}: missing required column(s): {', '.join(missing)}. "
            f"Required columns: {', '.join(required)}."
        )


def validate_task_type(task_type: str) -> None:
    if task_type not in TASK_TYPES:
        raise ValidationError(
            [f"task_type must be one of {', '.join(TASK_TYPES)}; got {task_type!r}."]
        )


def validate_evaluation_data(df: pd.DataFrame, task_type: str) -> pd.DataFrame:
    """Return a cleaned copy of the ground-truth table or raise ValidationError."""
    validate_task_type(task_type)
    errors: list[str] = []
    _check_common(df, "evaluation_data", EVAL_REQUIRED, errors)
    if errors and any("missing required" in e for e in errors):
        raise ValidationError(errors)

    out = df.copy()
    ids = _check_row_id(out, "evaluation_data", errors)

    target = out["target"]
    n_missing = int(target.isna().sum())
    if n_missing:
        errors.append(f"evaluation_data: {n_missing} row(s) have an empty target.")
    if task_type == REGRESSION:
        numeric = pd.to_numeric(target, errors="coerce")
        bad = target.notna() & numeric.isna()
        if bad.any():
            errors.append(
                f"evaluation_data: {int(bad.sum())} target value(s) are not numeric "
                f"(example: {target[bad].iloc[0]!r})."
            )
        out["target"] = numeric
    else:
        text = target.astype("string").str.strip()
        empty = target.notna() & (text == "")
        if empty.any():
            errors.append(f"evaluation_data: {int(empty.sum())} target value(s) are blank.")
        out["target"] = text

    if errors:
        raise ValidationError(errors)
    out["row_id"] = ids
    return out


def validate_predictions(df: pd.DataFrame, task_type: str, name: str) -> pd.DataFrame:
    """Return a cleaned copy of a prediction table or raise ValidationError."""
    validate_task_type(task_type)
    errors: list[str] = []
    _check_common(df, name, PRED_REQUIRED, errors)
    if errors and any("missing required" in e for e in errors):
        raise ValidationError(errors)

    out = df.copy()
    ids = _check_row_id(out, name, errors)

    pred = out["prediction"]
    n_missing = int(pred.isna().sum())
    if n_missing:
        errors.append(f"{name}: {n_missing} row(s) have an empty prediction.")
    if task_type == REGRESSION:
        numeric = pd.to_numeric(pred, errors="coerce")
        bad = pred.notna() & numeric.isna()
        if bad.any():
            errors.append(
                f"{name}: {int(bad.sum())} prediction value(s) are not numeric "
                f"(example: {pred[bad].iloc[0]!r})."
            )
        out["prediction"] = numeric
    else:
        text = pred.astype("string").str.strip()
        empty = pred.notna() & (text == "")
        if empty.any():
            errors.append(f"{name}: {int(empty.sum())} prediction value(s) are blank.")
        out["prediction"] = text

    if errors:
        raise ValidationError(errors)
    out["row_id"] = ids
    return out


def align_frames(
    eval_df: pd.DataFrame,
    baseline_df: pd.DataFrame,
    candidate_df: pd.DataFrame,
) -> pd.DataFrame:
    """Join ground truth with both prediction files on row_id.

    Both prediction files must contain exactly the same row IDs as the
    ground-truth file. Different test populations are rejected, never compared.
    """
    errors: list[str] = []
    truth_ids = set(eval_df["row_id"])
    for name, frame in (("baseline_predictions", baseline_df), ("candidate_predictions", candidate_df)):
        pred_ids = set(frame["row_id"])
        missing = truth_ids - pred_ids
        extra = pred_ids - truth_ids
        if missing:
            sample = ", ".join(sorted(missing)[:5]) + (" ..." if len(missing) > 5 else "")
            errors.append(f"{name}: missing {len(missing)} row_id(s) present in evaluation_data: {sample}.")
        if extra:
            sample = ", ".join(sorted(extra)[:5]) + (" ..." if len(extra) > 5 else "")
            errors.append(f"{name}: {len(extra)} row_id(s) are not in evaluation_data: {sample}.")
    if errors:
        raise ValidationError(errors)

    merged = eval_df.copy()
    merged = merged.rename(columns={"target": "y_true"})
    merged = merged.merge(
        baseline_df[["row_id", "prediction"]].rename(columns={"prediction": "baseline_pred"}),
        on="row_id",
        how="left",
    )
    merged = merged.merge(
        candidate_df[["row_id", "prediction"]].rename(columns={"prediction": "candidate_pred"}),
        on="row_id",
        how="left",
    )
    return merged
