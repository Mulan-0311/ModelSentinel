"""Import a ground-truth CSV dataset from raw bytes into a validated table."""
from __future__ import annotations

import hashlib
from io import BytesIO

import pandas as pd

from src.data.validation import ValidationError, validate_evaluation_data, validate_task_type

MAX_UPLOAD_BYTES = 5 * 1024 * 1024  # 5 MB per CSV file


def import_dataset(
    content: bytes,
    filename: str,
    task_type: str,
    row_id_column: str = "row_id",
    target_column: str = "target",
) -> dict:
    """Parse, map columns and validate a dataset CSV.

    Returns a dict with the cleaned frame, canonical CSV bytes and metadata.
    Raises ValidationError when the file or its content is not valid.
    """
    validate_task_type(task_type)
    name = (filename or "").strip()
    if not name.lower().endswith(".csv"):
        raise ValidationError(["dataset: only .csv files are accepted."])
    if not content:
        raise ValidationError(["dataset: the file is empty."])
    if len(content) > MAX_UPLOAD_BYTES:
        raise ValidationError(
            [f"dataset: file is larger than {MAX_UPLOAD_BYTES // (1024 * 1024)} MB."]
        )
    if b"\x00" in content:
        raise ValidationError(["dataset: file content is not a text CSV file."])
    try:
        # Keep row IDs as text so values like "001" are not turned into 1.
        df = pd.read_csv(BytesIO(content), dtype={(row_id_column or ""): str})
    except Exception as exc:  # noqa: BLE001 - any parser error is a user input problem
        raise ValidationError([f"dataset: could not read CSV ({exc})."]) from exc

    mapping: dict[str, str] = {}
    errors: list[str] = []
    for source, canonical in ((row_id_column, "row_id"), (target_column, "target")):
        source = (source or "").strip()
        if not source:
            errors.append(f"dataset: {canonical} column name must not be blank.")
        elif source in mapping and mapping[source] != canonical:
            errors.append(
                f"dataset: row_id and target cannot both map to column {source!r}."
            )
        elif source not in df.columns:
            available = ", ".join(str(c) for c in df.columns) or "(none)"
            errors.append(
                f"dataset: column {source!r} was not found. Available columns: {available}."
            )
        else:
            mapping[source] = canonical
    if errors:
        raise ValidationError(errors)

    renamed = df.rename(columns=mapping)
    cleaned = validate_evaluation_data(renamed, task_type)

    canonical_bytes = cleaned.to_csv(index=False).encode("utf-8")
    return {
        "frame": cleaned,
        "filename": name,
        "checksum": hashlib.sha256(content).hexdigest(),
        "row_count": int(len(cleaned)),
        "columns": [str(c) for c in cleaned.columns],
        "content": canonical_bytes,
    }
