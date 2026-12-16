"""Dataset import endpoints."""
from __future__ import annotations

import json
from io import BytesIO

import pandas as pd
from fastapi import APIRouter, File, Form, HTTPException, UploadFile

from backend.schemas.datasets import DatasetOut, DatasetPreview
from database import models
from src.data.importer import MAX_UPLOAD_BYTES, import_dataset
from src.data.validation import ValidationError

router = APIRouter(prefix="/datasets", tags=["datasets"])


@router.post("/import", response_model=DatasetOut, status_code=201)
async def import_dataset_endpoint(
    project_id: int = Form(...),
    file: UploadFile = File(...),
    row_id_column: str = Form("row_id"),
    target_column: str = Form("target"),
) -> dict:
    project = models.get_project(project_id)
    if not project:
        raise HTTPException(status_code=404, detail=f"Project {project_id} was not found.")

    content = await file.read(MAX_UPLOAD_BYTES + 1)
    try:
        imported = import_dataset(
            content,
            file.filename or "",
            project["task_type"],
            row_id_column=row_id_column,
            target_column=target_column,
        )
    except ValidationError as exc:
        raise HTTPException(status_code=422, detail=exc.errors) from exc

    dataset_id = models.save_dataset(project["id"], imported)
    return models.get_dataset(dataset_id)


@router.get("", response_model=list[DatasetOut])
def list_datasets(project_id: int | None = None) -> list[dict]:
    return models.list_datasets(project_id)


@router.get("/{dataset_id}", response_model=DatasetOut)
def get_dataset(dataset_id: int) -> dict:
    dataset = models.get_dataset(dataset_id)
    if not dataset:
        raise HTTPException(status_code=404, detail=f"Dataset {dataset_id} was not found.")
    return dataset


@router.get("/{dataset_id}/preview", response_model=DatasetPreview)
def preview_dataset(dataset_id: int, limit: int = 5) -> dict:
    dataset = models.get_dataset(dataset_id)
    if not dataset:
        raise HTTPException(status_code=404, detail=f"Dataset {dataset_id} was not found.")
    content = models.get_dataset_content(dataset_id)
    if content is None:
        raise HTTPException(status_code=404, detail=f"Dataset {dataset_id} has no stored content.")
    limit = max(1, min(limit, 20))
    try:
        df = pd.read_csv(BytesIO(content), dtype={"row_id": str})
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=422, detail=f"Dataset {dataset_id}: could not read CSV ({exc}).") from exc
    return {
        "dataset_id": dataset_id,
        "filename": dataset["filename"],
        "columns": [str(c) for c in df.columns],
        "rows": json.loads(df.head(limit).to_json(orient="records")),
        "total_rows": int(dataset["row_count"]),
    }
