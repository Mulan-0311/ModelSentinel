"""Pydantic schemas for dataset endpoints."""
from __future__ import annotations

from pydantic import BaseModel


class DatasetOut(BaseModel):
    id: int
    project_id: int
    project_name: str | None = None
    task_type: str | None = None
    filename: str
    checksum: str
    row_count: int
    columns: list[str]
    created_at: str


class DatasetPreview(BaseModel):
    dataset_id: int
    filename: str
    columns: list[str]
    rows: list[dict]
    total_rows: int
