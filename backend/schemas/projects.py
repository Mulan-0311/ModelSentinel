"""Pydantic schemas for project endpoints."""
from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field, field_validator


class ProjectCreate(BaseModel):
    name: str = Field(min_length=1, max_length=120)
    task_type: Literal["classification", "regression"]

    @field_validator("name")
    @classmethod
    def strip_name(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("Project name must not be blank.")
        return value


class ProjectOut(BaseModel):
    id: int
    name: str
    task_type: str
    created_at: str


class EvaluationSummary(BaseModel):
    id: int
    project_id: int
    project_name: str
    task_type: str
    baseline_name: str
    candidate_name: str
    decision: str
    n_rows: int
    created_at: str
