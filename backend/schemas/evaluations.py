"""Pydantic schemas for evaluation and validation endpoints."""
from __future__ import annotations

from pydantic import BaseModel


class ValidationResponse(BaseModel):
    valid: bool
    task_type: str
    rows: int
    columns: list[str]
    errors: list[str]


class RuleInput(BaseModel):
    metric_name: str
    threshold: float
    threshold_type: str = "absolute"
    enabled: bool = True
    direction: str | None = None


class ConfidenceInterval(BaseModel):
    method: str
    confidence_level: float
    lower: float | None
    upper: float | None
    valid_resamples: int
    total_resamples: int
    seed: int


class MetricDelta(BaseModel):
    baseline: float | None
    candidate: float | None
    delta: float | None
    pct_change: float | None
    direction: str
    improved: bool | None
    note: str | None = None
    confidence_interval: ConfidenceInterval | None = None


class RuleResult(BaseModel):
    metric_name: str
    direction: str
    threshold_type: str
    threshold: float
    enabled: bool
    breached: bool
    available: bool = True
    baseline: float | None = None
    candidate: float | None = None
    degradation: float | None = None
    observed: float | None = None
    reason: str


class EvaluationOut(BaseModel):
    run_id: int
    project_id: int
    project_name: str
    task_type: str
    baseline_name: str
    candidate_name: str
    dataset_filename: str | None = None
    dataset_id: int | None = None
    status: str
    decision: str
    n_rows: int
    min_rows: int
    created_at: str
    baseline_metrics: dict[str, float | None]
    candidate_metrics: dict[str, float | None]
    metrics: dict[str, MetricDelta]
    rules: list[RuleResult]
    reasons: list[str]
    diagnostics: dict
