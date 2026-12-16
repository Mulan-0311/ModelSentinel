"""Dataset validation, evaluation, result, report and history endpoints."""
from __future__ import annotations

import hashlib
import json

import pandas as pd
from fastapi import APIRouter, File, Form, HTTPException, UploadFile
from fastapi.responses import HTMLResponse, JSONResponse, Response

from backend.schemas.evaluations import EvaluationOut, RuleInput, ValidationResponse
from backend.schemas.projects import EvaluationSummary
from database import models
from src.data.importer import MAX_UPLOAD_BYTES
from src.data.validation import (
    ValidationError,
    validate_evaluation_data,
    validate_predictions,
    validate_task_type,
)
from src.detection.rules import RegressionRule
from src.evaluation import DEFAULT_MIN_ROWS, run_evaluation
from src.reports.export import build_json_report, render_html

router = APIRouter(tags=["evaluations"])


async def _read_csv(upload: UploadFile, label: str) -> tuple[pd.DataFrame, bytes]:
    """Read one uploaded CSV. Checks size and real content, not only the file name."""
    filename = (upload.filename or "").lower()
    if not filename.endswith(".csv"):
        raise HTTPException(status_code=422, detail=f"{label}: only .csv files are accepted.")
    content = await upload.read(MAX_UPLOAD_BYTES + 1)
    if not content:
        raise HTTPException(status_code=422, detail=f"{label}: the file is empty.")
    if len(content) > MAX_UPLOAD_BYTES:
        raise HTTPException(
            status_code=413, detail=f"{label}: file is larger than {MAX_UPLOAD_BYTES // (1024 * 1024)} MB."
        )
    if b"\x00" in content:
        raise HTTPException(status_code=422, detail=f"{label}: file content is not a text CSV file.")
    try:
        df = pd.read_csv(pd.io.common.BytesIO(content), dtype={"row_id": str})
    except Exception as exc:  # noqa: BLE001 - any parser error is a user input problem
        raise HTTPException(status_code=422, detail=f"{label}: could not read CSV ({exc}).") from exc
    return df, content


@router.post("/datasets/validate", response_model=ValidationResponse)
async def validate_dataset(
    task_type: str = Form(...),
    file: UploadFile = File(...),
) -> dict:
    try:
        validate_task_type(task_type)
    except ValidationError as exc:
        raise HTTPException(status_code=422, detail=exc.errors) from exc
    df, _ = await _read_csv(file, "file")
    try:
        cleaned = validate_evaluation_data(df, task_type)
    except ValidationError as exc:
        return {"valid": False, "task_type": task_type, "rows": int(len(df)), "columns": list(df.columns), "errors": exc.errors}
    return {"valid": True, "task_type": task_type, "rows": int(len(cleaned)), "columns": list(cleaned.columns), "errors": []}


@router.post("/evaluations", response_model=EvaluationOut, status_code=201)
async def create_evaluation(
    project_id: int = Form(...),
    baseline_name: str = Form("baseline"),
    candidate_name: str = Form("candidate"),
    evaluation_file: UploadFile | None = File(None),
    baseline_file: UploadFile = File(...),
    candidate_file: UploadFile = File(...),
    dataset_id: int | None = Form(None),
    rules_json: str | None = Form(None),
    min_rows: int = Form(DEFAULT_MIN_ROWS),
) -> dict:
    project = models.get_project(project_id)
    if not project:
        raise HTTPException(status_code=404, detail=f"Project {project_id} was not found.")
    if min_rows < 1:
        raise HTTPException(status_code=422, detail="min_rows must be at least 1.")

    rules: list[RegressionRule] | None = None
    if rules_json:
        try:
            parsed = json.loads(rules_json)
            if not isinstance(parsed, list):
                raise ValueError("rules_json must be a JSON list.")
            rules = [
                RegressionRule.from_dict(RuleInput(**item).model_dump())
                for item in parsed
            ]
        except HTTPException:
            raise
        except Exception as exc:  # noqa: BLE001
            raise HTTPException(status_code=422, detail=f"Invalid rules_json: {exc}") from exc

    if dataset_id is not None and evaluation_file is not None:
        raise HTTPException(status_code=422, detail="Provide either evaluation_file or dataset_id, not both.")

    imported_dataset = None
    if dataset_id is not None:
        imported_dataset = models.get_dataset(dataset_id)
        if not imported_dataset:
            raise HTTPException(status_code=404, detail=f"Dataset {dataset_id} was not found.")
        if imported_dataset["project_id"] != project["id"]:
            raise HTTPException(
                status_code=422,
                detail=f"Dataset {dataset_id} does not belong to project {project['id']}.",
            )
        stored = models.get_dataset_content(dataset_id)
        if stored is None:
            raise HTTPException(status_code=422, detail=f"Dataset {dataset_id} has no stored content.")
        try:
            eval_df = pd.read_csv(pd.io.common.BytesIO(stored), dtype={"row_id": str})
        except Exception as exc:  # noqa: BLE001
            raise HTTPException(status_code=422, detail=f"Dataset {dataset_id}: could not read CSV ({exc}).") from exc
        eval_rows = int(imported_dataset["row_count"])
    elif evaluation_file is not None:
        eval_df, eval_bytes = await _read_csv(evaluation_file, "evaluation_file")
        eval_rows = int(len(eval_df))
    else:
        raise HTTPException(status_code=422, detail="Provide evaluation_file or dataset_id.")
    base_df, _ = await _read_csv(baseline_file, "baseline_file")
    cand_df, _ = await _read_csv(candidate_file, "candidate_file")

    try:
        result = run_evaluation(
            eval_df, base_df, cand_df, project["task_type"], rules=rules, min_rows=min_rows
        )
    except ValidationError as exc:
        raise HTTPException(status_code=422, detail=exc.errors) from exc
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    if imported_dataset is not None:
        dataset = {
            "filename": imported_dataset["filename"],
            "checksum": imported_dataset["checksum"],
            "row_count": eval_rows,
            "columns": imported_dataset["columns"],
        }
    else:
        dataset = {
            "filename": evaluation_file.filename,
            "checksum": hashlib.sha256(eval_bytes).hexdigest(),
            "row_count": eval_rows,
            "columns": [str(c) for c in eval_df.columns],
        }
    run_id = models.save_evaluation(
        project,
        dataset,
        baseline_name.strip() or "baseline",
        candidate_name.strip() or "candidate",
        result,
        dataset_id=imported_dataset["id"] if imported_dataset else None,
    )
    return models.get_evaluation(run_id)


@router.get("/evaluations/{run_id}", response_model=EvaluationOut)
def get_evaluation(run_id: int) -> dict:
    evaluation = models.get_evaluation(run_id)
    if not evaluation:
        raise HTTPException(status_code=404, detail=f"Evaluation run {run_id} was not found.")
    return evaluation


@router.get("/evaluations/{run_id}/report", response_model=None, response_class=HTMLResponse)
def get_report(run_id: int, format: str = "html") -> Response:
    evaluation = models.get_evaluation(run_id)
    if not evaluation:
        raise HTTPException(status_code=404, detail=f"Evaluation run {run_id} was not found.")
    if format == "json":
        return JSONResponse(
            content=json.loads(build_json_report(evaluation)),
            headers={"Content-Disposition": f'attachment; filename="evaluation_{run_id}.json"'},
        )
    if format != "html":
        raise HTTPException(status_code=422, detail="format must be 'html' or 'json'.")
    return HTMLResponse(
        content=render_html(evaluation),
        headers={"Content-Disposition": f'attachment; filename="evaluation_{run_id}.html"'},
    )


@router.get("/projects/{project_id}/history", response_model=list[EvaluationSummary])
def project_history(project_id: int) -> list[dict]:
    if not models.get_project(project_id):
        raise HTTPException(status_code=404, detail=f"Project {project_id} was not found.")
    return models.list_history(project_id)


@router.get("/evaluations", response_model=list[EvaluationSummary])
def all_evaluations(limit: int = 50) -> list[dict]:
    return models.list_history(limit=max(1, min(limit, 200)))
