"""Project endpoints."""
from __future__ import annotations

from fastapi import APIRouter, HTTPException

from backend.schemas.projects import ProjectCreate, ProjectOut
from database import models

router = APIRouter(prefix="/projects", tags=["projects"])


@router.post("", response_model=ProjectOut, status_code=201)
def create_project(payload: ProjectCreate) -> dict:
    return models.create_project(payload.name, payload.task_type)


@router.get("", response_model=list[ProjectOut])
def list_projects() -> list[dict]:
    return models.list_projects()


@router.get("/{project_id}", response_model=ProjectOut)
def get_project(project_id: int) -> dict:
    project = models.get_project(project_id)
    if not project:
        raise HTTPException(status_code=404, detail=f"Project {project_id} was not found.")
    return project
