"""FastAPI application entry point: uvicorn backend.main:app --reload"""
from __future__ import annotations

from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from backend.api import datasets, evaluations, projects
from database import models
from database.connection import init_db


@asynccontextmanager
async def lifespan(_: FastAPI):
    init_db()
    yield


app = FastAPI(
    title="Model Regression Detection System",
    version="1.0.0",
    description="Compare a candidate model with a trusted baseline on the same labelled rows.",
    lifespan=lifespan,
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:8501", "http://127.0.0.1:8501"],
    allow_methods=["*"],
    allow_headers=["*"],
)
app.include_router(projects.router)
app.include_router(datasets.router)
app.include_router(evaluations.router)


@app.get("/health", tags=["system"])
def health() -> dict:
    return {"status": "ok"}


@app.get("/dashboard/summary", tags=["system"])
def dashboard_summary() -> dict:
    return models.dashboard_summary()
