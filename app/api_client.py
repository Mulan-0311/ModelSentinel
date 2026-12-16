"""Small HTTP client the Streamlit pages use to talk to the FastAPI backend."""
from __future__ import annotations

import os

import httpx


def base_url() -> str:
    return os.environ.get("MRD_API_URL", "http://localhost:8000").rstrip("/")


def _error_text(response: httpx.Response) -> str:
    try:
        detail = response.json().get("detail", response.text)
    except Exception:  # noqa: BLE001
        detail = response.text
    if isinstance(detail, list):
        return " ".join(str(item) for item in detail)
    return str(detail)


def request(method: str, path: str, **kwargs) -> httpx.Response:
    try:
        response = httpx.request(method, f"{base_url()}{path}", timeout=120.0, **kwargs)
    except httpx.HTTPError as exc:
        raise RuntimeError(f"Cannot reach the API at {base_url()}. Is the backend running? ({exc})") from exc
    if response.status_code >= 400:
        raise RuntimeError(_error_text(response))
    return response


def get(path: str, **kwargs):
    return request("GET", path, **kwargs).json()


def post(path: str, **kwargs):
    return request("POST", path, **kwargs).json()
