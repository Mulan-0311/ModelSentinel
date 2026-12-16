"""SQLite connection helper. The database file path comes from MRD_DATABASE_PATH."""
from __future__ import annotations

import os
import sqlite3
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DB_PATH = ROOT / "data" / "mrd.db"


def db_path() -> str:
    return os.environ.get("MRD_DATABASE_PATH") or str(DEFAULT_DB_PATH)


def connect(path: str | None = None) -> sqlite3.Connection:
    target = path or db_path()
    if target != ":memory:":
        Path(target).parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(target, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    return conn


def init_db(path: str | None = None) -> None:
    from database.models import SCHEMA

    conn = connect(path)
    try:
        conn.executescript(SCHEMA)
        conn.commit()
    finally:
        conn.close()
