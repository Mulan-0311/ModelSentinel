"""SQLite schema and persistence helpers for projects, runs, metrics and decisions."""
from __future__ import annotations

import json
from datetime import datetime, timezone

from database.connection import connect

SCHEMA = """
CREATE TABLE IF NOT EXISTS projects (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    name TEXT NOT NULL,
    task_type TEXT NOT NULL CHECK (task_type IN ('classification', 'regression')),
    created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS datasets (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    project_id INTEGER NOT NULL REFERENCES projects(id) ON DELETE CASCADE,
    filename TEXT NOT NULL,
    checksum TEXT NOT NULL,
    row_count INTEGER NOT NULL,
    schema_json TEXT NOT NULL,
    created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS evaluation_runs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    project_id INTEGER NOT NULL REFERENCES projects(id) ON DELETE CASCADE,
    baseline_name TEXT NOT NULL,
    candidate_name TEXT NOT NULL,
    dataset_id INTEGER REFERENCES datasets(id),
    status TEXT NOT NULL,
    decision TEXT NOT NULL,
    n_rows INTEGER NOT NULL,
    min_rows INTEGER NOT NULL,
    baseline_metrics_json TEXT NOT NULL,
    candidate_metrics_json TEXT NOT NULL,
    deltas_json TEXT NOT NULL,
    diagnostics_json TEXT NOT NULL,
    created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS metric_results (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id INTEGER NOT NULL REFERENCES evaluation_runs(id) ON DELETE CASCADE,
    model_role TEXT NOT NULL CHECK (model_role IN ('baseline', 'candidate')),
    metric_name TEXT NOT NULL,
    metric_value REAL
);
CREATE TABLE IF NOT EXISTS regression_rules (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id INTEGER NOT NULL REFERENCES evaluation_runs(id) ON DELETE CASCADE,
    project_id INTEGER NOT NULL REFERENCES projects(id) ON DELETE CASCADE,
    metric_name TEXT NOT NULL,
    direction TEXT NOT NULL,
    threshold_type TEXT NOT NULL,
    threshold_value REAL NOT NULL,
    enabled INTEGER NOT NULL,
    breached INTEGER NOT NULL,
    degradation REAL,
    observed REAL,
    reason TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS detection_results (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id INTEGER NOT NULL UNIQUE REFERENCES evaluation_runs(id) ON DELETE CASCADE,
    decision TEXT NOT NULL,
    reasons_json TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS dataset_files (
    dataset_id INTEGER PRIMARY KEY REFERENCES datasets(id) ON DELETE CASCADE,
    content BLOB NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_runs_project ON evaluation_runs(project_id, id DESC);
CREATE INDEX IF NOT EXISTS idx_datasets_project ON datasets(project_id, id DESC);
"""


def now_utc() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


# ---------- projects ----------

def create_project(name: str, task_type: str) -> dict:
    conn = connect()
    try:
        cur = conn.execute(
            "INSERT INTO projects (name, task_type, created_at) VALUES (?, ?, ?)",
            (name, task_type, now_utc()),
        )
        conn.commit()
        return get_project(cur.lastrowid)
    finally:
        conn.close()


def get_project(project_id: int) -> dict | None:
    conn = connect()
    try:
        row = conn.execute("SELECT * FROM projects WHERE id = ?", (project_id,)).fetchone()
        return dict(row) if row else None
    finally:
        conn.close()


def list_projects() -> list[dict]:
    conn = connect()
    try:
        rows = conn.execute("SELECT * FROM projects ORDER BY id DESC").fetchall()
        return [dict(r) for r in rows]
    finally:
        conn.close()


# ---------- datasets ----------

def _dataset_row(row) -> dict:
    data = dict(row)
    return {
        "id": data["id"],
        "project_id": data["project_id"],
        "project_name": data.get("project_name"),
        "task_type": data.get("task_type"),
        "filename": data["filename"],
        "checksum": data["checksum"],
        "row_count": data["row_count"],
        "columns": json.loads(data["schema_json"]),
        "created_at": data["created_at"],
    }


def save_dataset(project_id: int, imported: dict) -> int:
    """Store an imported ground-truth dataset and its canonical CSV content. Returns dataset id."""
    conn = connect()
    try:
        cur = conn.execute(
            "INSERT INTO datasets (project_id, filename, checksum, row_count, schema_json, created_at) "
            "VALUES (?, ?, ?, ?, ?, ?)",
            (
                project_id,
                imported["filename"],
                imported["checksum"],
                imported["row_count"],
                json.dumps(imported["columns"]),
                now_utc(),
            ),
        )
        dataset_id = cur.lastrowid
        conn.execute(
            "INSERT INTO dataset_files (dataset_id, content) VALUES (?, ?)",
            (dataset_id, imported["content"]),
        )
        conn.commit()
        return int(dataset_id)
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def get_dataset(dataset_id: int) -> dict | None:
    conn = connect()
    try:
        row = conn.execute(
            "SELECT d.*, p.name AS project_name, p.task_type AS task_type "
            "FROM datasets d JOIN projects p ON p.id = d.project_id WHERE d.id = ?",
            (dataset_id,),
        ).fetchone()
        return _dataset_row(row) if row else None
    finally:
        conn.close()


def get_dataset_content(dataset_id: int) -> bytes | None:
    conn = connect()
    try:
        row = conn.execute(
            "SELECT content FROM dataset_files WHERE dataset_id = ?", (dataset_id,)
        ).fetchone()
        return bytes(row["content"]) if row else None
    finally:
        conn.close()


def list_datasets(project_id: int | None = None) -> list[dict]:
    conn = connect()
    try:
        sql = (
            "SELECT d.*, p.name AS project_name, p.task_type AS task_type "
            "FROM datasets d JOIN projects p ON p.id = d.project_id "
            "JOIN dataset_files f ON f.dataset_id = d.id "
        )
        params: list = []
        if project_id is not None:
            sql += "WHERE d.project_id = ? "
            params.append(project_id)
        sql += "ORDER BY d.id DESC"
        return [_dataset_row(r) for r in conn.execute(sql, params).fetchall()]
    finally:
        conn.close()


# ---------- evaluations ----------

def save_evaluation(
    project: dict,
    dataset: dict,
    baseline_name: str,
    candidate_name: str,
    result: dict,
    dataset_id: int | None = None,
) -> int:
    """Store one evaluation run with its metrics, rules and decision. Returns run_id."""
    conn = connect()
    try:
        created = now_utc()
        if dataset_id is None:
            cur = conn.execute(
                "INSERT INTO datasets (project_id, filename, checksum, row_count, schema_json, created_at) "
                "VALUES (?, ?, ?, ?, ?, ?)",
                (
                    project["id"],
                    dataset["filename"],
                    dataset["checksum"],
                    dataset["row_count"],
                    json.dumps(dataset["columns"]),
                    created,
                ),
            )
            dataset_id = cur.lastrowid
        cur = conn.execute(
            "INSERT INTO evaluation_runs (project_id, baseline_name, candidate_name, dataset_id, status, "
            "decision, n_rows, min_rows, baseline_metrics_json, candidate_metrics_json, deltas_json, "
            "diagnostics_json, created_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (
                project["id"],
                baseline_name,
                candidate_name,
                dataset_id,
                "completed",
                result["decision"],
                result["n_rows"],
                result["min_rows"],
                json.dumps(result["baseline_metrics"]),
                json.dumps(result["candidate_metrics"]),
                json.dumps(result["metrics"]),
                json.dumps(result["diagnostics"]),
                created,
            ),
        )
        run_id = cur.lastrowid
        for role, metrics in (("baseline", result["baseline_metrics"]), ("candidate", result["candidate_metrics"])):
            for metric_name, value in metrics.items():
                conn.execute(
                    "INSERT INTO metric_results (run_id, model_role, metric_name, metric_value) VALUES (?, ?, ?, ?)",
                    (run_id, role, metric_name, value),
                )
        for rule in result["rules"]:
            conn.execute(
                "INSERT INTO regression_rules (run_id, project_id, metric_name, direction, threshold_type, "
                "threshold_value, enabled, breached, degradation, observed, reason) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    run_id,
                    project["id"],
                    rule["metric_name"],
                    rule["direction"],
                    rule["threshold_type"],
                    rule["threshold"],
                    1 if rule["enabled"] else 0,
                    1 if rule["breached"] else 0,
                    rule.get("degradation"),
                    rule.get("observed"),
                    rule["reason"],
                ),
            )
        conn.execute(
            "INSERT INTO detection_results (run_id, decision, reasons_json) VALUES (?, ?, ?)",
            (run_id, result["decision"], json.dumps(result["reasons"])),
        )
        conn.commit()
        return int(run_id)
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def _run_summary(row) -> dict:
    keys = ("id", "project_id", "project_name", "task_type", "baseline_name", "candidate_name", "decision", "n_rows", "created_at")
    return {k: row[k] for k in keys}


def get_evaluation(run_id: int) -> dict | None:
    conn = connect()
    try:
        row = conn.execute(
            "SELECT r.*, p.name AS project_name, p.task_type AS task_type, d.filename AS dataset_filename, "
            "f.dataset_id AS has_dataset_content "
            "FROM evaluation_runs r JOIN projects p ON p.id = r.project_id "
            "LEFT JOIN datasets d ON d.id = r.dataset_id "
            "LEFT JOIN dataset_files f ON f.dataset_id = r.dataset_id WHERE r.id = ?",
            (run_id,),
        ).fetchone()
        if not row:
            return None
        rules = conn.execute(
            "SELECT * FROM regression_rules WHERE run_id = ? ORDER BY id", (run_id,)
        ).fetchall()
        detection = conn.execute(
            "SELECT * FROM detection_results WHERE run_id = ?", (run_id,)
        ).fetchone()
        return {
            "run_id": row["id"],
            "project_id": row["project_id"],
            "project_name": row["project_name"],
            "task_type": row["task_type"],
            "baseline_name": row["baseline_name"],
            "candidate_name": row["candidate_name"],
            "dataset_filename": row["dataset_filename"],
            "dataset_id": row["dataset_id"] if row["has_dataset_content"] is not None else None,
            "status": row["status"],
            "decision": row["decision"],
            "n_rows": row["n_rows"],
            "min_rows": row["min_rows"],
            "created_at": row["created_at"],
            "baseline_metrics": json.loads(row["baseline_metrics_json"]),
            "candidate_metrics": json.loads(row["candidate_metrics_json"]),
            "metrics": json.loads(row["deltas_json"]),
            "diagnostics": json.loads(row["diagnostics_json"]),
            "reasons": json.loads(detection["reasons_json"]) if detection else [],
            "rules": [
                {
                    "metric_name": r["metric_name"],
                    "direction": r["direction"],
                    "threshold_type": r["threshold_type"],
                    "threshold": r["threshold_value"],
                    "enabled": bool(r["enabled"]),
                    "breached": bool(r["breached"]),
                    "available": r["degradation"] is not None,
                    "reason": r["reason"],
                    "baseline": json.loads(row["deltas_json"]).get(r["metric_name"], {}).get("baseline"),
                    "candidate": json.loads(row["deltas_json"]).get(r["metric_name"], {}).get("candidate"),
                    "degradation": r["degradation"],
                    "observed": r["observed"],
                }
                for r in rules
            ],
        }
    finally:
        conn.close()


def list_history(project_id: int | None = None, limit: int = 50) -> list[dict]:
    conn = connect()
    try:
        sql = (
            "SELECT r.id, r.project_id, p.name AS project_name, p.task_type AS task_type, "
            "r.baseline_name, r.candidate_name, r.decision, r.n_rows, r.created_at "
            "FROM evaluation_runs r JOIN projects p ON p.id = r.project_id "
        )
        params: list = []
        if project_id is not None:
            sql += "WHERE r.project_id = ? "
            params.append(project_id)
        sql += "ORDER BY r.id DESC LIMIT ?"
        params.append(limit)
        return [_run_summary(r) for r in conn.execute(sql, params).fetchall()]
    finally:
        conn.close()


def dashboard_summary() -> dict:
    conn = connect()
    try:
        projects = conn.execute("SELECT COUNT(*) FROM projects").fetchone()[0]
        runs = conn.execute("SELECT COUNT(*) FROM evaluation_runs").fetchone()[0]
        by_decision = {
            row["decision"]: row["n"]
            for row in conn.execute(
                "SELECT decision, COUNT(*) AS n FROM evaluation_runs GROUP BY decision"
            ).fetchall()
        }
        recent_alerts = [
            _run_summary(r)
            for r in conn.execute(
                "SELECT r.id, r.project_id, p.name AS project_name, p.task_type AS task_type, "
                "r.baseline_name, r.candidate_name, r.decision, r.n_rows, r.created_at "
                "FROM evaluation_runs r JOIN projects p ON p.id = r.project_id "
                "WHERE r.decision = 'REGRESSION' ORDER BY r.id DESC LIMIT 5"
            ).fetchall()
        ]
        return {
            "project_count": projects,
            "run_count": runs,
            "decision_counts": {k: by_decision.get(k, 0) for k in ("PASS", "REGRESSION", "INCONCLUSIVE")},
            "recent_regressions": recent_alerts,
            "recent_runs": list_history(limit=10),
        }
    finally:
        conn.close()
