<div align="center">

# Model Regression Detection System

<img src="https://img.shields.io/badge/Python-3.11+-3776AB?style=for-the-badge&logo=python&logoColor=white"/>
<img src="https://img.shields.io/badge/FastAPI-REST_API-009688?style=for-the-badge&logo=fastapi&logoColor=white"/>
<img src="https://img.shields.io/badge/Streamlit-Dashboard-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white"/>
<img src="https://img.shields.io/badge/SQLite-Database-003B57?style=for-the-badge&logo=sqlite&logoColor=white"/>

<br/>

A small platform that checks whether a new model version (the **candidate**) is worse than a trusted earlier version (the **baseline**) on the same labelled test rows. You upload the ground truth and the predictions of both models. The system validates the files, joins them on `row_id`, calculates task-specific metrics, applies configurable regression thresholds, and returns **PASS**, **REGRESSION**, or **INCONCLUSIVE** with reasons, diagnostics, and a downloadable report.

</div>

---

## Table of Contents

- [Repository Layout](#repository-layout)
- [Quick Start](#quick-start)
- [Demo Walkthrough](#demo-walkthrough)
- [Data Format](#data-format)
- [Metrics and Decision Logic](#metrics-and-decision-logic)
- [API Summary](#api-summary)
- [Design Decisions](#design-decisions)
- [Tests](#tests)
- [Limitations](#limitations)
- [Screenshots](#screenshots)

---

## Repository Layout

```
backend/        FastAPI app, routers and Pydantic schemas
src/
  data/         validation + row alignment
  metrics/      classification and regression metrics
  comparison/   baseline-vs-candidate deltas
  detection/    regression rules and decision logic
  diagnostics/  confusion matrices, residuals, sample errors
  reports/      HTML and JSON report export
  evaluation.py orchestrates one full evaluation
database/       SQLite schema and persistence helpers
app/            Streamlit dashboard (Home + pages/)
sample_data/    synthetic demo CSVs and their generator
tests/          pytest suite (metrics, validation, rules, API, sample data)
```

Request flow: Streamlit UI → FastAPI → validation → metrics → delta + rules → SQLite → report export.

---

## Quick Start

Requires Python 3.11+.

```bash
python -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env                 # optional; defaults work locally
python -m sample_data.generate_sample_data   # writes sample_data/*/*.csv
```

Start the API and the dashboard in two terminals:

```bash
uvicorn backend.main:app --reload --port 8000
streamlit run app/Home.py --server.port 8501
```

- API docs: http://localhost:8000/docs
- Dashboard: http://localhost:8501
- The database file defaults to `data/mrd.db`. Override it with `MRD_DATABASE_PATH`.
- The dashboard reads `MRD_API_URL` (default `http://localhost:8000`).

---

## Demo Walkthrough

1. **Projects** → create a project with task type `classification` (or `regression`).
2. **New Evaluation** → pick the project, upload:
   - ground truth: `sample_data/classification/evaluation_data.csv`
   - baseline: `sample_data/classification/baseline_predictions.csv`
   - candidate: `sample_data/classification/candidate_regressed_predictions.csv`
3. **Run evaluation** → you get `REGRESSION`. Switch the candidate file to `candidate_improved_predictions.csv` for `PASS`.
4. **Results** → inspect metric deltas, confusion matrix, new errors, rule reasons; download the HTML/JSON report.

The regression sample works the same way under `sample_data/regression/`.

---

## Data Format

| File | Required columns | Notes |
| --- | --- | --- |
| `evaluation_data.csv` | `row_id`, `target` | `target` is the true label (classification) or true number (regression). Extra columns (for example `channel`, `segment`) are kept and shown in diagnostics. |
| `baseline_predictions.csv` | `row_id`, `prediction` | One row per test case. |
| `candidate_predictions.csv` | `row_id`, `prediction` | Must contain exactly the same `row_id` set as the ground-truth file. |

Rules enforced by validation (each failure returns a readable message):

- required columns present; file not empty; at most 100,000 rows; at most 5 MB; `.csv` files with text content only
- no missing `row_id`, no duplicate `row_id`, no missing target or prediction
- numeric targets and predictions for regression tasks
- both prediction files must match the ground-truth `row_id` set exactly. Extra or missing IDs are rejected; different test populations are never compared.

---

## Metrics and Decision Logic

| Task | Metrics | Direction |
| --- | --- | --- |
| Classification | accuracy, precision, recall, macro-F1 (precision/recall/F1 are macro-averaged) | higher is better |
| Regression | MAE, RMSE, R² | lower MAE/RMSE is better; higher R² is better |

Each metric comparison also includes a paired bootstrap percentile confidence interval for **candidate degradation** (positive values mean the candidate is worse). The system resamples the same labelled rows for both models, using 1,000 resamples, a fixed seed of 0, and a 95% confidence level. The interval is shown in the Results page and HTML/JSON reports. For R², resamples where the target is constant are omitted; an interval is unavailable if fewer than two valid resamples remain.

Intervals communicate uncertainty; they do not change the configured threshold-based PASS / REGRESSION / INCONCLUSIVE decision. An interval crossing zero means the sampled evidence is compatible with no degradation, not that the configured rule was ignored. The bootstrap assumes the evaluation rows are representative and independently resampleable.

A **rule** names a metric, a threshold type (`absolute` or `percentage`), and a limit. Degradation is the amount by which the candidate got worse. The rule is breached only when degradation is **more than** the limit; a change exactly at the limit passes (with a 1e-9 tolerance for float rounding).

Defaults (from the PRD examples):

- classification: `macro_f1` drop > `0.03` absolute
- regression: `mae` increase > `10%`

Decision:

- `REGRESSION` — an enabled rule is breached and enough rows were matched
- `INCONCLUSIVE` — fewer matched rows than `min_rows` (default 20), no enabled rules, or no monitored metric could be calculated. This overrides `PASS` and `REGRESSION`.
- `PASS` — no enabled rule is breached

To change thresholds, pass a `rules_json` form field to `POST /evaluations`, for example:

```json
[{"metric_name": "mae", "threshold": 12, "threshold_type": "absolute", "enabled": true}]
```

The dashboard exposes one rule per run (metric, type, limit, minimum rows). Multiple rules are supported by the API.

---

## API Summary

| Method / route | Purpose |
| --- | --- |
| `GET /health` | Health check |
| `GET /dashboard/summary` | Counts, recent regressions, recent runs |
| `POST /projects` | Create a project (`name`, `task_type`) |
| `GET /projects` / `GET /projects/{id}` | List or fetch projects |
| `POST /datasets/validate` | Validate a ground-truth CSV (`task_type`, `file`) |
| `POST /datasets/import` | Import and store a ground-truth CSV for a project (multipart: `project_id`, `file`, optional `row_id_column`, `target_column`) |
| `GET /datasets` / `GET /datasets/{id}` | List imported datasets (optional `project_id`) or fetch one |
| `GET /datasets/{id}/preview?limit=5` | First rows of an imported dataset (limit 1–20) |
| `POST /evaluations` | Run and save an evaluation (multipart: `project_id`, `evaluation_file` or `dataset_id`, `baseline_file`, `candidate_file`, optional `baseline_name`, `candidate_name`, `rules_json`, `min_rows`) |
| `GET /evaluations` | Recent runs |
| `GET /evaluations/{run_id}` | Full stored result |
| `GET /evaluations/{run_id}/report?format=html\|json` | Download the report |
| `GET /projects/{project_id}/history` | Runs for one project |

---

## Design Decisions

- **SQLite + pandas + scikit-learn, no infrastructure.** The whole app runs locally and the database is one file. PostgreSQL can replace SQLite later behind the same helper functions.
- **The platform evaluates supplied predictions.** It does not train models or invent predictions. Metrics are outputs of the uploaded files.
- **Strict row matching.** A comparison on different test rows is meaningless, so mismatched IDs are rejected with a clear error instead of being silently joined.
- **Same-dataset comparisons only.** A run detects quality regression on the labelled test population. Without fresh labels in production, drift or distribution changes are only an early warning, not proof that quality fell. They must not be reported as an accuracy drop.
- **Small samples return INCONCLUSIVE.** A confident PASS/REGRESSION needs enough matched rows (configurable `min_rows`).
- **Percentage rule with a zero baseline:** if the baseline metric is 0, any degradation breaches a percentage threshold.

---

## Tests

```bash
pytest -q
```

Covers metric calculations against hand-calculated examples, validation and row matching, threshold boundaries, API flows, and the sample data end to end.

---

## Limitations

- Single-user local tool. Authentication and project ownership checks are required before any multi-user deployment.
- CSV only; no probability-aware metrics yet.
- 100,000-row and 5 MB limits per file.
- The sample datasets are synthetic and are not results from trained production models.

---

## Screenshots

### Dashboard

![Dashboard overview](screenshots/dashboard-overview.png)

![Recent evaluations](screenshots/dashboard-recent-evaluations.png)

### Projects

![Create a project](screenshots/projects-create.png)

![All projects](screenshots/projects-list.png)

### Results

![Evaluation result summary](screenshots/results-summary.png)

![Metric comparison and rule summary](screenshots/results-metric-comparison.png)

![Baseline and candidate confusion matrices](screenshots/results-confusion-matrices.png)

![Error inspection](screenshots/results-error-inspection.png)
