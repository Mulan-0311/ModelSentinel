import json
import sys
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import api_client  # noqa: E402
from ui import apply_theme, decision_banner, handle_error  # noqa: E402

st.set_page_config(page_title="New Evaluation — Model Regression Detection", layout="wide")
apply_theme()
st.title("New Evaluation")
st.caption("Upload one ground-truth file and two prediction files. Rows are joined on `row_id`.")

try:
    projects = api_client.get("/projects")
except RuntimeError as exc:
    handle_error(exc)
if not projects:
    st.warning("Create a project first on the **Projects** page.")
    st.stop()

project = st.selectbox(
    "Project",
    options=projects,
    format_func=lambda p: f"#{p['id']} — {p['name']} ({p['task_type']})",
)

try:
    imported_datasets = api_client.get("/datasets", params={"project_id": project["id"]})
except RuntimeError as exc:
    handle_error(exc)

source_options = ["Upload ground-truth file"]
if imported_datasets:
    source_options.append("Use imported dataset")
ground_truth_source = st.radio("Ground-truth source", source_options, horizontal=True)
evaluation_file = None
dataset_id = None
if ground_truth_source == "Use imported dataset":
    dataset = st.selectbox(
        "Imported dataset",
        options=imported_datasets,
        format_func=lambda d: f"#{d['id']} — {d['filename']} ({d['row_count']} rows)",
    )
    dataset_id = dataset["id"]
else:
    evaluation_file = st.file_uploader("Ground-truth file (row_id, target)", type=["csv"], key="eval")

col1, col2 = st.columns(2)
with col1:
    baseline_name = st.text_input("Baseline model / version", value="baseline-v1")
with col2:
    candidate_name = st.text_input("Candidate model / version", value="candidate-v2")
    baseline_file = st.file_uploader("Baseline predictions (row_id, prediction)", type=["csv"], key="base")
candidate_file = st.file_uploader("Candidate predictions (row_id, prediction)", type=["csv"], key="cand")

st.subheader("Regression rule")
if project["task_type"] == "classification":
    metric_options = ["macro_f1", "accuracy", "precision", "recall"]
    default_metric, default_type, default_threshold = "macro_f1", "absolute", 0.03
else:
    metric_options = ["mae", "rmse", "r2"]
    default_metric, default_type, default_threshold = "mae", "percentage", 0.10

c1, c2, c3, c4 = st.columns(4)
with c1:
    metric = st.selectbox("Metric to monitor", metric_options, index=metric_options.index(default_metric))
with c2:
    threshold_type = st.selectbox(
        "Threshold type",
        ["absolute", "percentage"],
        index=["absolute", "percentage"].index(default_type),
        format_func=lambda t: "Absolute change" if t == "absolute" else "Percentage change",
    )
with c3:
    threshold = st.number_input(
        "Threshold (allowed degradation)",
        min_value=0.0,
        value=float(default_threshold),
        step=0.01,
        format="%.4f",
    )
with c4:
    min_rows = st.number_input("Minimum matched rows", min_value=1, value=20, step=1)

st.caption(
    "A run returns REGRESSION only when the candidate gets worse by MORE than the threshold. "
    "Fewer matched rows than the minimum returns INCONCLUSIVE."
)

has_ground_truth = evaluation_file is not None or dataset_id is not None
if st.button("Run evaluation", type="primary", disabled=not (has_ground_truth and baseline_file and candidate_file)):
    rules = [{"metric_name": metric, "threshold": threshold, "threshold_type": threshold_type, "enabled": True}]
    files = {
        "baseline_file": (baseline_file.name, baseline_file.getvalue(), "text/csv"),
        "candidate_file": (candidate_file.name, candidate_file.getvalue(), "text/csv"),
    }
    data = {
        "project_id": str(project["id"]),
        "baseline_name": baseline_name,
        "candidate_name": candidate_name,
        "rules_json": json.dumps(rules),
        "min_rows": str(int(min_rows)),
    }
    if dataset_id is not None:
        data["dataset_id"] = str(dataset_id)
    else:
        files["evaluation_file"] = (evaluation_file.name, evaluation_file.getvalue(), "text/csv")
    try:
        with st.spinner("Validating, calculating metrics, saving results…"):
            run = api_client.post("/evaluations", data=data, files=files)
    except RuntimeError as exc:
        st.error(f"Evaluation rejected: {exc}")
    else:
        st.session_state["last_run_id"] = run["run_id"]
        st.success(f"Run {run['run_id']} saved. Matched rows: {run['n_rows']}.")
        decision_banner(run["decision"], run["reasons"])
        st.page_link("pages/3_Results.py", label="Open full results", icon="📈")
