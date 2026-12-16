import sys
from pathlib import Path

import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import api_client  # noqa: E402
from ui import apply_theme, handle_error  # noqa: E402

st.set_page_config(page_title="Datasets — Model Regression Detection", layout="wide")
apply_theme()
st.title("Datasets")
st.caption("Import a labelled ground-truth CSV for a project. Imported datasets can be reused in evaluations.")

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

with st.form("import_dataset"):
    file = st.file_uploader("Ground-truth CSV", type=["csv"])
    c1, c2 = st.columns(2)
    with c1:
        row_id_column = st.text_input("row_id column in the file", value="row_id")
    with c2:
        target_column = st.text_input("target column in the file", value="target")
    submitted = st.form_submit_button("Import dataset", type="primary")
    if submitted:
        if not file:
            st.error("Choose a CSV file first.")
        else:
            data = {
                "project_id": str(project["id"]),
                "row_id_column": row_id_column,
                "target_column": target_column,
            }
            files = {"file": (file.name, file.getvalue(), "text/csv")}
            try:
                dataset = api_client.post("/datasets/import", data=data, files=files)
            except RuntimeError as exc:
                st.error(f"Import rejected: {exc}")
            else:
                st.success(
                    f"Imported **{dataset['filename']}** (ID {dataset['id']}, {dataset['row_count']} rows)."
                )

st.subheader("Imported datasets")
try:
    datasets = api_client.get("/datasets", params={"project_id": project["id"]})
except RuntimeError as exc:
    handle_error(exc)

if datasets:
    frame = pd.DataFrame(
        [
            {
                "id": d["id"],
                "filename": d["filename"],
                "rows": d["row_count"],
                "columns": ", ".join(d["columns"]),
                "checksum": d["checksum"][:12],
                "created_at": d["created_at"],
            }
            for d in datasets
        ]
    )
    st.dataframe(frame, use_container_width=True, hide_index=True)
else:
    st.info("No datasets imported for this project yet.")
