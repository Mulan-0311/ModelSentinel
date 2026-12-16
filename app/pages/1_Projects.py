import sys
from pathlib import Path

import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import api_client  # noqa: E402
from ui import apply_theme, handle_error  # noqa: E402

st.set_page_config(page_title="Projects — Model Regression Detection", layout="wide")
apply_theme()
st.title("Projects")
st.caption("A project holds one task type: classification or regression.")

with st.form("create_project", clear_on_submit=True):
    name = st.text_input("Project name", placeholder="e.g. Support ticket sentiment")
    task_type = st.selectbox(
        "Task type",
        options=["classification", "regression"],
        format_func=lambda t: "Classification (predict a category)" if t == "classification" else "Regression (predict a number)",
    )
    submitted = st.form_submit_button("Create project", type="primary")
    if submitted:
        try:
            project = api_client.post("/projects", json={"name": name, "task_type": task_type})
            st.success(f"Created project **{project['name']}** (ID {project['id']}).")
        except RuntimeError as exc:
            st.error(str(exc))

st.subheader("All projects")
try:
    projects = api_client.get("/projects")
except RuntimeError as exc:
    handle_error(exc)

if projects:
    st.dataframe(pd.DataFrame(projects), use_container_width=True, hide_index=True)
else:
    st.info("No projects yet. Create the first one above.")
