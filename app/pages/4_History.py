import sys
from pathlib import Path

import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import api_client  # noqa: E402
from ui import apply_theme, handle_error  # noqa: E402

st.set_page_config(page_title="History — Model Regression Detection", layout="wide")
apply_theme()
st.title("Evaluation history")
st.caption("Every saved comparison. Select a run to open its results.")

try:
    runs = api_client.get("/evaluations", params={"limit": 200})
except RuntimeError as exc:
    handle_error(exc)

if not runs:
    st.info("No saved runs yet. Start a comparison from **New Evaluation**.")
    st.stop()

projects = {r["project_id"]: f"{r['project_name']} ({r['task_type']})" for r in runs}
options = ["All projects"] + [f"#{pid} — {name}" for pid, name in projects.items()]
choice = st.selectbox("Filter by project", options)
if choice != "All projects":
    pid = int(choice.split(" — ")[0].lstrip("#"))
    runs = [r for r in runs if r["project_id"] == pid]

frame = pd.DataFrame(runs)
st.dataframe(frame, use_container_width=True, hide_index=True)

selected = st.selectbox(
    "Open a run",
    options=[r["id"] for r in runs],
    format_func=lambda rid: next(
        f"Run {r['id']} — {r['project_name']} — {r['candidate_name']} vs {r['baseline_name']} — {r['decision']}"
        for r in runs if r["id"] == rid
    ),
)
if st.button("Open results", type="primary"):
    st.session_state["last_run_id"] = int(selected)
    st.switch_page("pages/3_Results.py")
