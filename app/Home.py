import sys
from pathlib import Path

import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent))
import api_client  # noqa: E402
from ui import ERROR, SUCCESS, WARNING, apply_theme, handle_error, stat_card  # noqa: E402

st.set_page_config(page_title="Dashboard — Model Regression Detection", page_icon="📊", layout="wide")
apply_theme()

st.title("Dashboard")
st.caption("Compare a candidate model with a trusted baseline on the same labelled test rows.")

try:
    summary = api_client.get("/dashboard/summary")
except RuntimeError as exc:
    handle_error(exc)

counts = summary["decision_counts"]
cols = st.columns(5)
with cols[0]:
    stat_card("Projects", summary["project_count"])
with cols[1]:
    stat_card("Evaluation runs", summary["run_count"])
with cols[2]:
    stat_card("PASS", counts["PASS"], SUCCESS)
with cols[3]:
    stat_card("REGRESSION", counts["REGRESSION"], ERROR)
with cols[4]:
    stat_card("INCONCLUSIVE", counts["INCONCLUSIVE"], WARNING)

st.subheader("Recent regression alerts")
if summary["recent_regressions"]:
    st.dataframe(pd.DataFrame(summary["recent_regressions"]), use_container_width=True, hide_index=True)
else:
    st.info("No regression alerts yet. Start a comparison from **New Evaluation**.")

st.subheader("Recent evaluations")
if summary["recent_runs"]:
    st.dataframe(pd.DataFrame(summary["recent_runs"]), use_container_width=True, hide_index=True)
else:
    st.info("No evaluation runs yet. Create a project, then open **New Evaluation**.")
