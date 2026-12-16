import sys
from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import api_client  # noqa: E402
from ui import apply_theme, decision_banner, handle_error  # noqa: E402


def _format_confidence_interval(interval):
    if not interval:
        return "Not available"
    valid = interval["valid_resamples"]
    total = interval["total_resamples"]
    if interval["lower"] is None or interval["upper"] is None:
        return f"Not available ({valid}/{total} valid resamples)"
    level = interval["confidence_level"] * 100
    return (
        f"[{interval['lower']:.4g}, {interval['upper']:.4g}] "
        f"({level:.0f}%; {valid}/{total}; seed {interval['seed']})"
    )


st.set_page_config(page_title="Results — Model Regression Detection", layout="wide")
apply_theme()
st.title("Results")

run_id = st.number_input(
    "Evaluation run ID",
    min_value=1,
    step=1,
    value=int(st.session_state.get("last_run_id", 1)),
)
try:
    detail = api_client.get(f"/evaluations/{int(run_id)}")
except RuntimeError as exc:
    st.warning(str(exc))
    st.stop()

st.caption(
    f"Project: **{detail['project_name']}** · Task: {detail['task_type']} · "
    f"Baseline: `{detail['baseline_name']}` · Candidate: `{detail['candidate_name']}` · "
    f"Matched rows: **{detail['n_rows']}** · Date (UTC): {detail['created_at']}"
)
decision_banner(detail["decision"], detail["reasons"])

if detail.get("dataset_id"):
    st.subheader("Imported dataset")
    try:
        preview = api_client.get(f"/datasets/{detail['dataset_id']}/preview", params={"limit": 5})
    except RuntimeError as exc:
        st.warning(f"Dataset preview is not available: {exc}")
    else:
        st.caption(
            f"File: **{preview['filename']}** · Total rows: **{preview['total_rows']}** · "
            f"Showing first {len(preview['rows'])} row(s)"
        )
        st.dataframe(pd.DataFrame(preview["rows"], columns=preview["columns"]), use_container_width=True, hide_index=True)

st.subheader("Metric comparison")
metric_rows = []
for name, info in detail["metrics"].items():
    if info["improved"] is None:
        verdict = "—"
    elif info["improved"]:
        verdict = "improved"
    else:
        verdict = "unchanged" if info["delta"] == 0 else "worse"
    metric_rows.append(
        {
            "Metric": name,
            "Baseline": info["baseline"],
            "Candidate": info["candidate"],
            "Change": info["delta"],
            "Change %": None if info["pct_change"] is None else round(info["pct_change"] * 100, 2),
            "95% CI for degradation": _format_confidence_interval(info.get("confidence_interval")),
            "Direction": "higher is better" if info["direction"] == "higher_is_better" else "lower is better",
            "Result": verdict,
        }
    )
st.dataframe(pd.DataFrame(metric_rows), use_container_width=True, hide_index=True)
st.caption(
    "Intervals use paired bootstrap resampling of the same evaluation rows. Positive degradation means "
    "the candidate is worse; intervals are evidence only and do not change the configured rule decision."
)

st.subheader("Rule summary")
rule_rows = []
for rule in detail["rules"]:
    status = "disabled" if not rule["enabled"] else ("BREACHED" if rule["breached"] else "passed")
    rule_rows.append(
        {
            "Metric": rule["metric_name"],
            "Threshold type": rule["threshold_type"],
            "Limit": rule["threshold"],
            "Observed degradation": rule["observed"],
            "Status": status,
            "Reason": rule["reason"],
        }
    )
st.dataframe(pd.DataFrame(rule_rows), use_container_width=True, hide_index=True)

diag = detail["diagnostics"]
if detail["task_type"] == "classification":
    st.subheader("Confusion matrices")
    labels = diag["confusion_matrix"]["labels"]
    c1, c2 = st.columns(2)
    for col, key, title in ((c1, "baseline", "Baseline"), (c2, "candidate", "Candidate")):
        fig = go.Figure(
            go.Heatmap(
                z=diag["confusion_matrix"][key],
                x=[f"pred: {lbl}" for lbl in labels],
                y=[f"true: {lbl}" for lbl in labels],
                text=diag["confusion_matrix"][key],
                texttemplate="%{text}",
                colorscale="Blues",
                showscale=False,
            )
        )
        fig.update_layout(title=title, yaxis=dict(autorange="reversed"), height=360, margin=dict(l=10, r=10, t=40, b=10))
        col.plotly_chart(fig, use_container_width=True)

    st.subheader("Error inspection — changed from correct to wrong")
    st.caption(
        f"{diag['counts']['new_errors']} new error(s), {diag['counts']['fixed_errors']} fixed, "
        f"{diag['counts']['still_wrong']} still wrong."
    )
    if diag["new_errors"]:
        st.dataframe(pd.DataFrame(diag["new_errors"]), use_container_width=True, hide_index=True)
    else:
        st.info("No case changed from correct to wrong.")
    if diag["fixed_errors"]:
        with st.expander("Cases fixed by the candidate"):
            st.dataframe(pd.DataFrame(diag["fixed_errors"]), use_container_width=True, hide_index=True)
else:
    st.subheader("Residual analysis")
    res = diag["residuals"]
    res_rows = [
        {"Model": role, "Mean residual": res[role]["mean_residual"], "Mean |error|": res[role]["mean_abs_error"], "Max |error|": res[role]["max_abs_error"]}
        for role in ("baseline", "candidate")
    ]
    st.dataframe(pd.DataFrame(res_rows), use_container_width=True, hide_index=True)
    st.caption(
        f"{diag['counts']['worse_errors']} row(s) got a larger absolute error, "
        f"{diag['counts']['better_errors']} got a smaller one."
    )
    st.subheader("Largest error increases")
    if diag["largest_increases"]:
        st.dataframe(pd.DataFrame(diag["largest_increases"]), use_container_width=True, hide_index=True)
    else:
        st.info("No row got a larger absolute error.")

st.subheader("Report")
c1, c2 = st.columns(2)
try:
    html_bytes = api_client.request("GET", f"/evaluations/{int(run_id)}/report?format=html").content
    json_bytes = api_client.request("GET", f"/evaluations/{int(run_id)}/report?format=json").content
    c1.download_button("Download HTML report", data=html_bytes, file_name=f"evaluation_{int(run_id)}.html", mime="text/html", type="primary")
    c2.download_button("Download JSON report", data=json_bytes, file_name=f"evaluation_{int(run_id)}.json", mime="application/json")
except RuntimeError as exc:
    handle_error(exc)
