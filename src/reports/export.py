"""Build JSON and self-contained HTML reports from a stored evaluation detail."""
from __future__ import annotations

import html
import json

_DECISION_STYLE = {
    "PASS": ("#16A34A", "PASS — No regression detected"),
    "REGRESSION": ("#DC2626", "REGRESSION — Performance regression detected"),
    "INCONCLUSIVE": ("#D97706", "INCONCLUSIVE — More evidence needed"),
}

_METRIC_LABELS = {
    "accuracy": "Accuracy",
    "precision": "Precision (macro)",
    "recall": "Recall (macro)",
    "macro_f1": "Macro-F1",
    "mae": "MAE",
    "rmse": "RMSE",
    "r2": "R²",
}


def _fmt(value, digits: int = 4) -> str:
    if value is None:
        return "—"
    if isinstance(value, bool):
        return "yes" if value else "no"
    if isinstance(value, (int, float)):
        return f"{value:.{digits}f}"
    return str(value)


def _pct(value) -> str:
    return "—" if value is None else f"{value * 100:+.1f}%"


def _interval_text(info: dict) -> str:
    interval = info.get("confidence_interval")
    if not interval:
        return "Not available"
    valid = interval["valid_resamples"]
    total = interval["total_resamples"]
    if interval["lower"] is None or interval["upper"] is None:
        return f"Not available ({valid}/{total} valid resamples)"
    level = interval["confidence_level"] * 100
    return (
        f"[{_fmt(interval['lower'])}, {_fmt(interval['upper'])}] "
        f"({level:.0f}% confidence; {valid}/{total} resamples; seed {interval['seed']})"
    )


def build_json_report(detail: dict) -> str:
    return json.dumps(detail, indent=2, default=str)


def _escape(value) -> str:
    return html.escape("" if value is None else str(value))


def _metric_table(detail: dict) -> str:
    rows = []
    for name, info in detail["metrics"].items():
        direction = "higher is better" if info["direction"] == "higher_is_better" else "lower is better"
        if info.get("improved") is None:
            verdict = "—"
            color = "#1E293B"
        else:
            verdict = "improved" if info["improved"] else ("unchanged" if info["delta"] == 0 else "worse")
            color = "#16A34A" if info["improved"] else ("#1E293B" if info["delta"] == 0 else "#DC2626")
        rows.append(
            "<tr>"
            f"<td>{_escape(_METRIC_LABELS.get(name, name))}</td>"
            f"<td class='num'>{_escape(_fmt(info['baseline']))}</td>"
            f"<td class='num'>{_escape(_fmt(info['candidate']))}</td>"
            f"<td class='num'>{_escape(_fmt(info['delta']))} ({_escape(_pct(info['pct_change']))})</td>"
            f"<td>{_escape(direction)}</td>"
            f"<td style='color:{color}'>{_escape(verdict)}</td>"
            f"<td>{_escape(_interval_text(info))}</td>"
            "</tr>"
        )
    return (
        "<table><thead><tr><th>Metric</th><th>Baseline</th><th>Candidate</th>"
        "<th>Change</th><th>Direction</th><th>Result</th>"
        "<th>Paired bootstrap CI for degradation</th></tr></thead><tbody>"
        + "".join(rows)
        + "</tbody></table>"
    )


def _rule_table(detail: dict) -> str:
    rows = []
    for rule in detail["rules"]:
        limit = _fmt(rule["threshold"])
        if rule["threshold_type"] == "percentage":
            limit += f" ({_fmt(rule['threshold'] * 100, 1)}%)"
        observed = _fmt(rule["observed"])
        status = "disabled" if not rule["enabled"] else ("BREACHED" if rule["breached"] else "passed")
        color = "#DC2626" if rule["breached"] else ("#64748B" if not rule["enabled"] else "#16A34A")
        rows.append(
            "<tr>"
            f"<td>{_escape(rule['metric_name'])}</td>"
            f"<td>{_escape(rule['threshold_type'])}</td>"
            f"<td class='num'>{_escape(limit)}</td>"
            f"<td class='num'>{_escape(observed)}</td>"
            f"<td style='color:{color};font-weight:600'>{_escape(status)}</td>"
            f"<td>{_escape(rule['reason'])}</td>"
            "</tr>"
        )
    return (
        "<table><thead><tr><th>Metric</th><th>Threshold type</th><th>Limit</th>"
        "<th>Observed degradation</th><th>Status</th><th>Reason</th></tr></thead><tbody>"
        + "".join(rows)
        + "</tbody></table>"
    )


def _errors_section(detail: dict) -> str:
    diag = detail["diagnostics"]
    if detail["task_type"] == "classification":
        cm = diag["confusion_matrix"]
        labels = cm["labels"]
        head = "".join(f"<th>pred: {_escape(lbl)}</th>" for lbl in labels)

        def cm_table(matrix) -> str:
            body = "".join(
                "<tr><th>true: " + _escape(lbl) + "</th>"
                + "".join(f"<td class='num'>{int(v)}</td>" for v in row)
                + "</tr>"
                for lbl, row in zip(labels, matrix)
            )
            return f"<table><thead><tr><th></th>{head}</tr></thead><tbody>{body}</tbody></table>"

        rows = "".join(
            "<tr>" + "".join(f"<td>{_escape(item.get(c))}</td>" for c in ("row_id", "y_true", "baseline_pred", "candidate_pred")) + "</tr>"
            for item in diag["new_errors"]
        )
        errors_html = (
            f"<p><strong>{diag['counts']['new_errors']}</strong> case(s) changed from correct to wrong; "
            f"<strong>{diag['counts']['fixed_errors']}</strong> changed from wrong to correct.</p>"
            + ("<table><thead><tr><th>row_id</th><th>true label</th><th>baseline prediction</th><th>candidate prediction</th></tr></thead><tbody>" + rows + "</tbody></table>" if rows else "<p>No new incorrect predictions.</p>")
            + "<h3>Baseline confusion matrix</h3>" + cm_table(cm["baseline"])
            + "<h3>Candidate confusion matrix</h3>" + cm_table(cm["candidate"])
        )
        return "<h2>Diagnostics — error inspection</h2>" + errors_html

    res = diag["residuals"]
    rows = "".join(
        "<tr>"
        f"<td>{_escape(item.get('row_id'))}</td>"
        f"<td class='num'>{_escape(_fmt(item.get('y_true')))}</td>"
        f"<td class='num'>{_escape(_fmt(item.get('baseline_pred')))}</td>"
        f"<td class='num'>{_escape(_fmt(item.get('candidate_pred')))}</td>"
        f"<td class='num'>{_escape(_fmt(item.get('baseline_error')))}</td>"
        f"<td class='num'>{_escape(_fmt(item.get('candidate_error')))}</td>"
        "</tr>"
        for item in diag["largest_increases"]
    )
    table = (
        "<table><thead><tr><th>row_id</th><th>true value</th><th>baseline prediction</th>"
        "<th>candidate prediction</th><th>baseline |error|</th><th>candidate |error|</th></tr></thead><tbody>"
        + rows + "</tbody></table>"
        if rows else "<p>No row got a larger absolute error.</p>"
    )
    residual_table = (
        "<table><thead><tr><th>Model</th><th>Mean residual</th><th>Mean |error|</th><th>Max |error|</th></tr></thead><tbody>"
        f"<tr><td>baseline</td><td class='num'>{_fmt(res['baseline']['mean_residual'])}</td>"
        f"<td class='num'>{_fmt(res['baseline']['mean_abs_error'])}</td><td class='num'>{_fmt(res['baseline']['max_abs_error'])}</td></tr>"
        f"<tr><td>candidate</td><td class='num'>{_fmt(res['candidate']['mean_residual'])}</td>"
        f"<td class='num'>{_fmt(res['candidate']['mean_abs_error'])}</td><td class='num'>{_fmt(res['candidate']['max_abs_error'])}</td></tr>"
        "</tbody></table>"
    )
    return (
        "<h2>Diagnostics — residual analysis</h2>"
        + residual_table
        + f"<p><strong>{diag['counts']['worse_errors']}</strong> row(s) got a larger absolute error; "
        f"<strong>{diag['counts']['better_errors']}</strong> got a smaller one.</p>"
        + "<h3>Largest error increases</h3>" + table
    )


def render_html(detail: dict) -> str:
    """Return a standalone HTML report for one stored evaluation."""
    color, banner = _DECISION_STYLE.get(detail["decision"], ("#1E293B", detail["decision"]))
    reasons = "".join(f"<li>{_escape(r)}</li>" for r in detail["reasons"])
    meta_rows = [
        ("Project", detail.get("project_name", "—")),
        ("Task type", detail["task_type"]),
        ("Baseline model", detail["baseline_name"]),
        ("Candidate model", detail["candidate_name"]),
        ("Dataset", detail.get("dataset_filename", "—")),
        ("Matched rows", detail["n_rows"]),
        ("Minimum rows", detail.get("min_rows", "—")),
        ("Run ID", detail["run_id"]),
        ("Evaluation date (UTC)", detail["created_at"]),
    ]
    meta = "".join(f"<tr><th>{_escape(k)}</th><td>{_escape(v)}</td></tr>" for k, v in meta_rows)
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<title>Regression report — run {_escape(detail['run_id'])}</title>
<style>
body{{font-family:system-ui,-apple-system,Segoe UI,Roboto,sans-serif;background:#F8FAFC;color:#1E293B;margin:0;padding:32px;line-height:1.5}}
main{{max-width:980px;margin:0 auto;background:#FFFFFF;border:1px solid #E2E8F0;border-radius:12px;padding:32px}}
h1{{margin:0 0 4px;font-size:24px}} h2{{margin:28px 0 8px;font-size:18px;color:#101828}} h3{{margin:18px 0 6px;font-size:15px}}
.sub{{color:#64748B;margin:0 0 20px}}
.banner{{background:{color}1A;border-left:6px solid {color};padding:14px 18px;border-radius:8px}}
.banner strong{{color:{color};font-size:18px}}
table{{border-collapse:collapse;width:100%;margin:10px 0;font-size:14px}}
th,td{{border:1px solid #E2E8F0;padding:6px 10px;text-align:left;vertical-align:top}}
thead th{{background:#F1F5F9}}
td.num{{text-align:right;font-variant-numeric:tabular-nums}}
.meta th{{width:220px;background:#F8FAFC}}
footer{{margin-top:28px;color:#64748B;font-size:12px}}
</style></head><body><main>
<h1>Model Regression Report</h1>
<p class="sub">Baseline versus candidate evaluation on the same labelled rows.</p>
<div class="banner"><strong>{_escape(banner)}</strong><ul>{reasons}</ul></div>
<h2>Run metadata</h2><table class="meta"><tbody>{meta}</tbody></table>
<h2>Metric comparison</h2>{_metric_table(detail)}
<h2>Rule summary</h2>{_rule_table(detail)}
{_errors_section(detail)}
<footer>Generated by the Model Regression Detection System. Metrics come from the supplied predictions; the report is reproducible from the same files and configuration.</footer>
</main></body></html>"""
