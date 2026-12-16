"""Shared Streamlit UI helpers: design tokens from the UI/UX specification."""
from __future__ import annotations

import streamlit as st

NAVY = "#101828"
BLUE = "#2563EB"
BG = "#F8FAFC"
SURFACE = "#FFFFFF"
BORDER = "#E2E8F0"
TEXT = "#1E293B"
SUCCESS = "#16A34A"
WARNING = "#D97706"
ERROR = "#DC2626"

DECISION_STYLE = {
    "PASS": (SUCCESS, "PASS — No regression detected", "✔"),
    "REGRESSION": (ERROR, "REGRESSION — Performance regression detected", "✖"),
    "INCONCLUSIVE": (WARNING, "INCONCLUSIVE — More evidence needed", "⚠"),
}

_CSS = f"""
<style>
[data-testid="stSidebar"] {{ background-color: {NAVY}; }}
[data-testid="stSidebar"] * {{ color: #E2E8F0 !important; }}
[data-testid="stSidebar"] a[aria-current="page"] {{ background-color: rgba(37, 99, 235, 0.35); }}
.stApp {{ background-color: {BG}; color: {TEXT}; }}
.block-container {{ padding-top: 2rem; max-width: 1150px; }}
.mrd-card {{ background: {SURFACE}; border: 1px solid {BORDER}; border-radius: 12px; padding: 16px 20px; margin-bottom: 12px; }}
.mrd-card h3 {{ margin: 0 0 4px; font-size: 14px; color: #64748B; font-weight: 600; }}
.mrd-card .value {{ font-size: 30px; font-weight: 700; color: {TEXT}; }}
.mrd-banner {{ border-radius: 10px; padding: 14px 18px; margin: 8px 0 16px; border-left: 6px solid; }}
.mrd-banner .title {{ font-size: 19px; font-weight: 700; }}
.mrd-banner ul {{ margin: 8px 0 0 18px; padding: 0; }}
.stButton > button[kind="primary"] {{ background-color: {BLUE}; border-color: {BLUE}; }}
</style>
"""


def apply_theme() -> None:
    st.markdown(_CSS, unsafe_allow_html=True)


def decision_banner(decision: str, reasons: list[str]) -> None:
    color, label, icon = DECISION_STYLE.get(decision, (TEXT, decision, "•"))
    items = "".join(f"<li>{r}</li>" for r in reasons)
    st.markdown(
        f"<div class='mrd-banner' style='border-color:{color};background:{color}14'>"
        f"<div class='title' style='color:{color}'>{icon} {label}</div>"
        f"<ul>{items}</ul></div>",
        unsafe_allow_html=True,
    )


def stat_card(title: str, value, color: str = TEXT) -> None:
    st.markdown(
        f"<div class='mrd-card'><h3>{title}</h3><div class='value' style='color:{color}'>{value}</div></div>",
        unsafe_allow_html=True,
    )


def handle_error(exc: Exception) -> None:
    st.error(str(exc))
    st.stop()
