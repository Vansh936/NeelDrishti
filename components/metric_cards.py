"""Clean ocean-styled KPI cards, step cards, and prediction result panels."""

from __future__ import annotations

import streamlit as st

from core.prediction_engine import DerivedCurrentResult, PredictionResult

_MONTH_NAMES = [
    "", "Jan", "Feb", "Mar", "Apr", "May", "Jun",
    "Jul", "Aug", "Sep", "Oct", "Nov", "Dec",
]


def render_kpi_card(
    label: str,
    value: str,
    subtitle: str = "",
    *,
    accent: str = "ocean",
) -> None:
    """Render a neat rounded ocean KPI card."""
    accent_cls = {
        "ocean": "",
        "teal": " nd-card-teal",
        "deep": " nd-card-deep",
        "seafoam": " nd-card-seafoam",
        "coral": " nd-card-coral",
        "cyan": " nd-card-teal",
        "blue": "",
        "amber": " nd-card-coral",
    }.get(accent, "")
    sub_html = f'<div class="nd-card-sub">{subtitle}</div>' if subtitle else ""
    st.markdown(
        f"""
        <div class="nd-card{accent_cls}">
            <div class="nd-card-label">{label}</div>
            <div class="nd-card-value">{value}</div>
            {sub_html}
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_step_card(number: int, title: str, description: str) -> None:
    """Render a numbered plain-English workflow card."""
    st.markdown(
        f"""
        <div class="nd-step-card">
            <div class="nd-step-num">{number}</div>
            <div>
                <div class="nd-step-title">{title}</div>
                <div class="nd-step-desc">{description}</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_prediction_card(result: PredictionResult, *, precision: int = 3) -> None:
    """Display a clean, presenter-friendly prediction result card."""
    role_badge = (
        '<span class="nd-badge nd-badge-ok">AI Prediction</span>'
        if result.role == "primary"
        else '<span class="nd-badge nd-badge-warn">Baseline Model</span>'
    )
    lat = result.inputs_used.get("latitude")
    lon = result.inputs_used.get("longitude")
    depth = result.inputs_used.get("depth")
    mon = int(result.inputs_used.get("month", 1))
    mon_label = _MONTH_NAMES[mon] if 1 <= mon <= 12 else f"M{mon}"

    st.markdown(
        f"""
        <div class="nd-result-box">
            <div>{role_badge}</div>
            <div class="nd-card-label">{result.display_name}</div>
            <div>
                <span class="nd-result-val">{result.predicted_value:.{precision}f}</span>
                <span class="nd-result-unit">{result.unit}</span>
            </div>
            <div class="nd-card-sub">
                📍 <strong>{lat:.2f}°N, {lon:.2f}°E</strong> &nbsp;·&nbsp;
                Depth <strong>{depth:.0f} m</strong> &nbsp;·&nbsp;
                <strong>{mon_label}</strong>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    for w in result.warnings:
        st.warning(w)


def render_derived_current_card(derived: DerivedCurrentResult) -> None:
    """Display derived ocean current speed and compass direction cleanly."""
    st.markdown(
        f"""
        <div class="nd-result-box" style="border-left-color: #05BFDB;">
            <div><span class="nd-badge nd-badge-derived">Combined Current Vector</span></div>
            <div class="nd-card-label">Overall Speed &amp; Flow Direction</div>
            <div style="display:flex; gap:2.2rem; flex-wrap:wrap; margin:0.35rem 0;">
                <div>
                    <span class="nd-result-val">{derived.magnitude_ms:.3f}</span>
                    <span class="nd-result-unit">m/s</span>
                    <div class="nd-card-sub">Current Speed</div>
                </div>
                <div>
                    <span class="nd-result-val">{derived.direction_compass_deg:.0f}°</span>
                    <span class="nd-result-unit">bearing</span>
                    <div class="nd-card-sub">Direction water is flowing toward</div>
                </div>
            </div>
            <div class="nd-card-sub">
                Calculated from predicted Eastward (<code>{derived.u_value:.3f}</code> m/s)
                and Northward (<code>{derived.v_value:.3f}</code> m/s) flow components.
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
