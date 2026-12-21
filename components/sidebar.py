"""Calm, presenter-friendly deep-ocean sidebar."""

from __future__ import annotations

import streamlit as st

from components.app_state import get_prediction_service
from config.settings import LAT_MAX, LAT_MIN, LON_MAX, LON_MIN


def render_sidebar() -> None:
    """Render ocean brand block and concise study-region summary."""
    svc = get_prediction_service()
    primary_status = svc.loader.get_all_availability(include_baselines=False)
    avail_count = sum(1 for s in primary_status if s.status in ("ready", "loaded"))

    with st.sidebar:
        st.markdown(
            """
            <div class="nd-brand">
                <div class="nd-brand-title">🌊 NeelDrishti</div>
                <div class="nd-brand-sub">Bay of Bengal Ocean Explorer</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.markdown(
            f"""
            <div class="nd-sidebar-stat">
                <strong>Region:</strong> Bay of Bengal<br>
                <strong>Bounds:</strong> {LAT_MIN:.0f}°–{LAT_MAX:.0f}°N, {LON_MIN:.0f}°–{LON_MAX:.0f}°E<br>
                <strong>Ready Models:</strong> {avail_count} / {len(primary_status)} ocean variables<br>
                <strong>Depth Range:</strong> 0.5 – 902.3 m<br>
                <strong>Dataset Dates:</strong> 31 May – 31 Dec 2023
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.divider()
        st.caption(
            "All predictions come from recovered Random Forest models trained on "
            "Copernicus Marine & GEBCO ocean data."
        )
