"""Page 6: About NeelDrishti (clear unreachable-ocean problem statement)."""

from __future__ import annotations

import streamlit as st

from components.header import inject_theme, render_page_header, render_section_heading
from components.metric_cards import render_kpi_card
from components.sidebar import render_sidebar

inject_theme()
render_sidebar()

render_page_header(
    "About NeelDrishti",
    "Filling unreachable ocean data gaps in the Bay of Bengal using just Date, Depth, Latitude, and Longitude.",
    badges=["Bay of Bengal", "Copernicus Marine", "GEBCO Bathymetry"],
)

c1, c2, c3 = st.columns(3)
with c1:
    render_kpi_card(
        "The Problem",
        "Ocean Gaps",
        "Some parts of the Bay of Bengal are hard or costly to sample directly.",
        accent="ocean",
    )
with c2:
    render_kpi_card(
        "The Solution",
        "4 Simple Inputs",
        "Use nearby known ocean data & coupled AI models to estimate unreachable spots.",
        accent="teal",
    )
with c3:
    render_kpi_card(
        "The Data Sources",
        "Copernicus + GEBCO",
        "Real ocean physics, biogeochemistry & seafloor elevation data.",
        accent="seafoam",
    )

st.markdown("### ")
render_section_heading(
    "How Our Coupled AI Estimates All 10 Parameters",
    "Physical water conditions and marine life influence each other — so we refine them together in a loop.",
)

d1, d2, d3 = st.columns([1.2, 0.4, 1.2])
with d1:
    st.markdown(
        """
        <div class="nd-flow-box" style="border-top: 4px solid #088395;">
            <div style="font-size:1.4rem;">🌊</div>
            <div style="font-weight:700; color:#062A3E; margin:0.2rem 0;">Physical Conditions</div>
            <div style="font-size:0.85rem; color:#46687A;">
                Temperature · Salinity<br>Eastward &amp; Northward Currents
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
with d2:
    st.markdown(
        "<div style='text-align:center; font-size:2rem; color:#088395; padding-top:1.4rem;'>⇄</div>",
        unsafe_allow_html=True,
    )
with d3:
    st.markdown(
        """
        <div class="nd-flow-box" style="border-top: 4px solid #169873;">
            <div style="font-size:1.4rem;">🌿</div>
            <div style="font-weight:700; color:#062A3E; margin:0.2rem 0;">Marine Life &amp; Nutrients</div>
            <div style="font-size:0.85rem; color:#46687A;">
                Chlorophyll · Oxygen · Nitrate<br>Phosphate · Silicate · Production
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

st.markdown("### ")
left, right = st.columns(2)
with left:
    st.markdown(
        """
        <div class="nd-param-box">
            <div class="nd-param-title">Why This Approach Is Honest &amp; Reliable</div>
            <div class="nd-card-sub">
                <ul style="padding-left:1.15rem; margin:0.4rem 0 0 0; line-height:1.65;">
                    <li><strong>Uses only real recovered models:</strong> All 14 files in <code>SIH Model</code> stay untouched and SHA-256 verified.</li>
                    <li><strong>Nearest-station support:</strong> Upload a CSV of reachable ocean data and the app automatically finds the nearest point by distance (km).</li>
                    <li><strong>Convergence transparency:</strong> Every 4-input run reports how many iterations it took to settle.</li>
                    <li><strong>Verified accuracy:</strong> Independently validated against real Indian Argo ocean buoys (Temp R² = 0.984, Salinity R² = 0.931).</li>
                </ul>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
with right:
    st.markdown(
        """
        <div class="nd-param-box nd-param-box-bio">
            <div class="nd-param-title">Known Limits &amp; Future Scope</div>
            <div class="nd-card-sub">
                <ul style="padding-left:1.15rem; margin:0.4rem 0 0 0; line-height:1.65;">
                    <li><strong>Transition zones (~100 m):</strong> Supplying the nearest known reading gives much sharper thermocline accuracy.</li>
                    <li><strong>Missing variable:</strong> Sea Surface Height (<code>zos</code>) model file was not present in the recovered folder.</li>
                    <li><strong>Season window:</strong> Trained on May 31 – Dec 31; future versions should add Jan–May data.</li>
                    <li><strong>Direct 4-input models:</strong> Re-training on fresh Copernicus/GEBCO data can add standalone spatial interpolators and full R²/RMSE benchmarks.</li>
                </ul>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
