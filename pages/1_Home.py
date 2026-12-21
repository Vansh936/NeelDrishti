"""Page 1: NeelDrishti Overview (4-input unreachable ocean area story)."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from components.app_state import get_prediction_service
from components.charts import make_study_region_map
from components.header import inject_theme, render_page_header, render_section_heading
from components.metric_cards import render_kpi_card, render_step_card
from components.sidebar import render_sidebar

inject_theme()
render_sidebar()

svc = get_prediction_service()
primary_models = svc.get_primary_models()
baseline_models = svc.get_baseline_models()
availability = svc.loader.get_all_availability(include_baselines=True)
avail_primary = sum(
    1 for a in availability if a.role == "primary" and a.status in ("ready", "loaded")
)

render_page_header(
    "NeelDrishti — Bay of Bengal Ocean Explorer",
    "Estimate all 10 ocean conditions for unreachable parts of the Bay of Bengal using just Date, Depth, Latitude, and Longitude.",
    badges=["Bay of Bengal", "4 Simple Inputs", "10 Ocean Parameters"],
)

c1, c2, c3, c4 = st.columns(4)
with c1:
    render_kpi_card(
        "Inputs Needed",
        "Just 4",
        "Date, depth, latitude & longitude",
        accent="teal",
    )
with c2:
    render_kpi_card(
        "Predicted Outputs",
        f"{avail_primary} Live",
        "4 physical + 6 marine-life variables",
        accent="ocean",
    )
with c3:
    render_kpi_card(
        "Dataset Depth",
        "0.5 – 902 m",
        "Exact range from physics & BGC NetCDF files",
        accent="deep",
    )
with c4:
    render_kpi_card(
        "Dataset Window",
        "May–Dec '23",
        "31 May 2023 – 31 Dec 2023 (215 days)",
        accent="coral",
    )

st.markdown("### ")

left, right = st.columns([1.15, 1.0])
with left:
    st.plotly_chart(make_study_region_map(height=395), width="stretch")

with right:
    render_section_heading(
        "How It Fills Unreachable Ocean Areas",
        "Only 4 simple inputs — optionally anchored by your nearest known ocean station.",
    )
    render_step_card(
        1,
        "Enter the Unreachable Spot",
        "Give the target Date, Water Depth, Latitude, and Longitude inside the Bay of Bengal.",
    )
    render_step_card(
        2,
        "Use Nearest Known Ocean Data (Optional)",
        "Upload your known-area CSV to automatically match the nearest station — or let the app start from a neutral ocean seed.",
    )
    render_step_card(
        3,
        "Get All 10 Conditions Together",
        "Our coupled AI models refine physical and marine-life values until they settle consistently.",
    )

    st.markdown("**Start Exploring:**")
    b1, b2, b3 = st.columns(3)
    with b1:
        st.page_link("pages/2_Ocean_Predictions.py", label="Predict All 10", icon="📈")
    with b2:
        st.page_link("pages/3_Interactive_Maps.py", label="Maps", icon="🗺️")
    with b3:
        st.page_link("pages/4_Ocean_Profiles.py", label="Profiles", icon="📊")

st.markdown("### ")
render_section_heading(
    "What NeelDrishti Predicts Together",
    "All 10 verified ocean variables split cleanly into two connected groups.",
)

p1, p2 = st.columns(2)
with p1:
    st.markdown(
        """
        <div class="nd-param-box">
            <div class="nd-param-title">🌊 Physical Ocean Conditions (4)</div>
            <div class="nd-param-sub">How warm, salty, and fast-moving the water is.</div>
            <div>
                <span class="nd-chip">Water Temperature (°C)</span>
                <span class="nd-chip">Salinity (PSU)</span>
                <span class="nd-chip">Eastward Current (m/s)</span>
                <span class="nd-chip">Northward Current (m/s)</span>
            </div>
            <div class="nd-card-sub" style="margin-top:0.45rem;">
                Also computes <strong>Current Speed</strong> and <strong>Compass Direction</strong> automatically.
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
with p2:
    st.markdown(
        """
        <div class="nd-param-box nd-param-box-bio">
            <div class="nd-param-title">🌿 Marine Life &amp; Nutrients (6)</div>
            <div class="nd-param-sub">Oxygen, microscopic plant life, and nutrient levels.</div>
            <div>
                <span class="nd-chip nd-chip-bio">Chlorophyll-a (mg/m³)</span>
                <span class="nd-chip nd-chip-bio">Dissolved Oxygen</span>
                <span class="nd-chip nd-chip-bio">Nitrate</span>
                <span class="nd-chip nd-chip-bio">Phosphate</span>
                <span class="nd-chip nd-chip-bio">Silicate</span>
                <span class="nd-chip nd-chip-bio">Primary Production</span>
            </div>
            <div class="nd-card-sub" style="margin-top:0.45rem;">
                Helps study ocean health, oxygen-minimum zones, and productivity.
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

st.markdown("### ")
with st.expander("Technical status & model inventory (for project review)", expanded=False):
    st.caption(
        f"**{avail_primary} primary models** + **{len(baseline_models)} earlier RF baselines** verified "
        "by SHA-256 hash. Because no standalone 4-input model survived recovery, 4-input predictions "
        "use iterative coupling between the verified physical and biogeochemical forests. "
        "Sea Surface Height (`zos`) was not present in `SIH Model`."
    )
    rows = []
    for a in availability:
        info = svc.loader.get_model_info(a.model_id)
        rows.append(
            {
                "Parameter": a.display_name,
                "Group": a.category.title(),
                "Role": a.role.title(),
                "Unit": info.unit,
                "Training Samples": info.training_samples_count,
                "Status": a.status.upper(),
            }
        )
    st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)
