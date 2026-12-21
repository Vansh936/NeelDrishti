"""Page 2: Predict Ocean Conditions (4 inputs -> all 10 Bay of Bengal parameters)."""

from __future__ import annotations

import datetime as dt

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from components.app_state import get_prediction_service
from components.header import inject_theme, render_page_header, render_section_heading
from components.metric_cards import render_derived_current_card, render_kpi_card
from components.sidebar import render_sidebar
from config.settings import LAT_MAX, LAT_MIN, LON_MAX, LON_MIN, TRAIN_DOY_MIN
from core.coupled_predictor import (
    BIO_MODEL_IDS,
    PHYS_MODEL_IDS,
    predict_all_from_4_inputs,
)

inject_theme()
render_sidebar()

svc = get_prediction_service()

render_page_header(
    "Predict Ocean Conditions",
    "Estimate all 10 Bay of Bengal ocean variables for an unreachable spot using just Date, Depth, Latitude, and Longitude.",
    badges=["4 Inputs → All 10 Data", "Nearest Station Support"],
)

st.markdown("**Enter the unreachable ocean location**")
c1, c2, c3, c4 = st.columns(4)
q_lat = c1.number_input(
    "Latitude (°N)", float(LAT_MIN), float(LAT_MAX), 10.50, 0.1, format="%.2f",
    help="Inside Bay of Bengal: 5°N to 15°N", key="q_lat",
)
q_lon = c2.number_input(
    "Longitude (°E)", float(LON_MIN), float(LON_MAX), 86.50, 0.1, format="%.2f",
    help="Inside Bay of Bengal: 80°E to 92°E", key="q_lon",
)
q_depth = c3.number_input(
    "Water Depth (m)", 0.5, 902.3, 50.0, 5.0, format="%.1f",
    help="Verified dataset depth range: 0.5 m to 902.3 m (NPP splits up to ~317 m).", key="q_depth",
)
q_date = c4.date_input(
    "Date (2023 Dataset)", value=dt.date(2023, 9, 15),
    min_value=dt.date(2023, 5, 31), max_value=dt.date(2023, 12, 31),
    help="Verified from General Info.txt: 31 May 2023 to 31 Dec 2023.", key="q_date",
)

if q_date.timetuple().tm_yday < TRAIN_DOY_MIN:
    st.warning(
        f"**{q_date.strftime('%b %d')}** is outside the trained window (May 31 – Dec 31). "
        "Predictions will be flagged as estimates."
    )

# Optional nearest known ocean data (CSV upload OR quick manual station values)
nearest_df: pd.DataFrame | None = None
seed_phys: dict[str, float] | None = None
elevation_val: float | None = None

with st.expander("Optional: Anchor with nearest reachable ocean data (recommended for best accuracy)", expanded=False):
    anchor_mode = st.radio(
        "How would you like to provide nearest known data?",
        options=[
            "Automatic (use trained Bay of Bengal baseline)",
            "Upload known-ocean CSV",
            "Enter nearest station readings",
        ],
        horizontal=False,
        key="q_anchor_mode",
    )
    if anchor_mode == "Upload known-ocean CSV":
        st.caption(
            "Upload a CSV containing known ocean points (`latitude`, `longitude`, plus any of: "
            "`depth`, `elevation`, `thetao`, `so`, `uo`, `vo`). The app automatically picks the closest point."
        )
        uploaded = st.file_uploader("Upload CSV", type=["csv"], key="q_csv")
        if uploaded is not None:
            try:
                nearest_df = pd.read_csv(uploaded)
                st.success(f"Loaded **{len(nearest_df):,}** known ocean rows.")
            except Exception as exc:
                st.error(f"Could not read CSV: {exc}")
    elif anchor_mode == "Enter nearest station readings":
        st.caption(
            "These values only initialize the nearest ocean context before the AI refines all 10 variables at your target spot."
        )
        sc = st.columns(5)
        seed_phys = {
            "thetao": sc[0].number_input("Temp (°C)", 5.79, 31.46, 28.4, 0.5, key="qs_t"),
            "so": sc[1].number_input("Salinity (PSU)", 29.40, 35.74, 34.29, 0.1, key="qs_s"),
            "uo": sc[2].number_input("East Flow (m/s)", -1.24, 1.83, 0.00, 0.05, key="qs_u"),
            "vo": sc[3].number_input("North Flow (m/s)", -1.45, 2.01, -0.01, 0.05, key="qs_v"),
        }
        elevation_val = sc[4].number_input("Seafloor (m)", -4352.0, 0.0, -3377.0, 50.0, key="qs_e")

st.markdown("")
if st.button("Predict All 10 Ocean Parameters", type="primary", key="btn_predict_all_4"):
    try:
        with st.spinner("Running coupled ocean AI refinement..."):
            res = predict_all_from_4_inputs(
                svc,
                latitude=q_lat,
                longitude=q_lon,
                depth=q_depth,
                obs_date=q_date,
                elevation=elevation_val,
                seed_phys=seed_phys,
                nearest_df=nearest_df,
                max_iterations=6,
            )

        status_text = (
            f"Converged in **{res.iterations_run}** step(s)"
            if res.converged
            else f"Stopped after **{res.iterations_run}** steps (ΔT = {res.final_delta_temp:.2f}°C)"
        )
        st.success(
            f"Predicted all **10 ocean parameters** at **{q_lat:.2f}°N, {q_lon:.2f}°E, {q_depth:.0f} m** "
            f"on **{q_date.strftime('%b %d, %Y')}** · {status_text}"
        )
        st.caption(
            f"**Data basis:** {res.seed_source} · *Coupled Iterative ML Estimate.*"
        )

        for w in res.warnings:
            st.warning(w)

        pin_fig = go.Figure()
        pin_fig.add_trace(
            go.Scattergeo(
                lat=[LAT_MIN, LAT_MIN, LAT_MAX, LAT_MAX, LAT_MIN],
                lon=[LON_MIN, LON_MAX, LON_MAX, LON_MIN, LON_MIN],
                mode="lines",
                line=dict(color="#088395", width=2),
                fill="toself",
                fillcolor="rgba(8,131,149,0.12)",
                name="Study Region",
                hoverinfo="skip",
            )
        )
        pin_fig.add_trace(
            go.Scattergeo(
                lat=[q_lat], lon=[q_lon], mode="markers+text",
                marker=dict(size=12, color="#D9480F", symbol="diamond", line=dict(color="#FFF", width=1.5)),
                text=["Target (unreachable)"], textposition="top center", name="Target Spot",
            )
        )
        if res.nearest_station is not None:
            ns = res.nearest_station
            pin_fig.add_trace(
                go.Scattergeo(
                    lat=[ns.station_lat], lon=[ns.station_lon], mode="markers+text",
                    marker=dict(size=11, color="#0B7A67", symbol="circle", line=dict(color="#FFF", width=1.5)),
                    text=[f"Nearest ({ns.distance_km:.1f} km)"], textposition="bottom center",
                    name="Nearest Station",
                )
            )
            pin_fig.add_trace(
                go.Scattergeo(
                    lat=[ns.station_lat, q_lat], lon=[ns.station_lon, q_lon],
                    mode="lines", line=dict(color="#0B7A67", width=2, dash="dot"),
                    showlegend=False, hoverinfo="skip",
                )
            )
        pin_fig.update_geos(
            projection_type="natural earth", lataxis_range=[2, 19], lonaxis_range=[76, 96],
            showland=True, landcolor="#DCE9EE", showocean=True, oceancolor="#CBE7F2",
            showcoastlines=True, coastlinecolor="#1E4E63", resolution=50,
        )
        pin_fig.update_layout(height=280, margin=dict(l=8, r=8, t=12, b=8), paper_bgcolor="#FFFFFF")

        render_section_heading("Physical Ocean Conditions")
        pcols = st.columns(4)
        for idx, mid in enumerate(PHYS_MODEL_IDS):
            pr = res.predictions[mid]
            with pcols[idx]:
                render_kpi_card(
                    pr.display_name,
                    f"{pr.predicted_value:.3f}",
                    pr.unit,
                    accent="ocean",
                )
        st.markdown("")
        dc_left, dc_right = st.columns([1.2, 1.0])
        with dc_left:
            render_derived_current_card(res.derived_current)
        with dc_right:
            st.plotly_chart(pin_fig, width="stretch")

        render_section_heading("Marine Life & Nutrients")
        bcols1 = st.columns(3)
        for idx, mid in enumerate(BIO_MODEL_IDS[:3]):
            pr = res.predictions[mid]
            with bcols1[idx]:
                render_kpi_card(
                    pr.display_name,
                    f"{pr.predicted_value:.3f}",
                    pr.unit,
                    accent="seafoam",
                )
        st.markdown("")
        bcols2 = st.columns(3)
        for idx, mid in enumerate(BIO_MODEL_IDS[3:]):
            pr = res.predictions[mid]
            with bcols2[idx]:
                render_kpi_card(
                    pr.display_name,
                    f"{pr.predicted_value:.3f}",
                    pr.unit,
                    accent="teal",
                )

        st.markdown("")
        export_rows = [
            {
                "parameter": pr.display_name,
                "variable": pr.variable,
                "predicted_value": round(pr.predicted_value, 6),
                "unit": pr.unit,
                "latitude": q_lat,
                "longitude": q_lon,
                "depth_m": q_depth,
                "date": str(q_date),
                "method": res.data_origin,
                "seed_source": res.seed_source,
            }
            for pr in res.predictions.values()
        ]
        st.download_button(
            "Download All 10 Predictions (CSV)",
            data=pd.DataFrame(export_rows).to_csv(index=False).encode("utf-8"),
            file_name=f"neeldrishti_4input_{q_lat:.1f}N_{q_lon:.1f}E_{int(q_depth)}m.csv",
            mime="text/csv",
        )

        with st.expander("How the AI settled on these numbers (convergence log)", expanded=False):
            st.caption(
                "Each round uses the real biogeochemical models to update nutrients/chlorophyll/oxygen, "
                "then feeds those into the real physical models to refine temperature, salinity, and currents."
            )
            st.dataframe(pd.DataFrame(res.convergence_history), width="stretch", hide_index=True)

    except Exception as exc:
        st.error(f"Could not predict: {exc}")
