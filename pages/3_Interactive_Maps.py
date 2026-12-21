"""Page 3: Ocean Maps (Bay of Bengal mapping from just Date & Depth!)."""

from __future__ import annotations

import datetime as dt

import streamlit as st

from components.app_state import get_prediction_service
from components.charts import (
    make_current_vector_map,
    make_grid_geo_map,
    make_grid_heatmap,
    make_study_region_map,
)
from components.header import inject_theme, render_page_header
from components.sidebar import render_sidebar
from config.settings import LAT_MAX, LAT_MIN, LON_MAX, LON_MIN, TRAIN_DOY_MIN
from core.coupled_predictor import MODEL_TO_VAR, predict_grid_from_4_inputs

inject_theme()
render_sidebar()

svc = get_prediction_service()

render_page_header(
    "Ocean Maps",
    "Map any of the 10 ocean variables — or ocean current arrows — across the Bay of Bengal using just Date and Water Depth.",
    badges=["Date + Depth Only", "All 10 Variables", "Current Arrows"],
)

mode = st.radio(
    "Choose Map View",
    options=["Ocean Variable Map", "Current Flow Arrows"],
    horizontal=True,
    key="map_mode",
)

c1, c2, c3, c4 = st.columns([1.2, 1.0, 1.6, 1.0])
m_date = c1.date_input(
    "Date (2023 Dataset)", value=dt.date(2023, 9, 15),
    min_value=dt.date(2023, 5, 31), max_value=dt.date(2023, 12, 31),
    help="Verified from General Info.txt: 31 May 2023 to 31 Dec 2023.", key="map_date",
)
m_depth = c2.number_input(
    "Water Depth (m)", 0.5, 902.3, 25.0, 5.0, format="%.1f",
    help="Verified dataset depth range: 0.5 m to 902.3 m.", key="map_depth",
)

primary_ids = svc.loader.list_model_ids(role="primary")
if mode == "Ocean Variable Map":
    sel_id = c3.selectbox(
        "Ocean Variable",
        options=primary_ids,
        format_func=lambda mid: (
            f"{svc.loader.get_model_info(mid).display_name} ({svc.loader.get_model_info(mid).unit})"
        ),
        key="map_param",
    )
    colorscale = c4.selectbox(
        "Palette",
        options=["Teal", "YlGnBu", "Deep", "Viridis", "Plasma", "RdBu_r"],
        index=0,
        key="map_cmap",
    )
else:
    c3.info("Combines **Eastward** (`uo`) and **Northward** (`vo`) flows.")
    vec_scale = c4.slider("Arrow Length", 0.5, 4.0, 1.5, 0.1, key="vec_scale")

if m_date.timetuple().tm_yday < TRAIN_DOY_MIN:
    st.warning(
        f"**{m_date.strftime('%b %d')}** is outside the trained window (May 31 – Dec 31). Map values are estimates."
    )

with st.expander("Map Area & Resolution", expanded=False):
    g1, g2, g3, g4, g5 = st.columns(5)
    lat_lo = g1.number_input("South Lat (°N)", float(LAT_MIN), float(LAT_MAX - 0.5), 5.5, 0.5, key="m_lat_lo")
    lat_hi = g2.number_input("North Lat (°N)", float(LAT_MIN + 0.5), float(LAT_MAX), 14.5, 0.5, key="m_lat_hi")
    lon_lo = g3.number_input("West Lon (°E)", float(LON_MIN), float(LON_MAX - 0.5), 80.5, 0.5, key="m_lon_lo")
    lon_hi = g4.number_input("East Lon (°E)", float(LON_MIN + 0.5), float(LON_MAX), 91.5, 0.5, key="m_lon_hi")
    grid_steps = g5.slider("Grid Size (N × N)", min_value=5, max_value=16, value=8, key="m_steps")

if lat_lo >= lat_hi or lon_lo >= lon_hi:
    st.error("Minimum latitude/longitude must be smaller than maximum latitude/longitude.")
    st.stop()

if st.button("Generate Bay of Bengal Map", type="primary", key="btn_gen_grid"):
    try:
        with st.spinner(f"Running coupled AI models across {grid_steps * grid_steps} ocean points..."):
            grid_df, warnings, max_dt = predict_grid_from_4_inputs(
                svc,
                obs_date=m_date,
                depth=m_depth,
                lat_min=lat_lo,
                lat_max=lat_hi,
                lon_min=lon_lo,
                lon_max=lon_hi,
                grid_steps=grid_steps,
                iterations=4,
            )
        for w in warnings:
            st.warning(w)
        st.caption(
            f"Computed **{len(grid_df)} points** using coupled iterative AI refinement "
            f"(max last temperature shift: **{max_dt:.2f}°C**)."
        )

        if mode == "Ocean Variable Map":
            info = svc.loader.get_model_info(sel_id)
            var_col = MODEL_TO_VAR[sel_id]
            plot_df = grid_df[["latitude", "longitude", var_col]].rename(
                columns={var_col: "predicted_value"}
            )
            mtab1, mtab2 = st.tabs(["Geographic Map", "Grid Heatmap"])
            with mtab1:
                st.plotly_chart(
                    make_grid_geo_map(plot_df, info.display_name, info.unit, colorscale=colorscale),
                    width="stretch",
                )
            with mtab2:
                st.plotly_chart(
                    make_grid_heatmap(plot_df, info.display_name, info.unit, colorscale=colorscale),
                    width="stretch",
                )
        else:
            u_df = grid_df[["latitude", "longitude", "uo"]].rename(columns={"uo": "predicted_value"})
            v_df = grid_df[["latitude", "longitude", "vo"]].rename(columns={"vo": "predicted_value"})
            st.plotly_chart(
                make_current_vector_map(u_df, v_df, scale_factor=vec_scale),
                width="stretch",
            )

        st.download_button(
            "Download All 10 Map Variables (CSV)",
            data=grid_df.to_csv(index=False).encode("utf-8"),
            file_name=f"neeldrishti_map_{m_date}_{int(m_depth)}m.csv",
            mime="text/csv",
        )
    except Exception as exc:
        st.error(f"Could not generate map: {exc}")
else:
    st.plotly_chart(
        make_study_region_map(title="Preview — Bay of Bengal Area to Map", height=390),
        width="stretch",
    )
