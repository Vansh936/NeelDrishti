"""Page 4: Depth Profiles (surface-to-deep charts from just Lat, Lon & Date!)."""

from __future__ import annotations

import datetime as dt

import pandas as pd
import streamlit as st

from components.app_state import get_prediction_service
from components.charts import make_depth_profile_chart
from components.header import inject_theme, render_page_header
from components.sidebar import render_sidebar
from config.settings import LAT_MAX, LAT_MIN, LON_MAX, LON_MIN, TRAIN_DOY_MIN
from core.coupled_predictor import MODEL_TO_VAR, predict_profile_from_4_inputs

inject_theme()
render_sidebar()

svc = get_prediction_service()

render_page_header(
    "Depth Profiles",
    "Pick any spot and date in the Bay of Bengal to see how temperature, oxygen, chlorophyll, and nutrients change with depth.",
    badges=["Just Lat, Lon & Date", "Surface to Deep"],
)

_DEPTH_PRESETS = {
    "Surface to 150 m (Upper Ocean)": "1, 5, 10, 20, 35, 50, 75, 100, 125, 150",
    "Surface to 300 m (Photic & Thermocline)": "1, 10, 25, 50, 75, 100, 150, 200, 250, 300",
    "Surface to 900 m (Full Dataset Range)": "1, 10, 25, 50, 75, 100, 150, 200, 300, 500, 750, 900",
    "Custom depths": "",
}

c1, c2, c3, c4 = st.columns(4)
p_lat = c1.number_input("Latitude (°N)", float(LAT_MIN), float(LAT_MAX), 10.50, 0.1, format="%.2f", key="pf_lat")
p_lon = c2.number_input("Longitude (°E)", float(LON_MIN), float(LON_MAX), 86.50, 0.1, format="%.2f", key="pf_lon")
p_date = c3.date_input(
    "Date (2023 Dataset)", value=dt.date(2023, 9, 15),
    min_value=dt.date(2023, 5, 31), max_value=dt.date(2023, 12, 31),
    help="Verified from General Info.txt: 31 May 2023 to 31 Dec 2023.", key="pf_date",
)
preset_choice = c4.selectbox("Depth Range", options=list(_DEPTH_PRESETS.keys()), index=2, key="prof_preset")

if preset_choice == "Custom depths":
    depth_text = st.text_input(
        "Custom depths (meters, comma-separated)",
        value="5, 25, 50, 100, 200, 400",
        key="prof_depths_custom",
    )
else:
    depth_text = _DEPTH_PRESETS[preset_choice]

if p_date.timetuple().tm_yday < TRAIN_DOY_MIN:
    st.warning(
        f"**{p_date.strftime('%b %d')}** is outside the trained window (May 31 – Dec 31). Profiles are estimates."
    )

all_ids = svc.loader.list_model_ids(role="primary")
sel_ids = st.multiselect(
    "Ocean variables to plot",
    options=all_ids,
    default=["temperature", "dissolved_oxygen", "chlorophyll", "nitrate"],
    format_func=lambda mid: svc.loader.get_model_info(mid).display_name,
    key="prof_sel_all",
)

if not sel_ids:
    st.info("Select at least one ocean variable above to plot.")
    st.stop()

try:
    parsed_depths = [float(x.strip()) for x in depth_text.split(",") if x.strip()]
except ValueError:
    st.error("Please enter valid comma-separated depth numbers in meters.")
    st.stop()

if not parsed_depths:
    st.error("Enter at least one non-negative depth value.")
    st.stop()

if st.button("Plot Depth Profiles", type="primary", key="btn_gen_prof"):
    try:
        with st.spinner(f"Evaluating all ocean layers across {len(parsed_depths)} depths..."):
            prof_df, warnings, max_dt = predict_profile_from_4_inputs(
                svc,
                latitude=p_lat,
                longitude=p_lon,
                obs_date=p_date,
                depths=parsed_depths,
                iterations=5,
            )
        for w in warnings:
            st.warning(w)
        st.caption(
            f"Computed using coupled iterative AI refinement from surface to deep water "
            f"(max last temperature shift: **{max_dt:.2f}°C**)."
        )

        pcols = st.columns(2)
        for idx, mid in enumerate(sel_ids):
            info = svc.loader.get_model_info(mid)
            var_col = MODEL_TO_VAR[mid]
            max_split = info.feature_split_bounds.get("depth", {}).get("max_split")
            single_df = prof_df[["depth_m", var_col]].rename(columns={var_col: "predicted_value"})
            with pcols[idx % 2]:
                st.plotly_chart(
                    make_depth_profile_chart(
                        single_df,
                        info.display_name,
                        info.unit,
                        max_trained_depth=max_split,
                    ),
                    width="stretch",
                )

        with st.expander("View all 10 variables table", expanded=False):
            st.dataframe(prof_df, width="stretch", hide_index=True)

        st.download_button(
            "Download Depth Profile (CSV)",
            data=prof_df.to_csv(index=False).encode("utf-8"),
            file_name=f"neeldrishti_profile_{p_lat:.1f}N_{p_lon:.1f}E_{p_date}.csv",
            mime="text/csv",
        )
    except Exception as exc:
        st.error(f"Could not generate depth profile: {exc}")
