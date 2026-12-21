"""Page 5: How the AI Works (with verified dataset & real Argo accuracy metrics)."""

from __future__ import annotations

import json

import pandas as pd
import streamlit as st

from components.app_state import get_prediction_service
from components.charts import make_feature_importance_chart, make_leaf_distribution_chart
from components.header import inject_theme, render_page_header
from components.input_forms import render_model_feature_inputs
from components.metric_cards import render_kpi_card
from components.sidebar import render_sidebar
from config.settings import EVAL_METRICS_PATH

inject_theme()
render_sidebar()

svc = get_prediction_service()
eval_data = (
    json.loads(EVAL_METRICS_PATH.read_text(encoding="utf-8"))
    if EVAL_METRICS_PATH.exists()
    else None
)

render_page_header(
    "How the AI Works & Accuracy",
    "Verified accuracy against the SIH Dataset and independent Indian Argo ocean buoys, plus clear explanations of what drives each prediction.",
    badges=["Explainable AI", "Argo Validated", "Real Measured R²"],
)

_FRIENDLY_FEATURES = {
    "latitude": "Latitude (°N)",
    "longitude": "Longitude (°E)",
    "depth": "Water Depth",
    "day_of_year": "Time of Year (Day)",
    "month": "Month",
    "season": "Season",
    "elevation": "Seafloor Depth",
    "thetao": "Water Temperature",
    "so": "Salinity",
    "uo": "Eastward Current",
    "vo": "Northward Current",
    "current_magnitude": "Current Speed",
    "current_direction": "Current Direction",
    "chl": "Chlorophyll-a",
    "o2": "Dissolved Oxygen",
    "no3": "Nitrate",
    "po4": "Phosphate",
    "si": "Silicate",
    "nppv": "Primary Production",
}

k1, k2, k3, k4 = st.columns(4)
with k1:
    render_kpi_card("AI Algorithm", "Random Forest", "100 decision trees per model", accent="ocean")
with k2:
    if eval_data:
        tr = eval_data["independent_argo_validation"]["temperature_4input_vs_argo"]
        render_kpi_card("Temp Accuracy", f"R² {tr['r2']:.3f}", f"MAE {tr['mae']:.2f} °C vs real Argo floats", accent="seafoam")
    else:
        render_kpi_card("Live Models", "10 Primary", "+ 4 earlier baseline copies", accent="teal")
with k3:
    if eval_data:
        sr = eval_data["independent_argo_validation"]["salinity_4input_vs_argo"]
        render_kpi_card("Salinity Accuracy", f"R² {sr['r2']:.3f}", f"MAE {sr['mae']:.2f} PSU vs real Argo floats", accent="teal")
    else:
        render_kpi_card("Inputs Per Model", "13 Signals", "Location, depth, date & readings", accent="deep")
with k4:
    render_kpi_card("Dataset Window", "May–Dec '23", "31 May 2023 – 31 Dec 2023 (0.5–902 m)", accent="deep")

st.markdown("### ")

tab_acc, tab_drivers, tab_ranges, tab_list, tab_compare = st.tabs(
    ["Measured Accuracy", "What Drives Predictions?", "Learned Value Ranges", "Model List", "Baseline Comparison"]
)

with tab_acc:
    if not eval_data:
        st.info("No evaluation metrics file found at `config/evaluation_metrics.json`.")
    else:
        argo = eval_data["independent_argo_validation"]
        st.markdown("#### Independent Real-World Validation (Indian Argo Floats — 4 Inputs Only)")
        st.caption(
            f"Tested against **{argo['evaluated_sample_rows']}** randomly sampled QC=1 real ocean buoy "
            f"observations (out of **{argo['total_qc1_in_domain_rows']:,}** valid rows inside 5–15°N, 80–92°E, 0.5–902 m). "
            "These buoy readings are **completely independent** of the Copernicus training grid."
        )
        ac1, ac2 = st.columns(2)
        at = argo["temperature_4input_vs_argo"]
        asal = argo["salinity_4input_vs_argo"]
        with ac1:
            render_kpi_card(
                "Temperature vs. Argo Buoys",
                f"R² = {at['r2']:.4f}",
                f"MAE: {at['mae']:.3f} °C · RMSE: {at['rmse']:.3f} °C",
                accent="ocean",
            )
        with ac2:
            render_kpi_card(
                "Salinity vs. Argo Buoys",
                f"R² = {asal['r2']:.4f}",
                f"MAE: {asal['mae']:.3f} PSU · RMSE: {asal['rmse']:.3f} PSU",
                accent="seafoam",
            )

        st.markdown("#### All 10 Parameters on SIH Dataset Sample")
        st.caption(
            "Comparison of **4-Input Coupled** mode (`Date, Depth, Lat, Lon` only; `n=150`, "
            f"**{eval_data['coupled_4input_vs_copernicus']['convergence_pct']}% converged**) vs. "
            "**Direct 13-Input** mode (`n=2,160`). Note: original train/test split indices were not "
            "saved, so some Copernicus rows may overlap training data."
        )
        acc_rows = []
        coupled_m = eval_data["coupled_4input_vs_copernicus"]["metrics"]
        indiv_m = eval_data["individual_models"]
        for mid, cm in coupled_m.items():
            im = indiv_m[mid]
            info = svc.loader.get_model_info(mid)
            acc_rows.append(
                {
                    "Ocean Variable": info.display_name,
                    "Unit": info.unit,
                    "4-Input R²": cm["r2"],
                    "4-Input MAE": cm["mae"],
                    "13-Input R²": im["r2"],
                    "13-Input MAE": im["mae"],
                }
            )
        st.dataframe(pd.DataFrame(acc_rows), width="stretch", hide_index=True)

with tab_drivers:
    sel_id = st.selectbox(
        "Pick an ocean variable to inspect",
        options=svc.loader.list_model_ids(role="primary"),
        format_func=lambda mid: svc.loader.get_model_info(mid).display_name,
        key="ins_model_id",
    )
    info = svc.loader.get_model_info(sel_id)
    top_three = sorted(info.feature_importances.items(), key=lambda x: x[1], reverse=True)[:3]
    summary_text = ", ".join(
        f"**{_FRIENDLY_FEATURES.get(k, k)}** ({v * 100:.0f}%)" for k, v in top_three
    )
    st.info(f"**Easy takeaway:** {info.display_name} depends most strongly on {summary_text}.")
    if info.feature_importances:
        st.plotly_chart(
            make_feature_importance_chart(
                info.feature_importances,
                info.display_name,
                friendly_labels=_FRIENDLY_FEATURES,
            ),
            width="stretch",
        )
    with st.expander("Technical details (hyperparameters, split bounds & file hash)", expanded=False):
        st.caption(
            f"File: `{info.filename}` · Training rows: **{info.training_samples_count:,}** · "
            f"SHA-256: `{info.sha256}`"
        )
        c1, c2 = st.columns(2)
        with c1:
            st.markdown("**Hyperparameters**")
            st.dataframe(
                pd.DataFrame([{"Parameter": k, "Value": str(v)} for k, v in info.hyperparameters.items()]),
                width="stretch",
                hide_index=True,
            )
        with c2:
            st.markdown("**Trained Input Ranges**")
            brows = [
                {
                    "Feature": _FRIENDLY_FEATURES.get(fn, fn),
                    "Min": info.feature_split_bounds.get(fn, {}).get("min_split"),
                    "Max": info.feature_split_bounds.get(fn, {}).get("max_split"),
                }
                for fn in info.feature_names_in
            ]
            st.dataframe(pd.DataFrame(brows), width="stretch", hide_index=True)

with tab_ranges:
    st.caption(
        "Each bar shows the actual output range seen inside the trained model's decision trees "
        "(cyan = typical P01–P99 range, amber diamond = median)."
    )
    cat_filter = st.radio(
        "Group",
        options=["biogeochemical", "physical"],
        format_func=lambda c: "Marine Life & Nutrients" if c == "biogeochemical" else "Physical Ocean",
        horizontal=True,
        key="dist_cat",
    )
    leaf_rows = []
    for mid in svc.loader.list_model_ids(role="primary", category=cat_filter):
        info = svc.loader.get_model_info(mid)
        ls = info.leaf_value_stats
        if ls:
            leaf_rows.append(
                {
                    "label": f"{info.display_name} ({info.unit})",
                    "min": ls["min"],
                    "p01": ls["p01"],
                    "median": ls["median"],
                    "p99": ls["p99"],
                    "max": ls["max"],
                }
            )
    if leaf_rows:
        st.plotly_chart(make_leaf_distribution_chart(leaf_rows), width="stretch")

with tab_list:
    rows = []
    for mid in svc.loader.list_model_ids():
        info = svc.loader.get_model_info(mid)
        av = svc.loader.get_availability(mid)
        r2_val = eval_data["individual_models"].get(mid, {}).get("r2") if eval_data else None
        rows.append(
            {
                "Ocean Variable": info.display_name,
                "Group": "Physical" if info.category == "physical" else "Marine Life & Nutrients",
                "Version": "Primary" if info.role == "primary" else "Earlier Baseline",
                "Training Rows": info.training_samples_count,
                "R² (Sample)": r2_val,
                "Unit": info.unit,
                "Status": av.status.upper(),
            }
        )
    st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)

with tab_compare:
    st.caption(
        "Compare the 4 primary physical models (132,688 training rows) against the 4 earlier baseline models (94,880 rows)."
    )
    pairs = [
        ("temperature", "thetao_rf_baseline"),
        ("salinity", "so_rf_baseline"),
        ("u_current", "uo_rf_baseline"),
        ("v_current", "vo_rf_baseline"),
    ]
    ref_phys = svc.loader.get_model_info("temperature")
    c_inputs, c_sea = render_model_feature_inputs(ref_phys, key_prefix="cmp_phys")
    if st.button("Compare Primary vs. Baseline", type="primary", key="btn_cmp"):
        cmp_rows = []
        with st.spinner("Running both sets of models..."):
            for prim_id, base_id in pairs:
                try:
                    rp = svc.predict(prim_id, c_inputs, season_override=c_sea)
                    rb = svc.predict(base_id, c_inputs, season_override=c_sea)
                    cmp_rows.append(
                        {
                            "Variable": rp.display_name,
                            "Unit": rp.unit,
                            "Primary Model": round(rp.predicted_value, 4),
                            "Earlier Baseline": round(rb.predicted_value, 4),
                            "Difference": round(rp.predicted_value - rb.predicted_value, 4),
                        }
                    )
                except Exception as exc:
                    st.error(f"Comparison error for {prim_id}: {exc}")
        if cmp_rows:
            st.dataframe(pd.DataFrame(cmp_rows), width="stretch", hide_index=True)
