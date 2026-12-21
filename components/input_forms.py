"""Clean, plain-English input form helpers grounded in verified model schemas."""

from __future__ import annotations

import datetime as dt
from typing import Any

import streamlit as st

from config.settings import (
    FEATURE_SPECS,
    LAT_MAX,
    LAT_MIN,
    LON_MAX,
    LON_MIN,
    SEASON_LABELS,
    TRAIN_DOY_MIN,
    compute_current_direction_rad,
    compute_current_magnitude,
    direction_rad_to_compass_deg,
    month_to_season,
)
from core.model_loader import ModelInfo

SHORT_LABELS: dict[str, str] = {
    "latitude": "Latitude (°N)",
    "longitude": "Longitude (°E)",
    "depth": "Water Depth (m)",
    "elevation": "Seafloor Depth / Elevation (m)",
    "thetao": "Water Temperature (°C)",
    "so": "Salinity (PSU)",
    "uo": "Eastward Current (m/s)",
    "vo": "Northward Current (m/s)",
    "chl": "Chlorophyll-a (mg/m³)",
    "o2": "Dissolved Oxygen (mmol/m³)",
    "no3": "Nitrate (mmol/m³)",
    "po4": "Phosphate (mmol/m³)",
    "si": "Silicate (mmol/m³)",
    "nppv": "Primary Production (mg C/m³/day)",
}


def render_model_feature_inputs(
    model_info: ModelInfo,
    *,
    key_prefix: str = "pred",
    include_lat_lon: bool = True,
    include_depth: bool = True,
    default_date: dt.date | None = None,
) -> tuple[dict[str, Any], int | None]:
    """Render clean, guided input widgets strictly matching `model_info.feature_names_in`."""
    raw: dict[str, Any] = {}
    if default_date is None:
        default_date = dt.date(2023, 9, 15)

    st.markdown("**Step 1 — Where & When**")
    cols = st.columns(4 if (include_lat_lon and include_depth) else 3)
    cidx = 0

    if include_lat_lon and "latitude" in model_info.feature_names_in:
        spec = FEATURE_SPECS["latitude"]
        raw["latitude"] = cols[cidx % len(cols)].number_input(
            SHORT_LABELS["latitude"],
            min_value=float(LAT_MIN),
            max_value=float(LAT_MAX),
            value=float(spec["default"]),
            step=float(spec["step"]),
            format="%.2f",
            help="Choose a spot between 5°N and 15°N in the Bay of Bengal.",
            key=f"{key_prefix}_lat",
        )
        cidx += 1

    if include_lat_lon and "longitude" in model_info.feature_names_in:
        spec = FEATURE_SPECS["longitude"]
        raw["longitude"] = cols[cidx % len(cols)].number_input(
            SHORT_LABELS["longitude"],
            min_value=float(LON_MIN),
            max_value=float(LON_MAX),
            value=float(spec["default"]),
            step=float(spec["step"]),
            format="%.2f",
            help="Choose a spot between 80°E and 92°E in the Bay of Bengal.",
            key=f"{key_prefix}_lon",
        )
        cidx += 1

    if include_depth and "depth" in model_info.feature_names_in:
        spec = FEATURE_SPECS["depth"]
        raw["depth"] = cols[cidx % len(cols)].number_input(
            SHORT_LABELS["depth"],
            min_value=0.5,
            max_value=float(spec["max_hard"]),
            value=float(spec["default"]),
            step=float(spec["step"]),
            format="%.1f",
            help="Dataset depth range: 0.5 m to 902.3 m (NPP trained splits up to ~317 m).",
            key=f"{key_prefix}_depth",
        )
        cidx += 1

    obs_date = cols[cidx % len(cols)].date_input(
        "Date",
        value=default_date,
        help="Dataset window: 31 May 2023 to 31 Dec 2023.",
        key=f"{key_prefix}_date",
    )
    raw["date"] = obs_date
    doy = obs_date.timetuple().tm_yday
    auto_season = month_to_season(obs_date.month)

    if doy < TRAIN_DOY_MIN:
        st.warning(
            f"Note: **{obs_date.strftime('%b %d')}** is outside the model's trained window "
            "(May 31 – Dec 31). Treat this result as an estimate."
        )

    # Seafloor elevation + required cross-variable ocean readings grouped cleanly
    env_feats = list(model_info.required_environmental_features)
    if "elevation" in model_info.feature_names_in or env_feats:
        is_bio_target = model_info.category == "biogeochemical"
        group_title = (
            "Known Physical Ocean Conditions"
            if is_bio_target
            else "Known Nutrient & Marine-Life Conditions"
        )
        group_hint = (
            "To estimate marine-life or nutrient levels, this model uses water temperature, salinity, currents, and seafloor depth."
            if is_bio_target
            else "To estimate physical water conditions, this model uses chlorophyll, oxygen, nutrients, and seafloor depth."
        )
        st.markdown(f"**Step 2 — {group_title}**")
        st.caption(group_hint)

        grid_feats = list(env_feats)
        if "elevation" in model_info.feature_names_in:
            grid_feats.append("elevation")

        ecols = st.columns(3)
        for idx, fname in enumerate(grid_feats):
            spec = FEATURE_SPECS[fname]
            bounds = model_info.feature_split_bounds.get(fname, {})
            help_txt = spec["help"]
            if "min_split" in bounds and "max_split" in bounds:
                help_txt = (
                    f"Typical trained range: {bounds['min_split']:.3g} to "
                    f"{bounds['max_split']:.3g} {spec['unit']}."
                )
            raw[fname] = ecols[idx % 3].number_input(
                SHORT_LABELS.get(fname, f"{spec['label']} ({spec['unit']})"),
                min_value=float(spec["min_hard"]),
                max_value=float(spec["max_hard"]),
                value=float(spec["default"]),
                step=float(spec["step"]),
                format=spec["format"],
                help=help_txt,
                key=f"{key_prefix}_{fname}",
            )

    # Calm single-line summary for auto-computed current vector
    if model_info.requires_derived_current and "uo" in raw and "vo" in raw:
        mag = compute_current_magnitude(raw["uo"], raw["vo"])
        rad = compute_current_direction_rad(raw["uo"], raw["vo"])
        st.caption(
            f"Auto-calculated current speed: **{mag:.3f} m/s** · "
            f"Flow direction: **{direction_rad_to_compass_deg(rad):.0f}° bearing** "
            f"(angle `{rad:.2f}` rad)"
        )

    season_override: int | None = None
    with st.expander("Optional: Season override", expanded=False):
        st.caption(
            f"Currently using **{SEASON_LABELS[auto_season]}** (derived from the selected date)."
        )
        use_override = st.checkbox(
            "Change season code manually",
            value=False,
            key=f"{key_prefix}_use_sea_ovr",
        )
        if use_override:
            season_override = st.selectbox(
                "Season Code",
                options=[1, 2, 3, 4],
                index=auto_season - 1,
                format_func=lambda s: SEASON_LABELS[s],
                key=f"{key_prefix}_sea_ovr",
            )

    return raw, season_override
