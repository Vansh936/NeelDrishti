"""Ocean-styled Plotly visualizations grounded in real model outputs."""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go

from config.settings import LAT_MAX, LAT_MIN, LON_MAX, LON_MIN

_OCEAN_DEEP = "#05263B"
_OCEAN_MID = "#0A4D68"
_OCEAN_TEAL = "#088395"
_OCEAN_AQUA = "#05BFDB"
_SEA_LAND = "#DCE9EE"
_SEA_WATER = "#CBE7F2"
_COASTLINE = "#1E4E63"

_BASE_LAYOUT = dict(
    template="plotly_white",
    font=dict(family="Plus Jakarta Sans, Segoe UI, sans-serif", color="#062A3E"),
    paper_bgcolor="#FFFFFF",
    plot_bgcolor="#F2F9FC",
    margin=dict(l=52, r=24, t=54, b=48),
)


def make_study_region_map(
    highlight_lat: float | None = None,
    highlight_lon: float | None = None,
    *,
    title: str = "Bay of Bengal Study Area",
    height: int = 410,
) -> go.Figure:
    """Render an offline-safe serene ocean map outlining the Bay of Bengal study box."""
    box_lats = [LAT_MIN, LAT_MIN, LAT_MAX, LAT_MAX, LAT_MIN]
    box_lons = [LON_MIN, LON_MAX, LON_MAX, LON_MIN, LON_MIN]

    fig = go.Figure()
    fig.add_trace(
        go.Scattergeo(
            lat=box_lats,
            lon=box_lons,
            mode="lines",
            line=dict(color=_OCEAN_TEAL, width=3),
            fill="toself",
            fillcolor="rgba(8, 131, 149, 0.20)",
            name="Prediction Area (5°–15°N, 80°–92°E)",
            hoverinfo="text",
            text=[
                f"SW corner ({LAT_MIN}°N, {LON_MIN}°E)",
                f"SE corner ({LAT_MIN}°N, {LON_MAX}°E)",
                f"NE corner ({LAT_MAX}°N, {LON_MAX}°E)",
                f"NW corner ({LAT_MAX}°N, {LON_MIN}°E)",
                f"SW corner ({LAT_MIN}°N, {LON_MIN}°E)",
            ],
        )
    )

    if highlight_lat is not None and highlight_lon is not None:
        fig.add_trace(
            go.Scattergeo(
                lat=[highlight_lat],
                lon=[highlight_lon],
                mode="markers+text",
                marker=dict(size=12, color="#D9480F", symbol="diamond", line=dict(color="#FFFFFF", width=1.5)),
                text=[f"({highlight_lat:.2f}°N, {highlight_lon:.2f}°E)"],
                textposition="top center",
                name="Selected Location",
            )
        )

    fig.update_geos(
        projection_type="natural earth",
        lataxis_range=[0, 24],
        lonaxis_range=[70, 102],
        showland=True,
        landcolor=_SEA_LAND,
        showocean=True,
        oceancolor=_SEA_WATER,
        showcoastlines=True,
        coastlinecolor=_COASTLINE,
        coastlinewidth=1.1,
        showcountries=True,
        countrycolor="#94B5C2",
        showframe=True,
        framecolor="#C2DDE7",
        resolution=50,
    )
    fig.update_layout(
        title=dict(text=title, font=dict(size=15, color=_OCEAN_DEEP)),
        font=dict(family="Plus Jakarta Sans, Segoe UI, sans-serif", color="#062A3E"),
        paper_bgcolor="#FFFFFF",
        height=height,
        margin=dict(l=8, r=8, t=44, b=8),
        legend=dict(orientation="h", yanchor="bottom", y=-0.04, xanchor="center", x=0.5),
    )
    return fig


def make_grid_geo_map(
    grid_df: pd.DataFrame,
    variable_label: str,
    unit: str,
    *,
    colorscale: str = "Teal",
    title: str | None = None,
    height: int = 490,
) -> go.Figure:
    """Render a real AI prediction grid across the Bay of Bengal."""
    fig = go.Figure()
    fig.add_trace(
        go.Scattergeo(
            lat=[LAT_MIN, LAT_MIN, LAT_MAX, LAT_MAX, LAT_MIN],
            lon=[LON_MIN, LON_MAX, LON_MAX, LON_MIN, LON_MIN],
            mode="lines",
            line=dict(color=_OCEAN_DEEP, width=2, dash="dash"),
            name="Study Boundary",
            hoverinfo="skip",
        )
    )
    fig.add_trace(
        go.Scattergeo(
            lat=grid_df["latitude"],
            lon=grid_df["longitude"],
            mode="markers",
            marker=dict(
                size=12,
                color=grid_df["predicted_value"],
                colorscale=colorscale,
                showscale=True,
                colorbar=dict(title=unit, thickness=15),
                line=dict(color="rgba(5,38,59,0.28)", width=0.6),
            ),
            text=[
                f"Lat: {la:.2f}°N, Lon: {lo:.2f}°E<br>"
                f"{variable_label}: <b>{val:.3f} {unit}</b><br>"
                f"<i>AI prediction (fixed depth &amp; readings)</i>"
                for la, lo, val in zip(
                    grid_df["latitude"], grid_df["longitude"], grid_df["predicted_value"]
                )
            ],
            hoverinfo="text",
            name=variable_label,
        )
    )

    fig.update_geos(
        projection_type="natural earth",
        lataxis_range=[2, 20],
        lonaxis_range=[75, 97],
        showland=True,
        landcolor=_SEA_LAND,
        showocean=True,
        oceancolor="#E7F3F8",
        showcoastlines=True,
        coastlinecolor=_COASTLINE,
        coastlinewidth=1.1,
        showcountries=True,
        countrycolor="#94B5C2",
        showframe=True,
        framecolor="#C2DDE7",
        resolution=50,
    )
    fig.update_layout(
        title=dict(text=title or f"Predicted {variable_label} Across the Bay of Bengal ({unit})", font=dict(size=15, color=_OCEAN_DEEP)),
        font=dict(family="Plus Jakarta Sans, Segoe UI, sans-serif", color="#062A3E"),
        paper_bgcolor="#FFFFFF",
        height=height,
        margin=dict(l=8, r=8, t=48, b=8),
    )
    return fig


def make_grid_heatmap(
    grid_df: pd.DataFrame,
    variable_label: str,
    unit: str,
    *,
    colorscale: str = "Teal",
    height: int = 420,
) -> go.Figure:
    """Render an unsmoothed exact grid heatmap from real AI predictions."""
    pivot = grid_df.pivot(index="latitude", columns="longitude", values="predicted_value").sort_index()
    fig = go.Figure(
        data=go.Heatmap(
            x=pivot.columns.to_numpy(),
            y=pivot.index.to_numpy(),
            z=pivot.to_numpy(),
            colorscale=colorscale,
            colorbar=dict(title=unit),
            zsmooth=False,
            hovertemplate="Lon: %{x:.2f}°E<br>Lat: %{y:.2f}°N<br>Predicted: %{z:.3f} " + unit + "<extra></extra>",
        )
    )
    fig.update_layout(
        **_BASE_LAYOUT,
        title=f"{variable_label} — Grid View (No Artificial Smoothing)",
        xaxis_title="Longitude (°E)",
        yaxis_title="Latitude (°N)",
        height=height,
    )
    return fig


def make_current_vector_map(
    u_grid: pd.DataFrame,
    v_grid: pd.DataFrame,
    *,
    scale_factor: float = 1.4,
    height: int = 490,
) -> go.Figure:
    """Render ocean current arrows (uo, vo) colored by derived speed."""
    lats = u_grid["latitude"].to_numpy()
    lons = u_grid["longitude"].to_numpy()
    u = u_grid["predicted_value"].to_numpy()
    v = v_grid["predicted_value"].to_numpy()
    mag = np.hypot(u, v)

    fig = go.Figure()
    fig.add_trace(
        go.Scattergeo(
            lat=lats,
            lon=lons,
            mode="markers",
            marker=dict(
                size=9,
                color=mag,
                colorscale="YlGnBu",
                showscale=True,
                colorbar=dict(title="Speed (m/s)", thickness=15),
            ),
            text=[
                f"Lat: {la:.2f}°N, Lon: {lo:.2f}°E<br>"
                f"Eastward: {ui:.3f} m/s · Northward: {vi:.3f} m/s<br>"
                f"<b>Speed: {mi:.3f} m/s</b>"
                for la, lo, ui, vi, mi in zip(lats, lons, u, v, mag)
            ],
            hoverinfo="text",
            name="Current Speed",
        )
    )

    shaft_lats: list[float | None] = []
    shaft_lons: list[float | None] = []
    for la, lo, ui, vi in zip(lats, lons, u, v):
        shaft_lats.extend([float(la), float(la + vi * scale_factor), None])
        shaft_lons.extend([float(lo), float(lo + ui * scale_factor), None])

    fig.add_trace(
        go.Scattergeo(
            lat=shaft_lats,
            lon=shaft_lons,
            mode="lines",
            line=dict(color=_OCEAN_DEEP, width=1.8),
            name="Flow Direction",
            hoverinfo="skip",
        )
    )

    fig.update_geos(
        projection_type="natural earth",
        lataxis_range=[2, 20],
        lonaxis_range=[75, 97],
        showland=True,
        landcolor=_SEA_LAND,
        showocean=True,
        oceancolor="#E7F3F8",
        showcoastlines=True,
        coastlinecolor=_COASTLINE,
        coastlinewidth=1.1,
        showcountries=True,
        countrycolor="#94B5C2",
        showframe=True,
        framecolor="#C2DDE7",
        resolution=50,
    )
    fig.update_layout(
        title=dict(text="Predicted Ocean Current Flow & Speed", font=dict(size=15, color=_OCEAN_DEEP)),
        font=dict(family="Plus Jakarta Sans, Segoe UI, sans-serif", color="#062A3E"),
        paper_bgcolor="#FFFFFF",
        height=height,
        margin=dict(l=8, r=8, t=48, b=8),
        legend=dict(orientation="h", yanchor="bottom", y=-0.04, xanchor="center", x=0.5),
    )
    return fig


def make_depth_profile_chart(
    profile_df: pd.DataFrame,
    variable_label: str,
    unit: str,
    *,
    max_trained_depth: float | None = None,
    height: int = 420,
) -> go.Figure:
    """Plot parameter vs. ocean depth (0 m at top, deep water at bottom)."""
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=profile_df["predicted_value"],
            y=profile_df["depth_m"],
            mode="lines+markers",
            marker=dict(size=9, color=_OCEAN_AQUA, line=dict(color=_OCEAN_DEEP, width=1.2)),
            line=dict(color=_OCEAN_MID, width=2.5),
            fill="tozerox",
            fillcolor="rgba(8, 131, 149, 0.08)",
            name=variable_label,
            hovertemplate=f"{variable_label}: %{{x:.3f}} {unit}<br>Depth: %{{y:.0f}} m<extra></extra>",
        )
    )

    if max_trained_depth is not None and float(profile_df["depth_m"].max()) > max_trained_depth * 0.85:
        fig.add_hline(
            y=max_trained_depth,
            line_dash="dash",
            line_color="#D97706",
            annotation_text=f"Trained depth limit (~{max_trained_depth:.0f} m)",
            annotation_position="bottom right",
        )

    fig.update_layout(
        **_BASE_LAYOUT,
        title=f"{variable_label} from Surface to Deep Water",
        xaxis_title=f"{variable_label} ({unit})",
        yaxis_title="Depth Below Surface (m)",
        height=height,
    )
    fig.update_yaxes(autorange="reversed")
    return fig


def make_feature_importance_chart(
    importances: dict[str, float],
    model_name: str,
    *,
    friendly_labels: dict[str, str] | None = None,
    height: int = 410,
) -> go.Figure:
    """Plot ranked feature importances with optional plain-English labels."""
    items = sorted(importances.items(), key=lambda x: x[1])
    labels = [friendly_labels.get(k, k) if friendly_labels else k for k, _ in items]
    values = [v * 100.0 for _, v in items]

    fig = go.Figure(
        data=go.Bar(
            x=values,
            y=labels,
            orientation="h",
            marker=dict(color=_OCEAN_TEAL),
            text=[f"{v:.1f}%" for v in values],
            textposition="outside",
            hovertemplate="%{y}: %{x:.2f}% influence<extra></extra>",
        )
    )
    fig.update_layout(
        **_BASE_LAYOUT,
        title=f"What Influences {model_name} Most?",
        xaxis_title="Relative Influence (%)",
        yaxis_title="",
        height=height,
    )
    fig.update_xaxes(range=[0, max(values) * 1.18 if values else 100])
    return fig


def make_leaf_distribution_chart(
    models_leaf_stats: list[dict[str, float | str]],
    *,
    title: str = "Typical Output Ranges Learned by Each Model",
    height: int = 400,
) -> go.Figure:
    """Visualize actual recovered decision-tree leaf-value percentiles."""
    fig = go.Figure()
    for row in models_leaf_stats:
        label = str(row["label"])
        fig.add_trace(
            go.Scatter(
                x=[row["p01"], row["p99"]],
                y=[label, label],
                mode="lines",
                line=dict(color=_OCEAN_AQUA, width=7),
                showlegend=False,
                hoverinfo="skip",
            )
        )
        fig.add_trace(
            go.Scatter(
                x=[row["min"], row["max"]],
                y=[label, label],
                mode="lines+markers",
                line=dict(color=_OCEAN_MID, width=2),
                marker=dict(size=6, color=_OCEAN_DEEP),
                showlegend=False,
                hovertemplate=f"{label}: range [{row['min']:.3g}, {row['max']:.3g}]<extra></extra>",
            )
        )
        fig.add_trace(
            go.Scatter(
                x=[row["median"]],
                y=[label],
                mode="markers",
                marker=dict(size=10, color="#E08E26", symbol="diamond"),
                showlegend=False,
                hovertemplate=f"{label} typical (median): {row['median']:.3g}<extra></extra>",
            )
        )

    fig.update_layout(
        **_BASE_LAYOUT,
        title=title,
        xaxis_title="Value (in each parameter's native unit)",
        yaxis_title="",
        height=height,
    )
    return fig


def make_multi_prediction_bar_chart(
    results: list[dict[str, float | str]],
    *,
    title: str = "Summary of Predicted Values (Native Units)",
    height: int = 340,
) -> go.Figure:
    """Plot predicted values labeled with native units."""
    fig = go.Figure(
        data=go.Bar(
            x=[f"{r['variable']} ({r['unit']})" for r in results],
            y=[r["value"] for r in results],
            text=[f"{r['value']:.3f}" for r in results],
            textposition="outside",
            marker=dict(color=_OCEAN_TEAL),
        )
    )
    fig.update_layout(
        **_BASE_LAYOUT,
        title=title,
        xaxis_title="Ocean Parameter (Unit)",
        yaxis_title="Predicted Value",
        height=height,
    )
    return fig
