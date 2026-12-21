"""Ocean theme loader and wave-horizon header component."""

from __future__ import annotations

import streamlit as st

from config.settings import STYLES_PATH

_WAVE_SVG = (
    '<svg class="nd-hero-wave" viewBox="0 0 1440 60" preserveAspectRatio="none" '
    'xmlns="http://www.w3.org/2000/svg">'
    '<path d="M0,28 C240,58 480,0 720,26 C960,52 1200,8 1440,30 L1440,60 L0,60 Z" '
    'fill="rgba(234,244,248,0.22)"/>'
    '<path d="M0,40 C280,14 540,58 840,36 C1120,16 1280,44 1440,34 L1440,60 L0,60 Z" '
    'fill="#EAF4F8"/>'
    "</svg>"
)


def inject_theme() -> None:
    """Load custom ocean CSS styling into the active Streamlit page."""
    if STYLES_PATH.exists():
        css = STYLES_PATH.read_text(encoding="utf-8")
        st.markdown(f"<style>{css}</style>", unsafe_allow_html=True)


def render_page_header(
    title: str,
    subtitle: str,
    *,
    badges: list[str] | None = None,
) -> None:
    """Render an ocean-horizon gradient header banner with a subtle wave edge."""
    badge_html = ""
    if badges:
        badge_html = (
            "<div>"
            + "".join(f'<span class="nd-badge nd-badge-ocean">{b}</span>' for b in badges)
            + "</div>"
        )
    st.markdown(
        f"""
        <div class="nd-hero">
            {badge_html}
            <h1>{title}</h1>
            <p>{subtitle}</p>
            {_WAVE_SVG}
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_section_heading(title: str, subtitle: str = "") -> None:
    """Render a neat section heading with an optional 1-line subtitle."""
    sub_html = f'<div class="nd-section-sub">{subtitle}</div>' if subtitle else ""
    st.markdown(
        f'<div class="nd-section-title">{title}</div>{sub_html}',
        unsafe_allow_html=True,
    )
