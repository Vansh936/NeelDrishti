"""NeelDrishti — Multi-page Streamlit application entrypoint."""

from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

st.set_page_config(
    page_title="NeelDrishti — Bay of Bengal Ocean Explorer",
    page_icon="🌊",
    layout="wide",
    initial_sidebar_state="expanded",
)

pages = [
    st.Page("pages/1_Home.py", title="Overview", icon="🌊", default=True),
    st.Page("pages/2_Ocean_Predictions.py", title="Predict Conditions", icon="📈"),
    st.Page("pages/3_Interactive_Maps.py", title="Ocean Maps", icon="🗺️"),
    st.Page("pages/4_Ocean_Profiles.py", title="Depth Profiles", icon="📊"),
    st.Page("pages/5_Model_Insights.py", title="How the AI Works", icon="🧠"),
    st.Page("pages/6_About.py", title="About Project", icon="ℹ️"),
]

nav = st.navigation(pages)
nav.run()
