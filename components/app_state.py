"""Cached application-wide PredictionService singleton for Streamlit."""

from __future__ import annotations

import streamlit as st

from core.model_loader import ModelLoader
from core.prediction_service import PredictionService


@st.cache_resource(show_spinner=False)
def get_prediction_service() -> PredictionService:
    """Return a single cached PredictionService (lazy mmap model loader) shared across pages."""
    loader = ModelLoader(use_mmap=True)
    return PredictionService(loader=loader)
