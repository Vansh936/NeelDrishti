"""Structural integrity checks and Streamlit AppTest smoke tests for all 6 pages."""

from __future__ import annotations

from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parent.parent


def test_project_structure_and_originals_preserved() -> None:
    for rel in [
        "app.py",
        "config/settings.py",
        "config/model_registry.json",
        "core/model_loader.py",
        "core/validation.py",
        "core/feature_builder.py",
        "core/prediction_engine.py",
        "core/prediction_service.py",
        "components/header.py",
        "components/sidebar.py",
        "components/metric_cards.py",
        "components/charts.py",
        "components/input_forms.py",
        "assets/styles/theme.css",
        "reports/model_recovery_report.md",
    ]:
        assert (ROOT / rel).is_file(), f"Missing expected file: {rel}"

    orig_files = list((ROOT / "SIH Model").glob("*.joblib"))
    copied_files = list((ROOT / "models").glob("*.joblib"))
    assert len(orig_files) == 14
    assert len(copied_files) == 14


def test_app_entrypoint_renders_home_and_links() -> None:
    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=30)
    at.run()
    assert not at.exception, f"Exceptions on app.py (Home): {at.exception}"


@pytest.mark.parametrize(
    "page_rel",
    [
        "pages/2_Ocean_Predictions.py",
        "pages/3_Interactive_Maps.py",
        "pages/4_Ocean_Profiles.py",
        "pages/5_Model_Insights.py",
        "pages/6_About.py",
    ],
)
def test_streamlit_page_renders_without_exception(page_rel: str) -> None:
    at = AppTest.from_file(str(ROOT / page_rel), default_timeout=30)
    at.run()
    assert not at.exception, f"Exceptions on {page_rel}: {at.exception}"


def test_prediction_page_end_to_end_button_click() -> None:
    at = AppTest.from_file(str(ROOT / "pages/2_Ocean_Predictions.py"), default_timeout=45)
    at.run()
    assert not at.exception
    # Test the default 4-input button ("Predict All 10 Ocean Parameters")
    btn4 = [b for b in at.button if b.key == "btn_predict_all_4"][0]
    btn4.click().run()
    assert not at.exception, f"Exception after clicking 4-input Predict: {at.exception}"
