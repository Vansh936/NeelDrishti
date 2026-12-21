"""Tests for prediction engine, feature ordering, batch grids, and depth profiles."""

from __future__ import annotations

import datetime as dt
import math

import pytest

from core.feature_builder import build_feature_dataframe
from core.prediction_service import PredictionService

BIO_INPUTS = {
    "latitude": 10.0,
    "longitude": 86.0,
    "depth": 25.0,
    "date": dt.date(2024, 8, 15),
    "elevation": -3400.0,
    "thetao": 26.0,
    "so": 33.8,
    "uo": 0.2,
    "vo": -0.1,
}

PHYS_INPUTS = {
    "latitude": 10.0,
    "longitude": 86.0,
    "depth": 25.0,
    "date": dt.date(2024, 8, 15),
    "elevation": -3400.0,
    "chl": 0.15,
    "o2": 180.0,
    "no3": 2.0,
    "po4": 0.3,
    "si": 5.0,
    "nppv": 8.0,
}


def test_biogeochemical_family_predictions(prediction_service: PredictionService) -> None:
    ids = prediction_service.loader.list_model_ids(role="primary", category="biogeochemical")
    results, errors, derived = prediction_service.predict_family(ids, BIO_INPUTS)
    assert not errors
    assert len(results) == 6
    assert derived is None
    for r in results:
        assert math.isfinite(r.predicted_value)
        assert r.feature_order == prediction_service.loader.get_model_info(r.model_id).feature_names_in


def test_physical_family_predictions_and_derived_current(
    prediction_service: PredictionService,
) -> None:
    ids = prediction_service.loader.list_model_ids(role="primary", category="physical")
    results, errors, derived = prediction_service.predict_family(ids, PHYS_INPUTS)
    assert not errors
    assert len(results) == 4
    assert derived is not None
    by_id = {r.model_id: r for r in results}
    expected_mag = math.hypot(by_id["u_current"].predicted_value, by_id["v_current"].predicted_value)
    expected_rad = math.atan2(by_id["v_current"].predicted_value, by_id["u_current"].predicted_value)
    assert math.isclose(derived.magnitude_ms, expected_mag, rel_tol=1e-9)
    assert math.isclose(derived.direction_rad, expected_rad, rel_tol=1e-9)


def test_baseline_models_run_and_match_schema(prediction_service: PredictionService) -> None:
    base_ids = prediction_service.loader.list_model_ids(role="baseline")
    assert len(base_ids) == 4
    for bid in base_ids:
        r = prediction_service.predict(bid, PHYS_INPUTS)
        assert math.isfinite(r.predicted_value)
        assert r.role == "baseline"


def test_feature_builder_rejects_missing_feature(prediction_service: PredictionService) -> None:
    info = prediction_service.loader.get_model_info("chlorophyll")
    with pytest.raises(ValueError, match="missing required features"):
        build_feature_dataframe(info, {"latitude": 10.0, "longitude": 86.0})


def test_spatial_grid_prediction(prediction_service: PredictionService) -> None:
    base = {k: v for k, v in BIO_INPUTS.items() if k not in ("latitude", "longitude")}
    df, warnings = prediction_service.predict_spatial_grid(
        "chlorophyll", base, lat_min=6.0, lat_max=14.0, lon_min=81.0, lon_max=91.0, grid_steps=4
    )
    assert len(df) == 16
    assert df["predicted_value"].notna().all()
    assert isinstance(warnings, list)


def test_depth_profile_evaluates_exact_depths_only(prediction_service: PredictionService) -> None:
    base = {k: v for k, v in BIO_INPUTS.items() if k != "depth"}
    depths = [10.0, 50.0, 150.0, 50.0]  # Duplicate intentionally to test dedup
    profiles, warnings_map, errors_map = prediction_service.predict_depth_profile(
        ["chlorophyll", "dissolved_oxygen"], base, depths
    )
    assert not errors_map
    assert set(profiles.keys()) == {"chlorophyll", "dissolved_oxygen"}
    assert list(profiles["chlorophyll"]["depth_m"]) == [10.0, 50.0, 150.0]
    assert list(profiles["dissolved_oxygen"]["depth_m"]) == [10.0, 50.0, 150.0]
