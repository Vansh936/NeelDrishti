"""Tests for scientific, geographic, temporal, and numerical input validation."""

from __future__ import annotations

import datetime as dt
import math

import pytest

from core.model_loader import ModelLoader
from core.validation import validate_inputs_for_model


def _valid_bio_inputs() -> dict:
    return {
        "latitude": 10.0,
        "longitude": 86.0,
        "depth": 25.0,
        "date": dt.date(2024, 8, 15),
        "elevation": -3400.0,
        "thetao": 26.0,
        "so": 33.8,
        "uo": 0.3,
        "vo": 0.4,
    }


def test_valid_biogeochemical_inputs(model_loader: ModelLoader) -> None:
    info = model_loader.get_model_info("chlorophyll")
    res = validate_inputs_for_model(info, _valid_bio_inputs())
    assert res.is_valid
    assert not res.errors
    assert math.isclose(res.normalized_inputs["current_magnitude"], 0.5, rel_tol=1e-9)
    assert math.isclose(res.normalized_inputs["current_direction"], math.atan2(0.4, 0.3), rel_tol=1e-9)
    assert res.normalized_inputs["month"] == 8.0
    assert res.normalized_inputs["season"] == 3.0


@pytest.mark.parametrize("bad_lat", [4.99, 15.01, -5.0, 90.0])
def test_invalid_latitude_rejected(model_loader: ModelLoader, bad_lat: float) -> None:
    info = model_loader.get_model_info("chlorophyll")
    inp = _valid_bio_inputs()
    inp["latitude"] = bad_lat
    res = validate_inputs_for_model(info, inp)
    assert not res.is_valid
    assert any("Latitude" in e for e in res.errors)


@pytest.mark.parametrize("bad_lon", [79.99, 92.01, 0.0, 120.0])
def test_invalid_longitude_rejected(model_loader: ModelLoader, bad_lon: float) -> None:
    info = model_loader.get_model_info("chlorophyll")
    inp = _valid_bio_inputs()
    inp["longitude"] = bad_lon
    res = validate_inputs_for_model(info, inp)
    assert not res.is_valid
    assert any("Longitude" in e for e in res.errors)


def test_negative_depth_rejected(model_loader: ModelLoader) -> None:
    info = model_loader.get_model_info("temperature")
    inp = {
        "latitude": 10.0,
        "longitude": 86.0,
        "depth": -5.0,
        "date": dt.date(2024, 9, 10),
        "elevation": -3400.0,
        "chl": 0.12,
        "o2": 95.0,
        "no3": 17.0,
        "po4": 1.8,
        "si": 30.0,
        "nppv": 3.0,
    }
    res = validate_inputs_for_model(info, inp)
    assert not res.is_valid
    assert any("Depth" in e for e in res.errors)


def test_missing_required_feature_rejected(model_loader: ModelLoader) -> None:
    info = model_loader.get_model_info("chlorophyll")
    inp = _valid_bio_inputs()
    del inp["thetao"]
    res = validate_inputs_for_model(info, inp)
    assert not res.is_valid
    assert any("thetao" in e for e in res.errors)


@pytest.mark.parametrize("bad_val", ["abc", float("nan"), float("inf"), None, True])
def test_non_numeric_and_non_finite_rejected(model_loader: ModelLoader, bad_val) -> None:
    info = model_loader.get_model_info("chlorophyll")
    inp = _valid_bio_inputs()
    inp["so"] = bad_val
    res = validate_inputs_for_model(info, inp)
    assert not res.is_valid


def test_invalid_date_string_rejected(model_loader: ModelLoader) -> None:
    info = model_loader.get_model_info("chlorophyll")
    inp = _valid_bio_inputs()
    inp["date"] = "2024-13-45"
    res = validate_inputs_for_model(info, inp)
    assert not res.is_valid
    assert any("date" in e.lower() for e in res.errors)


def test_temporal_extrapolation_warning(model_loader: ModelLoader) -> None:
    info = model_loader.get_model_info("chlorophyll")
    inp = _valid_bio_inputs()
    inp["date"] = dt.date(2024, 2, 15)  # Outside May 31 - Dec 31 training window
    res = validate_inputs_for_model(info, inp)
    assert res.is_valid
    assert any("Temporal extrapolation" in w for w in res.warnings)


def test_depth_extrapolation_warning_for_npp(model_loader: ModelLoader) -> None:
    info = model_loader.get_model_info("net_primary_production")
    inp = _valid_bio_inputs()
    inp["depth"] = 500.0  # NPP max split ~317.4 m
    res = validate_inputs_for_model(info, inp)
    assert res.is_valid
    assert any("depth" in w for w in res.warnings)
