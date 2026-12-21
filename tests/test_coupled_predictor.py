"""Tests for the 4-input coupled iterative predictor & nearest-station matcher."""

from __future__ import annotations

import datetime as dt
import math

import pandas as pd
import pytest

from core.coupled_predictor import (
    BIO_MODEL_IDS,
    PHYS_MODEL_IDS,
    find_nearest_station,
    predict_all_from_4_inputs,
    predict_grid_from_4_inputs,
    predict_profile_from_4_inputs,
)
from core.prediction_service import PredictionService


def test_4_input_surface_converges_and_predicts_all_10(
    prediction_service: PredictionService,
) -> None:
    res = predict_all_from_4_inputs(
        prediction_service,
        latitude=10.5,
        longitude=86.5,
        depth=10.0,
        obs_date=dt.date(2024, 9, 15),
    )
    assert set(res.predictions.keys()) == set(PHYS_MODEL_IDS) | set(BIO_MODEL_IDS)
    for r in res.predictions.values():
        assert math.isfinite(r.predicted_value)
    assert res.converged
    assert res.final_delta_temp < 0.05
    assert res.derived_current.magnitude_ms >= 0.0
    # Surface Bay of Bengal water should be warm & oxygenated
    assert res.predictions["temperature"].predicted_value > 25.0
    assert res.predictions["dissolved_oxygen"].predicted_value > 150.0


def test_4_input_deep_predicts_cool_low_oxygen_water(
    prediction_service: PredictionService,
) -> None:
    res = predict_all_from_4_inputs(
        prediction_service,
        latitude=10.5,
        longitude=86.5,
        depth=400.0,
        obs_date=dt.date(2024, 9, 15),
    )
    assert res.converged
    assert res.predictions["temperature"].predicted_value < 15.0
    assert res.predictions["dissolved_oxygen"].predicted_value < 30.0


def test_nearest_station_csv_matching() -> None:
    df = pd.DataFrame(
        [
            {"lat": 6.0, "lon": 81.0, "depth": 10.0, "elevation": -3900.0, "thetao": 29.1, "so": 33.2},
            {"lat": 10.4, "lon": 86.4, "depth": 15.0, "elevation": -3450.0, "thetao": 28.4, "so": 33.9},
            {"lat": 14.0, "lon": 91.0, "depth": 500.0, "elevation": -2100.0, "thetao": 10.1, "so": 35.0},
        ]
    )
    match = find_nearest_station(df, target_lat=10.5, target_lon=86.5, target_depth=12.0)
    assert match.row_index == 1
    assert match.distance_km < 20.0
    assert match.elevation == -3450.0
    assert math.isclose(match.physical_seed["thetao"], 28.4)


def test_nearest_station_missing_coords_raises() -> None:
    bad_df = pd.DataFrame([{"foo": 1, "bar": 2}])
    with pytest.raises(ValueError, match="latitude and longitude"):
        find_nearest_station(bad_df, 10.0, 86.0, 10.0)


def test_4_input_rejects_out_of_region(prediction_service: PredictionService) -> None:
    with pytest.raises(ValueError, match="Latitude"):
        predict_all_from_4_inputs(prediction_service, 20.0, 86.0, 10.0, dt.date(2024, 9, 15))
    with pytest.raises(ValueError, match="non-negative"):
        predict_all_from_4_inputs(prediction_service, 10.0, 86.0, -5.0, dt.date(2024, 9, 15))


def test_4_input_grid_and_profile(prediction_service: PredictionService) -> None:
    gdf, _, _ = predict_grid_from_4_inputs(
        prediction_service, dt.date(2024, 8, 15), depth=20.0, grid_steps=3, iterations=2
    )
    assert len(gdf) == 9
    assert {"thetao", "so", "uo", "vo", "chl", "o2", "no3", "po4", "si", "nppv", "current_speed"}.issubset(
        gdf.columns
    )

    pdf, _, _ = predict_profile_from_4_inputs(
        prediction_service, 10.5, 86.5, dt.date(2024, 9, 15), depths=[10.0, 100.0, 400.0], iterations=4
    )
    assert list(pdf["depth_m"]) == [10.0, 100.0, 400.0]
    # Real physical gradient: surface warmer than deep
    assert float(pdf.loc[pdf["depth_m"] == 10.0, "thetao"].iloc[0]) > float(
        pdf.loc[pdf["depth_m"] == 400.0, "thetao"].iloc[0]
    )
