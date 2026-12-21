"""Core prediction engine executing validated single and multi-model predictions."""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

from config.settings import direction_rad_to_compass_deg, direction_rad_to_math_deg
from core.feature_builder import build_batch_dataframe, build_feature_dataframe
from core.model_loader import ModelLoader
from core.validation import validate_inputs_for_model


@dataclass
class PredictionResult:
    """Structured single-point prediction result."""

    model_id: str
    display_name: str
    variable: str
    category: str
    role: str
    predicted_value: float
    unit: str
    inputs_used: dict[str, float]
    feature_order: tuple[str, ...]
    latency_ms: float
    warnings: list[str] = field(default_factory=list)
    data_origin: str = "ML Model Prediction"
    model_filename: str = ""
    estimator_class: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class DerivedCurrentResult:
    """Derived ocean current magnitude and direction computed from predicted U and V."""

    u_value: float
    v_value: float
    magnitude_ms: float
    direction_rad: float
    direction_math_deg: float
    direction_compass_deg: float
    convention: str = (
        "Magnitude = sqrt(uo² + vo²); Direction = atan2(vo, uo) radians "
        "(counterclockwise from East; compass bearing = going-to clockwise from North)."
    )
    data_origin: str = "Derived from ML U/V Predictions"


class PredictionEngine:
    """Executes validated regression predictions using a centralized ModelLoader."""

    def __init__(self, loader: ModelLoader) -> None:
        self.loader = loader

    def predict_single(
        self,
        model_id: str,
        raw_inputs: Mapping[str, Any],
        *,
        season_override: int | None = None,
    ) -> PredictionResult:
        """Validate inputs, build exact feature vector, and run a single prediction."""
        info = self.loader.get_model_info(model_id)
        validation = validate_inputs_for_model(info, raw_inputs, season_override=season_override)
        if not validation.is_valid:
            raise ValueError("; ".join(validation.errors))

        features_df = build_feature_dataframe(info, validation.normalized_inputs)
        model = self.loader.load_model(model_id)

        t0 = time.perf_counter()
        raw_pred = model.predict(features_df)
        latency_ms = (time.perf_counter() - t0) * 1000.0

        arr = np.asarray(raw_pred, dtype=np.float64).ravel()
        if arr.size != 1 or not math.isfinite(float(arr[0])):
            raise RuntimeError(
                f"Model '{model_id}' produced an invalid prediction output: {raw_pred!r}"
            )

        return PredictionResult(
            model_id=info.id,
            display_name=info.display_name,
            variable=info.variable,
            category=info.category,
            role=info.role,
            predicted_value=float(arr[0]),
            unit=info.unit,
            inputs_used=dict(validation.normalized_inputs),
            feature_order=info.feature_names_in,
            latency_ms=round(latency_ms, 2),
            warnings=list(validation.warnings),
            model_filename=info.filename,
            estimator_class=info.estimator_class,
        )

    def predict_batch(
        self,
        model_id: str,
        records: Sequence[Mapping[str, Any]] | pd.DataFrame,
    ) -> np.ndarray:
        """Run a validated vectorized batch prediction returning a 1D float64 array."""
        info = self.loader.get_model_info(model_id)
        features_df = build_batch_dataframe(info, records)
        model = self.loader.load_model(model_id)
        raw_pred = model.predict(features_df)
        arr = np.asarray(raw_pred, dtype=np.float64).ravel()
        if arr.size != len(features_df) or not np.all(np.isfinite(arr)):
            raise RuntimeError(
                f"Model '{model_id}' produced invalid batch output (size={arr.size}, expected={len(features_df)})."
            )
        return arr

    def predict_multiple(
        self,
        model_ids: Sequence[str],
        raw_inputs: Mapping[str, Any],
        *,
        season_override: int | None = None,
    ) -> tuple[list[PredictionResult], dict[str, str]]:
        """Run predictions across multiple models, isolating per-model errors."""
        results: list[PredictionResult] = []
        errors: dict[str, str] = {}
        for mid in model_ids:
            try:
                results.append(
                    self.predict_single(mid, raw_inputs, season_override=season_override)
                )
            except Exception as exc:
                errors[mid] = str(exc)
        return results, errors

    @staticmethod
    def compute_derived_current(
        u_result: PredictionResult,
        v_result: PredictionResult,
    ) -> DerivedCurrentResult:
        """Compute current magnitude and direction from predicted U and V components."""
        u = float(u_result.predicted_value)
        v = float(v_result.predicted_value)
        mag = math.hypot(u, v)
        rad = math.atan2(v, u)
        return DerivedCurrentResult(
            u_value=u,
            v_value=v,
            magnitude_ms=mag,
            direction_rad=rad,
            direction_math_deg=direction_rad_to_math_deg(rad),
            direction_compass_deg=direction_rad_to_compass_deg(rad),
        )
