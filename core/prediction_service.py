"""High-level prediction service supporting single, multi-parameter, grid, and depth-profile queries."""

from __future__ import annotations

from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

from core.model_loader import ModelInfo, ModelLoader
from core.prediction_engine import DerivedCurrentResult, PredictionEngine, PredictionResult
from core.validation import validate_inputs_for_model


class PredictionService:
    """Facade combining ModelLoader and PredictionEngine for the Streamlit app."""

    def __init__(self, loader: ModelLoader | None = None) -> None:
        self.loader = loader if loader is not None else ModelLoader()
        self.engine = PredictionEngine(self.loader)

    def get_primary_models(self, category: str | None = None) -> list[ModelInfo]:
        return [
            self.loader.get_model_info(mid)
            for mid in self.loader.list_model_ids(role="primary", category=category)
        ]

    def get_baseline_models(self) -> list[ModelInfo]:
        return [
            self.loader.get_model_info(mid)
            for mid in self.loader.list_model_ids(role="baseline")
        ]

    def get_compatible_model_ids(self, reference_model_id: str, *, include_baselines: bool = False) -> list[str]:
        """Return all models sharing the exact same feature schema as reference_model_id."""
        ref = self.loader.get_model_info(reference_model_id)
        role = None if include_baselines else "primary"
        return [
            mid
            for mid in self.loader.list_model_ids(role=role)
            if self.loader.get_model_info(mid).feature_names_in == ref.feature_names_in
        ]

    def predict(
        self,
        model_id: str,
        raw_inputs: Mapping[str, Any],
        *,
        season_override: int | None = None,
    ) -> PredictionResult:
        return self.engine.predict_single(model_id, raw_inputs, season_override=season_override)

    def predict_family(
        self,
        model_ids: Sequence[str],
        raw_inputs: Mapping[str, Any],
        *,
        season_override: int | None = None,
    ) -> tuple[list[PredictionResult], dict[str, str], DerivedCurrentResult | None]:
        results, errors = self.engine.predict_multiple(
            model_ids, raw_inputs, season_override=season_override
        )
        by_id = {r.model_id: r for r in results}
        derived = None
        if "u_current" in by_id and "v_current" in by_id:
            derived = self.engine.compute_derived_current(by_id["u_current"], by_id["v_current"])
        return results, errors, derived

    def predict_spatial_grid(
        self,
        model_id: str,
        base_inputs: Mapping[str, Any],
        *,
        lat_min: float = 5.5,
        lat_max: float = 14.5,
        lon_min: float = 80.5,
        lon_max: float = 91.5,
        grid_steps: int = 12,
        season_override: int | None = None,
    ) -> tuple[pd.DataFrame, list[str]]:
        """Evaluate a model across a real lat/lon grid holding all other verified inputs fixed.

        No spatial interpolation or fabricated surface smoothing is applied.
        """
        if not 2 <= int(grid_steps) <= 30:
            raise ValueError("grid_steps must be between 2 and 30.")
        info = self.loader.get_model_info(model_id)

        # Validate anchor inputs first (at grid center)
        anchor = dict(base_inputs)
        anchor["latitude"] = (lat_min + lat_max) / 2.0
        anchor["longitude"] = (lon_min + lon_max) / 2.0
        check = validate_inputs_for_model(info, anchor, season_override=season_override)
        if not check.is_valid:
            raise ValueError("; ".join(check.errors))

        lats = np.linspace(lat_min, lat_max, int(grid_steps))
        lons = np.linspace(lon_min, lon_max, int(grid_steps))
        lon_mesh, lat_mesh = np.meshgrid(lons, lats)
        n_pts = lat_mesh.size

        data: dict[str, np.ndarray] = {}
        for fname in info.feature_names_in:
            if fname == "latitude":
                data[fname] = lat_mesh.ravel()
            elif fname == "longitude":
                data[fname] = lon_mesh.ravel()
            else:
                data[fname] = np.full(n_pts, float(check.normalized_inputs[fname]), dtype=np.float64)

        df = pd.DataFrame(data, columns=list(info.feature_names_in))
        preds = self.engine.predict_batch(model_id, df)
        out = pd.DataFrame(
            {
                "latitude": df["latitude"],
                "longitude": df["longitude"],
                "predicted_value": preds,
                "variable": info.variable,
                "unit": info.unit,
                "data_origin": "ML Model Prediction (Fixed Conditional Inputs)",
            }
        )
        return out, check.warnings

    def predict_depth_profile(
        self,
        model_ids: Sequence[str],
        base_inputs: Mapping[str, Any],
        depths: Sequence[float],
        *,
        season_override: int | None = None,
    ) -> tuple[dict[str, pd.DataFrame], dict[str, list[str]], dict[str, str]]:
        """Evaluate one or more models strictly at the supplied explicit depth levels.

        No intermediate depth values are fabricated or interpolated.
        """
        depth_arr = np.asarray(list(depths), dtype=np.float64)
        if depth_arr.size == 0:
            raise ValueError("At least one depth level must be provided.")
        if np.any(~np.isfinite(depth_arr)) or np.any(depth_arr < 0):
            raise ValueError("All depth values must be finite and non-negative (>= 0 m).")
        depth_arr = np.sort(np.unique(depth_arr))

        profiles: dict[str, pd.DataFrame] = {}
        warnings_map: dict[str, list[str]] = {}
        errors_map: dict[str, str] = {}

        for mid in model_ids:
            try:
                info = self.loader.get_model_info(mid)
                anchor = dict(base_inputs)
                anchor["depth"] = float(depth_arr[0])
                check = validate_inputs_for_model(info, anchor, season_override=season_override)
                if not check.is_valid:
                    raise ValueError("; ".join(check.errors))

                # Collect warnings across min and max depth too
                w_list = list(check.warnings)
                if depth_arr.size > 1:
                    anchor_deep = dict(base_inputs)
                    anchor_deep["depth"] = float(depth_arr[-1])
                    check_deep = validate_inputs_for_model(
                        info, anchor_deep, season_override=season_override
                    )
                    for w in check_deep.warnings:
                        if w not in w_list:
                            w_list.append(w)

                n_pts = depth_arr.size
                data: dict[str, np.ndarray] = {}
                for fname in info.feature_names_in:
                    if fname == "depth":
                        data[fname] = depth_arr
                    else:
                        data[fname] = np.full(n_pts, float(check.normalized_inputs[fname]), dtype=np.float64)
                df = pd.DataFrame(data, columns=list(info.feature_names_in))
                preds = self.engine.predict_batch(mid, df)
                profiles[mid] = pd.DataFrame(
                    {
                        "depth_m": depth_arr,
                        "predicted_value": preds,
                        "variable": info.variable,
                        "display_name": info.display_name,
                        "unit": info.unit,
                    }
                )
                warnings_map[mid] = w_list
            except Exception as exc:
                errors_map[mid] = str(exc)

        return profiles, warnings_map, errors_map
