"""Scientific and numerical input validation for NeelDrishti."""

from __future__ import annotations

import datetime as dt
import math
from dataclasses import dataclass, field
from typing import Any, Mapping

from config.settings import (
    FEATURE_SPECS,
    LAT_MAX,
    LAT_MIN,
    LON_MAX,
    LON_MIN,
    TRAIN_DOY_MAX,
    TRAIN_DOY_MIN,
    compute_current_direction_rad,
    compute_current_magnitude,
    month_to_season,
)
from core.model_loader import ModelInfo


@dataclass
class ValidationResult:
    """Outcome of validating inputs for a specific model."""

    is_valid: bool
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    normalized_inputs: dict[str, float] = field(default_factory=dict)


def _to_finite_float(name: str, value: Any) -> float:
    if value is None or isinstance(value, bool):
        raise ValueError(f"'{name}' is required and must be a finite number.")
    try:
        num = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"'{name}' must be numeric, got {value!r}.") from exc
    if not math.isfinite(num):
        raise ValueError(f"'{name}' must be finite (not NaN or Inf), got {value!r}.")
    return num


def parse_observation_date(date_value: Any) -> dt.date:
    """Parse a date object or ISO date string into datetime.date."""
    if isinstance(date_value, dt.datetime):
        return date_value.date()
    if isinstance(date_value, dt.date):
        return date_value
    if isinstance(date_value, str):
        try:
            return dt.date.fromisoformat(date_value.strip())
        except ValueError as exc:
            raise ValueError(f"Invalid date string '{date_value}'. Expected YYYY-MM-DD.") from exc
    raise ValueError(f"Invalid date value: {date_value!r}")


def validate_inputs_for_model(
    model_info: ModelInfo,
    raw_inputs: Mapping[str, Any],
    *,
    season_override: int | None = None,
) -> ValidationResult:
    """Validate geographic, temporal, and environmental inputs against model requirements.

    Enforces:
    - Bay of Bengal bounds (5°N–15°N, 80°E–92°E)
    - Non-negative depth
    - Finite numeric values for every required feature
    - Derived current magnitude/direction consistency
    - Explicit extrapolation warnings when inputs lie outside recovered training tree splits
    """
    errors: list[str] = []
    warnings: list[str] = []
    normalized: dict[str, float] = {}

    # 1. Temporal fields: derive from `date` if supplied, otherwise require explicit day_of_year/month/season
    has_date = "date" in raw_inputs and raw_inputs["date"] is not None
    if has_date:
        try:
            obs_date = parse_observation_date(raw_inputs["date"])
            doy = int(obs_date.timetuple().tm_yday)
            mon = int(obs_date.month)
            sea = int(season_override) if season_override is not None else month_to_season(mon)
            if not 1 <= sea <= 4:
                errors.append(f"Season code must be 1, 2, 3, or 4; got {sea!r}.")
            else:
                normalized["day_of_year"] = float(doy)
                normalized["month"] = float(mon)
                normalized["season"] = float(sea)
        except ValueError as exc:
            errors.append(str(exc))
    else:
        for tkey, lo, hi in [("day_of_year", 1, 366), ("month", 1, 12), ("season", 1, 4)]:
            if tkey not in model_info.feature_names_in:
                continue
            val = season_override if (tkey == "season" and season_override is not None) else raw_inputs.get(tkey)
            if val is None and tkey == "season" and "month" in normalized:
                normalized["season"] = float(month_to_season(int(normalized["month"])))
                continue
            try:
                num = _to_finite_float(tkey, val)
                if not (lo <= num <= hi):
                    errors.append(f"'{tkey}' must be between {lo} and {hi}, got {num}.")
                else:
                    normalized[tkey] = float(num)
            except ValueError as exc:
                errors.append(str(exc))

    # 2. Temporal training-domain warning
    if "day_of_year" in normalized:
        doy_val = normalized["day_of_year"]
        if doy_val < TRAIN_DOY_MIN or doy_val > TRAIN_DOY_MAX:
            warnings.append(
                f"Temporal extrapolation: day_of_year={int(doy_val)} (month={int(normalized.get('month', 0))}) "
                f"is outside the recovered training domain (May 31 – Dec 31, day_of_year {TRAIN_DOY_MIN}–{TRAIN_DOY_MAX})."
            )

    # 3. Validate all direct non-temporal, non-derived features required by this model
    derived_names = {"current_magnitude", "current_direction"}
    temporal_names = {"day_of_year", "month", "season"}
    for fname in model_info.feature_names_in:
        if fname in temporal_names or fname in derived_names:
            continue
        if fname not in raw_inputs:
            errors.append(f"Missing required feature '{fname}' for model '{model_info.id}'.")
            continue
        try:
            num = _to_finite_float(fname, raw_inputs[fname])
        except ValueError as exc:
            errors.append(str(exc))
            continue

        # Geographic & physical hard validation rules
        if fname == "latitude" and not (LAT_MIN <= num <= LAT_MAX):
            errors.append(
                f"Latitude {num}°N is outside the Bay of Bengal study region ({LAT_MIN}°N to {LAT_MAX}°N)."
            )
            continue
        if fname == "longitude" and not (LON_MIN <= num <= LON_MAX):
            errors.append(
                f"Longitude {num}°E is outside the Bay of Bengal study region ({LON_MIN}°E to {LON_MAX}°E)."
            )
            continue
        if fname == "depth" and num < 0.0:
            errors.append(f"Depth must be non-negative (>= 0 m), got {num} m.")
            continue

        spec = FEATURE_SPECS.get(fname)
        if spec:
            min_hard = spec.get("min_hard")
            max_hard = spec.get("max_hard")
            if min_hard is not None and num < min_hard:
                errors.append(f"'{fname}'={num} is below valid physical minimum ({min_hard} {spec['unit']}).")
                continue
            if max_hard is not None and num > max_hard:
                errors.append(f"'{fname}'={num} exceeds valid physical maximum ({max_hard} {spec['unit']}).")
                continue

        normalized[fname] = num

    # 4. Compute/validate derived current features when required
    if model_info.requires_derived_current:
        if "uo" in normalized and "vo" in normalized:
            calc_mag = compute_current_magnitude(normalized["uo"], normalized["vo"])
            calc_dir = compute_current_direction_rad(normalized["uo"], normalized["vo"])
            if "current_magnitude" in model_info.feature_names_in:
                normalized["current_magnitude"] = calc_mag
            if "current_direction" in model_info.feature_names_in:
                normalized["current_direction"] = calc_dir
        else:
            # Allow explicit direct values only if caller did not supply uo/vo (already flagged above if missing)
            for cname in derived_names:
                if cname in model_info.feature_names_in and cname not in normalized:
                    if cname in raw_inputs:
                        try:
                            normalized[cname] = _to_finite_float(cname, raw_inputs[cname])
                        except ValueError as exc:
                            errors.append(str(exc))

    # 5. Extrapolation checks against recovered decision-tree split bounds
    for fname, val in normalized.items():
        if fname in {"month", "season", "day_of_year"}:
            continue
        bounds = model_info.feature_split_bounds.get(fname)
        if not bounds:
            continue
        lo = bounds.get("min_split")
        hi = bounds.get("max_split")
        if lo is not None and val < lo:
            unit = FEATURE_SPECS.get(fname, {}).get("unit", "")
            warnings.append(
                f"Extrapolation warning: '{fname}'={val:.4g} {unit} is below the model's lowest recovered split ({lo:.4g})."
            )
        elif hi is not None and val > hi:
            unit = FEATURE_SPECS.get(fname, {}).get("unit", "")
            warnings.append(
                f"Extrapolation warning: '{fname}'={val:.4g} {unit} is above the model's highest recovered split ({hi:.4g})."
            )

    return ValidationResult(
        is_valid=(len(errors) == 0),
        errors=errors,
        warnings=warnings,
        normalized_inputs=normalized,
    )
