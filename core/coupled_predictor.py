"""Coupled iterative 4-input prediction engine for unreachable ocean regions.

Because the 10 recovered Random Forest models form a symmetric coupled system:
  - Biogeochemical (6 models): (lat, lon, depth, date, elev, physical) -> (chl, o2, no3, po4, si, nppv)
  - Physical (4 models):       (lat, lon, depth, date, elev, biogeo)   -> (thetao, so, uo, vo)

This module estimates ALL 10 ocean parameters from only (latitude, longitude, depth, date)
using real alternating calls to the verified models — never retraining, never inventing formulas.

Optional nearest-station seeding (either user-entered readings or an uploaded CSV of known
reachable ocean observations) anchors the starting state and seafloor elevation before refinement.
"""

from __future__ import annotations

import datetime as dt
import math
from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

from config.settings import (
    FEATURE_SPECS,
    LAT_MAX,
    LAT_MIN,
    LON_MAX,
    LON_MIN,
    TRAIN_DOY_MIN,
    direction_rad_to_compass_deg,
    direction_rad_to_math_deg,
    month_to_season,
)
from core.prediction_engine import DerivedCurrentResult, PredictionResult
from core.prediction_service import PredictionService
from core.validation import parse_observation_date

BIO_MODEL_IDS: tuple[str, ...] = (
    "chlorophyll",
    "dissolved_oxygen",
    "nitrate",
    "phosphate",
    "silicate",
    "net_primary_production",
)
PHYS_MODEL_IDS: tuple[str, ...] = (
    "temperature",
    "salinity",
    "u_current",
    "v_current",
)

MODEL_TO_VAR: dict[str, str] = {
    "chlorophyll": "chl",
    "dissolved_oxygen": "o2",
    "nitrate": "no3",
    "phosphate": "po4",
    "silicate": "si",
    "net_primary_production": "nppv",
    "temperature": "thetao",
    "salinity": "so",
    "u_current": "uo",
    "v_current": "vo",
}

VAR_TO_MODEL: dict[str, str] = {v: k for k, v in MODEL_TO_VAR.items()}

# Flexible column aliases for user-uploaded "nearest known ocean data" CSV files
_COL_ALIASES: dict[str, tuple[str, ...]] = {
    "latitude": ("latitude", "lat"),
    "longitude": ("longitude", "lon", "lng"),
    "depth": ("depth", "depth_m"),
    "elevation": ("elevation", "elev", "bathymetry", "seafloor_depth"),
    "thetao": ("thetao", "temperature", "temp", "sst", "sea_water_temperature"),
    "so": ("so", "salinity", "sal", "sss", "sea_water_salinity"),
    "uo": ("uo", "u_current", "u", "eastward_current"),
    "vo": ("vo", "v_current", "v", "northward_current"),
    "chl": ("chl", "chlorophyll", "chlorophyll_a", "chla"),
    "o2": ("o2", "dissolved_oxygen", "oxygen", "do"),
    "no3": ("no3", "nitrate"),
    "po4": ("po4", "phosphate"),
    "si": ("si", "silicate"),
    "nppv": ("nppv", "npp", "net_primary_production", "primary_production"),
}


@dataclass
class NearestStationMatch:
    """Result of finding the closest reachable ocean observation in a CSV dataset."""

    distance_km: float
    depth_diff_m: float | None
    station_lat: float
    station_lon: float
    station_depth: float | None
    elevation: float | None
    physical_seed: dict[str, float]
    biogeo_seed: dict[str, float]
    row_index: int


@dataclass
class CoupledPredictionResult:
    """Full 10-parameter prediction produced from (date, depth, lat, lon)."""

    predictions: dict[str, PredictionResult]
    derived_current: DerivedCurrentResult
    iterations_run: int
    converged: bool
    final_delta_temp: float
    final_delta_sal: float
    convergence_history: list[dict[str, float]] = field(default_factory=list)
    seed_source: str = ""
    elevation_used: float = -3400.0
    nearest_station: NearestStationMatch | None = None
    warnings: list[str] = field(default_factory=list)
    data_origin: str = "Coupled Iterative ML Estimate"


def haversine_km(lat1: float, lon1: float, lat2: np.ndarray, lon2: np.ndarray) -> np.ndarray:
    """Vectorized great-circle distance in kilometers."""
    r = 6371.0
    p1 = math.radians(lat1)
    p2 = np.radians(lat2)
    dp = np.radians(lat2 - lat1)
    dl = np.radians(lon2 - lon1)
    a = np.sin(dp / 2.0) ** 2 + math.cos(p1) * np.cos(p2) * np.sin(dl / 2.0) ** 2
    return 2.0 * r * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))


def _canonicalize_columns(df: pd.DataFrame) -> dict[str, str]:
    lower_map = {str(c).strip().lower(): str(c) for c in df.columns}
    found: dict[str, str] = {}
    for canonical, aliases in _COL_ALIASES.items():
        for alias in aliases:
            if alias in lower_map:
                found[canonical] = lower_map[alias]
                break
    return found


def find_nearest_station(
    df: pd.DataFrame,
    target_lat: float,
    target_lon: float,
    target_depth: float,
) -> NearestStationMatch:
    """Find the closest reachable row in `df` using horizontal distance + depth proximity."""
    if df.empty:
        raise ValueError("Uploaded dataset is empty.")
    col_map = _canonicalize_columns(df)
    if "latitude" not in col_map or "longitude" not in col_map:
        raise ValueError(
            "Dataset must include latitude and longitude columns (e.g., `latitude`, `longitude` or `lat`, `lon`)."
        )

    lats = pd.to_numeric(df[col_map["latitude"]], errors="coerce").to_numpy(dtype=np.float64)
    lons = pd.to_numeric(df[col_map["longitude"]], errors="coerce").to_numpy(dtype=np.float64)
    valid = np.isfinite(lats) & np.isfinite(lons)
    if not np.any(valid):
        raise ValueError("Dataset contains no valid numeric latitude/longitude rows.")

    dist_km = np.full(len(df), np.inf, dtype=np.float64)
    dist_km[valid] = haversine_km(float(target_lat), float(target_lon), lats[valid], lons[valid])

    score = dist_km.copy()
    depth_arr = None
    if "depth" in col_map:
        depth_arr = pd.to_numeric(df[col_map["depth"]], errors="coerce").to_numpy(dtype=np.float64)
        depth_valid = valid & np.isfinite(depth_arr)
        # Weight 1 m of vertical depth difference similarly to 0.25 km horizontal distance
        # so thermocline depth matches remain prioritized over surface-to-deep mismatches.
        score[depth_valid] = dist_km[depth_valid] + 0.25 * np.abs(depth_arr[depth_valid] - float(target_depth))

    best_idx = int(np.argmin(score))
    row = df.iloc[best_idx]

    def _get_float(canon: str) -> float | None:
        if canon not in col_map:
            return None
        try:
            v = float(row[col_map[canon]])
            return v if math.isfinite(v) else None
        except (TypeError, ValueError):
            return None

    phys_seed = {
        k: v for k in ("thetao", "so", "uo", "vo") if (v := _get_float(k)) is not None
    }
    bio_seed = {
        k: v for k in ("chl", "o2", "no3", "po4", "si", "nppv") if (v := _get_float(k)) is not None
    }
    st_depth = _get_float("depth")

    return NearestStationMatch(
        distance_km=float(dist_km[best_idx]),
        depth_diff_m=(abs(st_depth - float(target_depth)) if st_depth is not None else None),
        station_lat=float(lats[best_idx]),
        station_lon=float(lons[best_idx]),
        station_depth=st_depth,
        elevation=_get_float("elevation"),
        physical_seed=phys_seed,
        biogeo_seed=bio_seed,
        row_index=best_idx,
    )


def _validate_4_inputs(
    lat: float,
    lon: float,
    depth: float,
    obs_date: Any,
    season_override: int | None = None,
) -> tuple[float, float, float, dt.date, int, int, int, list[str]]:
    lat_f = float(lat)
    lon_f = float(lon)
    depth_f = float(depth)
    if not (math.isfinite(lat_f) and LAT_MIN <= lat_f <= LAT_MAX):
        raise ValueError(f"Latitude {lat_f}°N must be within Bay of Bengal bounds ({LAT_MIN}°N–{LAT_MAX}°N).")
    if not (math.isfinite(lon_f) and LON_MIN <= lon_f <= LON_MAX):
        raise ValueError(f"Longitude {lon_f}°E must be within Bay of Bengal bounds ({LON_MIN}°E–{LON_MAX}°E).")
    if not (math.isfinite(depth_f) and depth_f >= 0.0):
        raise ValueError(f"Water depth must be non-negative (>= 0 m), got {depth_f}.")

    parsed_date = parse_observation_date(obs_date)
    doy = int(parsed_date.timetuple().tm_yday)
    mon = int(parsed_date.month)
    sea = int(season_override) if season_override is not None else month_to_season(mon)
    if not 1 <= sea <= 4:
        raise ValueError(f"Season code must be 1–4, got {sea}.")

    warnings: list[str] = []
    if doy < TRAIN_DOY_MIN:
        warnings.append(
            f"Temporal extrapolation: {parsed_date.strftime('%b %d')} (day {doy}) is outside "
            "the recovered training window (May 31 – Dec 31)."
        )
    if depth_f > 902.3:
        warnings.append(
            f"Depth extrapolation: {depth_f:.0f} m exceeds the dataset depth range (0.5–902.3 m)."
        )
    elif depth_f > 317.4:
        warnings.append(
            f"Net Primary Production note: {depth_f:.0f} m is deeper than its trained split limit (~317 m)."
        )
    return lat_f, lon_f, depth_f, parsed_date, doy, mon, sea, warnings


def _default_phys_seed(service: PredictionService, depth: float) -> dict[str, float]:
    """Build a transparent initial physical seed from recovered model split medians.

    This is ONLY the iteration starting point; all final values are predicted by the real models.
    """
    info_ref = service.loader.get_model_info("chlorophyll")
    seed: dict[str, float] = {}
    for var in ("thetao", "so", "uo", "vo"):
        b = info_ref.feature_split_bounds.get(var, {})
        seed[var] = float(b.get("median_split", FEATURE_SPECS[var]["default"]))
    # Simple depth-regime starting hint (matches typical Bay of Bengal surface vs deep regime
    # so thermocline iterations anchor in the physically appropriate branch).
    if depth <= 30.0:
        seed["thetao"] = max(seed["thetao"], 28.0)
        seed["so"] = min(seed["so"], 33.8)
    elif depth >= 250.0:
        seed["thetao"] = min(seed["thetao"], 12.0)
        seed["so"] = max(seed["so"], 34.9)
    return seed


def _default_elevation(service: PredictionService) -> float:
    return -3377.0


def _resolve_seed(
    service: PredictionService,
    lat: float,
    lon: float,
    depth: float,
    elevation: float | None,
    seed_phys: Mapping[str, float] | None,
    nearest_df: pd.DataFrame | None,
) -> tuple[dict[str, float], float, str, NearestStationMatch | None]:
    base_seed = _default_phys_seed(service, depth)
    elev_used = float(elevation) if elevation is not None else _default_elevation(service)
    match: NearestStationMatch | None = None
    seed_source = "Recovered Training-Domain Starting Seed (no nearby station supplied)"

    if nearest_df is not None:
        match = find_nearest_station(nearest_df, lat, lon, depth)
        for k, v in match.physical_seed.items():
            base_seed[k] = v
        if elevation is None and match.elevation is not None:
            elev_used = match.elevation
        depth_note = (
            f", Δdepth {match.depth_diff_m:.0f} m" if match.depth_diff_m is not None else ""
        )
        seed_source = (
            f"Nearest Known Station in CSV ({match.distance_km:.1f} km away{depth_note})"
        )
    elif seed_phys:
        for k, v in seed_phys.items():
            if k in base_seed and v is not None and math.isfinite(float(v)):
                base_seed[k] = float(v)
        seed_source = "User-Provided Nearest Ocean Reading"

    return base_seed, elev_used, seed_source, match


def predict_all_from_4_inputs(
    service: PredictionService,
    latitude: float,
    longitude: float,
    depth: float,
    obs_date: Any,
    *,
    elevation: float | None = None,
    seed_phys: Mapping[str, float] | None = None,
    nearest_df: pd.DataFrame | None = None,
    max_iterations: int = 6,
    season_override: int | None = None,
) -> CoupledPredictionResult:
    """Estimate all 10 Bay of Bengal parameters using only (lat, lon, depth, date) + optional seed."""
    lat, lon, dep, parsed_date, doy, mon, sea, warnings = _validate_4_inputs(
        latitude, longitude, depth, obs_date, season_override=season_override
    )
    cur_phys, elev_used, seed_source, match = _resolve_seed(
        service, lat, lon, dep, elevation, seed_phys, nearest_df
    )

    if match is not None and not match.physical_seed and not match.biogeo_seed:
        warnings.append(
            "The nearest CSV row had no recognized physical or nutrient columns; "
            "using its location/elevation context with the default starting seed."
        )

    history: list[dict[str, float]] = []
    converged = False
    delta_t = float("inf")
    delta_s = float("inf")
    last_bio_results: list[PredictionResult] = []
    last_phys_results: list[PredictionResult] = []
    derived: DerivedCurrentResult | None = None
    iters = 0

    for it in range(1, max(1, int(max_iterations)) + 1):
        iters = it
        inp_bio = {
            "latitude": lat,
            "longitude": lon,
            "depth": dep,
            "date": parsed_date,
            "elevation": elev_used,
            **cur_phys,
        }
        bio_results, bio_errors, _ = service.predict_family(
            BIO_MODEL_IDS, inp_bio, season_override=sea
        )
        if bio_errors:
            raise RuntimeError(f"Biogeochemical iteration failed: {bio_errors}")
        cur_bio = {MODEL_TO_VAR[r.model_id]: r.predicted_value for r in bio_results}

        inp_phys = {
            "latitude": lat,
            "longitude": lon,
            "depth": dep,
            "date": parsed_date,
            "elevation": elev_used,
            **cur_bio,
        }
        phys_results, phys_errors, drv = service.predict_family(
            PHYS_MODEL_IDS, inp_phys, season_override=sea
        )
        if phys_errors:
            raise RuntimeError(f"Physical iteration failed: {phys_errors}")
        new_phys = {MODEL_TO_VAR[r.model_id]: r.predicted_value for r in phys_results}

        delta_t = abs(new_phys["thetao"] - cur_phys["thetao"])
        delta_s = abs(new_phys["so"] - cur_phys["so"])
        cur_phys = new_phys
        last_bio_results = bio_results
        last_phys_results = phys_results
        derived = drv

        history.append(
            {
                "iteration": float(it),
                "thetao": round(cur_phys["thetao"], 4),
                "so": round(cur_phys["so"], 4),
                "chl": round(cur_bio["chl"], 4),
                "o2": round(cur_bio["o2"], 2),
                "delta_temp_c": round(delta_t, 5),
                "delta_sal_psu": round(delta_s, 5),
            }
        )

        if delta_t < 0.05 and delta_s < 0.02:
            converged = True
            break

    # One final consistent bio pass? No, keep the last bio/phys coupled pair directly
    if not converged:
        warnings.append(
            f"Iterative coupling did not fully settle within {iters} steps "
            f"(last ΔTemp={delta_t:.2f}°C). Providing nearest known station data improves accuracy "
            "in transition zones like the thermocline."
        )

    predictions: dict[str, PredictionResult] = {}
    for r in last_phys_results + last_bio_results:
        r.data_origin = "Coupled Iterative ML Estimate"
        r.warnings = []
        predictions[r.model_id] = r

    if derived is None:
        u_r = predictions["u_current"]
        v_r = predictions["v_current"]
        derived = service.engine.compute_derived_current(u_r, v_r)
    derived.data_origin = "Derived from Coupled ML Estimate"

    return CoupledPredictionResult(
        predictions=predictions,
        derived_current=derived,
        iterations_run=iters,
        converged=converged,
        final_delta_temp=float(delta_t),
        final_delta_sal=float(delta_s),
        convergence_history=history,
        seed_source=seed_source,
        elevation_used=elev_used,
        nearest_station=match,
        warnings=warnings,
    )


def _run_batch_coupled(
    service: PredictionService,
    lats: np.ndarray,
    lons: np.ndarray,
    depths: np.ndarray,
    obs_date: dt.date,
    season: int,
    elevation: float,
    seed_phys: Mapping[str, float],
    iterations: int = 4,
) -> tuple[dict[str, np.ndarray], float]:
    """Vectorized coupled iteration returning predicted arrays for all 10 variables."""
    n = lats.size
    doy = np.full(n, float(obs_date.timetuple().tm_yday), dtype=np.float64)
    mon = np.full(n, float(obs_date.month), dtype=np.float64)
    sea = np.full(n, float(season), dtype=np.float64)
    elev = np.full(n, float(elevation), dtype=np.float64)

    cur_phys = {
        k: np.full(n, float(seed_phys[k]), dtype=np.float64)
        for k in ("thetao", "so", "uo", "vo")
    }
    cur_bio: dict[str, np.ndarray] = {}
    last_max_dt = 0.0

    for _ in range(max(1, int(iterations))):
        uo = cur_phys["uo"]
        vo = cur_phys["vo"]
        bio_df = pd.DataFrame(
            {
                "latitude": lats,
                "longitude": lons,
                "depth": depths,
                "day_of_year": doy,
                "month": mon,
                "season": sea,
                "elevation": elev,
                "thetao": cur_phys["thetao"],
                "so": cur_phys["so"],
                "uo": uo,
                "vo": vo,
                "current_magnitude": np.hypot(uo, vo),
                "current_direction": np.arctan2(vo, uo),
            }
        )
        for mid in BIO_MODEL_IDS:
            cur_bio[MODEL_TO_VAR[mid]] = service.engine.predict_batch(mid, bio_df)

        phys_df = pd.DataFrame(
            {
                "latitude": lats,
                "longitude": lons,
                "depth": depths,
                "day_of_year": doy,
                "month": mon,
                "season": sea,
                "elevation": elev,
                "chl": cur_bio["chl"],
                "o2": cur_bio["o2"],
                "no3": cur_bio["no3"],
                "po4": cur_bio["po4"],
                "si": cur_bio["si"],
                "nppv": cur_bio["nppv"],
            }
        )
        new_phys = {
            MODEL_TO_VAR[mid]: service.engine.predict_batch(mid, phys_df)
            for mid in PHYS_MODEL_IDS
        }
        last_max_dt = float(np.max(np.abs(new_phys["thetao"] - cur_phys["thetao"])))
        cur_phys = new_phys

    all_vars = {**cur_phys, **cur_bio}
    return all_vars, last_max_dt


def predict_grid_from_4_inputs(
    service: PredictionService,
    obs_date: Any,
    depth: float,
    *,
    lat_min: float = 5.5,
    lat_max: float = 14.5,
    lon_min: float = 80.5,
    lon_max: float = 91.5,
    grid_steps: int = 9,
    elevation: float | None = None,
    seed_phys: Mapping[str, float] | None = None,
    iterations: int = 4,
    season_override: int | None = None,
) -> tuple[pd.DataFrame, list[str], float]:
    """Predict all 10 variables across a Bay of Bengal lat/lon grid from only date & depth."""
    if not 2 <= int(grid_steps) <= 25:
        raise ValueError("grid_steps must be between 2 and 25.")
    _, _, dep, parsed_date, _, _, sea, warnings = _validate_4_inputs(
        (lat_min + lat_max) / 2.0,
        (lon_min + lon_max) / 2.0,
        depth,
        obs_date,
        season_override=season_override,
    )
    if not (LAT_MIN <= lat_min < lat_max <= LAT_MAX):
        raise ValueError(f"Latitude range must lie inside {LAT_MIN}°N–{LAT_MAX}°N.")
    if not (LON_MIN <= lon_min < lon_max <= LON_MAX):
        raise ValueError(f"Longitude range must lie inside {LON_MIN}°E–{LON_MAX}°E.")

    base_seed = _default_phys_seed(service, dep)
    if seed_phys:
        for k, v in seed_phys.items():
            if k in base_seed and v is not None and math.isfinite(float(v)):
                base_seed[k] = float(v)
    elev_used = float(elevation) if elevation is not None else _default_elevation(service)

    lats_1d = np.linspace(lat_min, lat_max, int(grid_steps))
    lons_1d = np.linspace(lon_min, lon_max, int(grid_steps))
    lon_m, lat_m = np.meshgrid(lons_1d, lats_1d)
    lats_flat = lat_m.ravel()
    lons_flat = lon_m.ravel()
    depths_flat = np.full(lats_flat.size, dep, dtype=np.float64)

    all_vars, max_dt = _run_batch_coupled(
        service, lats_flat, lons_flat, depths_flat, parsed_date, sea, elev_used, base_seed, iterations=iterations
    )
    out = pd.DataFrame(
        {
            "latitude": lats_flat,
            "longitude": lons_flat,
            "depth_m": depths_flat,
            **all_vars,
        }
    )
    out["current_speed"] = np.hypot(out["uo"], out["vo"])
    out["current_dir_deg"] = (90.0 - np.degrees(np.arctan2(out["vo"], out["uo"]))) % 360.0
    out["data_origin"] = "Coupled Iterative ML Estimate"
    return out, warnings, max_dt


def predict_profile_from_4_inputs(
    service: PredictionService,
    latitude: float,
    longitude: float,
    obs_date: Any,
    depths: Sequence[float],
    *,
    elevation: float | None = None,
    seed_phys: Mapping[str, float] | None = None,
    iterations: int = 5,
    season_override: int | None = None,
) -> tuple[pd.DataFrame, list[str], float]:
    """Predict vertical profiles for all 10 variables from only (lat, lon, date, depths)."""
    depth_arr = np.asarray(list(depths), dtype=np.float64)
    if depth_arr.size == 0 or np.any(~np.isfinite(depth_arr)) or np.any(depth_arr < 0):
        raise ValueError("Provide at least one finite non-negative depth value.")
    depth_arr = np.sort(np.unique(depth_arr))

    lat, lon, _, parsed_date, _, _, sea, warnings = _validate_4_inputs(
        latitude, longitude, float(depth_arr[-1]), obs_date, season_override=season_override
    )
    elev_used = float(elevation) if elevation is not None else _default_elevation(service)

    # Smart depth-aware starting seed (warm near surface, cool in deep water) when no manual seed given
    if seed_phys:
        base_seed = _default_phys_seed(service, float(np.median(depth_arr)))
        for k, v in seed_phys.items():
            if k in base_seed and v is not None and math.isfinite(float(v)):
                base_seed[k] = float(v)
        thetao_seed = np.full(depth_arr.size, base_seed["thetao"], dtype=np.float64)
        so_seed = np.full(depth_arr.size, base_seed["so"], dtype=np.float64)
        uo_seed = np.full(depth_arr.size, base_seed["uo"], dtype=np.float64)
        vo_seed = np.full(depth_arr.size, base_seed["vo"], dtype=np.float64)
    else:
        # Linear physical depth initialization purely as an iteration starting guess
        frac = np.clip(depth_arr / 400.0, 0.0, 1.0)
        thetao_seed = 29.0 - 18.5 * frac
        so_seed = 33.4 + 1.6 * frac
        uo_seed = np.zeros(depth_arr.size, dtype=np.float64)
        vo_seed = np.zeros(depth_arr.size, dtype=np.float64)

    n = depth_arr.size
    lats_arr = np.full(n, lat, dtype=np.float64)
    lons_arr = np.full(n, lon, dtype=np.float64)
    doy = np.full(n, float(parsed_date.timetuple().tm_yday), dtype=np.float64)
    mon = np.full(n, float(parsed_date.month), dtype=np.float64)
    sea_arr = np.full(n, float(sea), dtype=np.float64)
    elev = np.full(n, float(elev_used), dtype=np.float64)

    cur_phys = {"thetao": thetao_seed, "so": so_seed, "uo": uo_seed, "vo": vo_seed}
    cur_bio: dict[str, np.ndarray] = {}
    last_max_dt = 0.0

    for _ in range(max(1, int(iterations))):
        uo = cur_phys["uo"]
        vo = cur_phys["vo"]
        bio_df = pd.DataFrame(
            {
                "latitude": lats_arr,
                "longitude": lons_arr,
                "depth": depth_arr,
                "day_of_year": doy,
                "month": mon,
                "season": sea_arr,
                "elevation": elev,
                "thetao": cur_phys["thetao"],
                "so": cur_phys["so"],
                "uo": uo,
                "vo": vo,
                "current_magnitude": np.hypot(uo, vo),
                "current_direction": np.arctan2(vo, uo),
            }
        )
        for mid in BIO_MODEL_IDS:
            cur_bio[MODEL_TO_VAR[mid]] = service.engine.predict_batch(mid, bio_df)

        phys_df = pd.DataFrame(
            {
                "latitude": lats_arr,
                "longitude": lons_arr,
                "depth": depth_arr,
                "day_of_year": doy,
                "month": mon,
                "season": sea_arr,
                "elevation": elev,
                "chl": cur_bio["chl"],
                "o2": cur_bio["o2"],
                "no3": cur_bio["no3"],
                "po4": cur_bio["po4"],
                "si": cur_bio["si"],
                "nppv": cur_bio["nppv"],
            }
        )
        new_phys = {
            MODEL_TO_VAR[mid]: service.engine.predict_batch(mid, phys_df)
            for mid in PHYS_MODEL_IDS
        }
        last_max_dt = float(np.max(np.abs(new_phys["thetao"] - cur_phys["thetao"])))
        cur_phys = new_phys

    out = pd.DataFrame(
        {
            "depth_m": depth_arr,
            "latitude": lats_arr,
            "longitude": lons_arr,
            **cur_phys,
            **cur_bio,
        }
    )
    out["current_speed"] = np.hypot(out["uo"], out["vo"])
    out["data_origin"] = "Coupled Iterative ML Estimate"
    return out, warnings, last_max_dt
