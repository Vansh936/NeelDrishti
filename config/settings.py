"""Centralized settings, study region bounds, and feature metadata for NeelDrishti."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = PROJECT_ROOT / "models"
SOURCE_MODELS_DIR = PROJECT_ROOT / "SIH Model"
CONFIG_DIR = PROJECT_ROOT / "config"
REGISTRY_PATH = CONFIG_DIR / "model_registry.json"
REPORTS_DIR = PROJECT_ROOT / "reports"
ASSETS_DIR = PROJECT_ROOT / "assets"
STYLES_PATH = ASSETS_DIR / "styles" / "theme.css"

APP_TITLE = "NeelDrishti"
APP_SUBTITLE = "AI-Powered Oceanographic Prediction System — Bay of Bengal"

# Geographical study region (Bay of Bengal)
LAT_MIN = 5.0
LAT_MAX = 15.0
LON_MIN = 80.0
LON_MAX = 92.0

# Exact dataset coverage verified from General Info.txt, processed_physics.nc, processed_bgc.nc, and Bathmetry.nc
DATASET_DATE_MIN = "2023-05-31"
DATASET_DATE_MAX = "2023-12-31"
DEPTH_MIN_M = 0.5
DEPTH_MAX_M = 902.3
ELEV_MIN_M = -4352.0
ELEV_MAX_M = 0.0

# Recovered temporal training coverage from General Info.txt & NetCDF time axes:
# 2023-05-31 (DOY 151) through 2023-12-31 (DOY 365) — 215 daily time steps.
TRAIN_DOY_MIN = 151
TRAIN_DOY_MAX = 365

EVAL_METRICS_PATH = CONFIG_DIR / "evaluation_metrics.json"

# Inferred meteorological season mapping (documented in model_recovery_report.md):
# 1 = DJF (Dec, Jan, Feb), 2 = MAM (Mar, Apr, May), 3 = JJA (Jun, Jul, Aug), 4 = SON (Sep, Oct, Nov)
SEASON_LABELS: dict[int, str] = {
    1: "1 — DJF (Dec–Feb)",
    2: "2 — MAM (Mar–May)",
    3: "3 — JJA (Jun–Aug)",
    4: "4 — SON (Sep–Nov)",
}


def month_to_season(month: int) -> int:
    """Convert calendar month (1–12) to inferred meteorological season code (1–4)."""
    if not 1 <= int(month) <= 12:
        raise ValueError(f"Month must be between 1 and 12, got {month!r}")
    return ((int(month) % 12) // 3) + 1


def compute_current_magnitude(uo: float, vo: float) -> float:
    """Return ocean current speed sqrt(uo^2 + vo^2) in m/s."""
    return math.hypot(float(uo), float(vo))


def compute_current_direction_rad(uo: float, vo: float) -> float:
    """Return ocean current direction in radians [-pi, pi] using atan2(vo, uo) (CCW from East)."""
    return math.atan2(float(vo), float(uo))


def direction_rad_to_math_deg(rad: float) -> float:
    """Convert mathematical angle in radians (CCW from East) to degrees in [-180, 180]."""
    return math.degrees(float(rad))


def direction_rad_to_compass_deg(rad: float) -> float:
    """Convert mathematical angle (CCW from East, radians) to oceanographic 'going-to' compass bearing [0, 360)."""
    return (90.0 - math.degrees(float(rad))) % 360.0


# UI Feature specifications. Defaults reflect approximate recovered medians inside the Bay of Bengal
# training domain (e.g., mid-depth / surface representative values) purely as editable form starting points.
FEATURE_SPECS: dict[str, dict[str, Any]] = {
    "latitude": {
        "label": "Latitude",
        "unit": "°N",
        "group": "spatial",
        "default": 10.0,
        "min_hard": LAT_MIN,
        "max_hard": LAT_MAX,
        "step": 0.1,
        "format": "%.3f",
        "help": "Bay of Bengal study bounds: 5.0°N to 15.0°N.",
    },
    "longitude": {
        "label": "Longitude",
        "unit": "°E",
        "group": "spatial",
        "default": 86.0,
        "min_hard": LON_MIN,
        "max_hard": LON_MAX,
        "step": 0.1,
        "format": "%.3f",
        "help": "Bay of Bengal study bounds: 80.0°E to 92.0°E.",
    },
    "depth": {
        "label": "Depth",
        "unit": "m",
        "group": "spatial",
        "default": 50.0,
        "min_hard": 0.0,
        "max_hard": 902.3,
        "step": 5.0,
        "format": "%.1f",
        "help": "Dataset joint depth range: 0.5 m to 902.3 m (physics: 0.49–902.34 m; BGC: 0.51–947.45 m).",
    },
    "elevation": {
        "label": "Bathymetric Elevation",
        "unit": "m",
        "group": "spatial",
        "default": -3377.0,
        "min_hard": -4352.0,
        "max_hard": 2475.0,
        "step": 50.0,
        "format": "%.1f",
        "help": "GEBCO Bathmetry.nc seafloor elevation (ocean pixels: -4352 to 0 m; median -3377 m).",
    },
    # Physical environmental inputs (verified from processed_physics.nc)
    "thetao": {
        "label": "Sea Water Temperature (thetao)",
        "unit": "°C",
        "group": "physical",
        "default": 28.4,
        "min_hard": 5.79,
        "max_hard": 31.46,
        "step": 0.5,
        "format": "%.2f",
        "help": "Dataset range (processed_physics.nc): 5.79 to 31.46 °C.",
    },
    "so": {
        "label": "Sea Water Salinity (so)",
        "unit": "PSU",
        "group": "physical",
        "default": 34.29,
        "min_hard": 29.40,
        "max_hard": 35.74,
        "step": 0.1,
        "format": "%.2f",
        "help": "Dataset range (processed_physics.nc): 29.40 to 35.74 PSU.",
    },
    "uo": {
        "label": "Eastward Current (uo)",
        "unit": "m/s",
        "group": "physical",
        "default": 0.00,
        "min_hard": -1.24,
        "max_hard": 1.83,
        "step": 0.05,
        "format": "%.3f",
        "help": "Dataset range (processed_physics.nc): -1.24 to 1.83 m/s.",
    },
    "vo": {
        "label": "Northward Current (vo)",
        "unit": "m/s",
        "group": "physical",
        "default": -0.01,
        "min_hard": -1.45,
        "max_hard": 2.01,
        "step": 0.05,
        "format": "%.3f",
        "help": "Dataset range (processed_physics.nc): -1.45 to 2.01 m/s.",
    },
    # Biogeochemical environmental inputs (verified from processed_bgc.nc)
    "chl": {
        "label": "Chlorophyll-a (chl)",
        "unit": "mg/m³",
        "group": "biogeochemical",
        "default": 0.10,
        "min_hard": 0.0026,
        "max_hard": 2.95,
        "step": 0.02,
        "format": "%.4f",
        "help": "Dataset range (processed_bgc.nc): 0.0026 to 2.95 mg/m³.",
    },
    "o2": {
        "label": "Dissolved Oxygen (o2)",
        "unit": "mmol/m³",
        "group": "biogeochemical",
        "default": 82.5,
        "min_hard": 1.00,
        "max_hard": 220.07,
        "step": 5.0,
        "format": "%.2f",
        "help": "Dataset range (processed_bgc.nc): 1.00 to 220.07 mmol/m³.",
    },
    "no3": {
        "label": "Nitrate (no3)",
        "unit": "mmol/m³",
        "group": "biogeochemical",
        "default": 7.04,
        "min_hard": 0.00,
        "max_hard": 39.87,
        "step": 1.0,
        "format": "%.3f",
        "help": "Dataset range (processed_bgc.nc): 0.00 to 39.87 mmol/m³.",
    },
    "po4": {
        "label": "Phosphate (po4)",
        "unit": "mmol/m³",
        "group": "biogeochemical",
        "default": 1.27,
        "min_hard": 0.00,
        "max_hard": 3.01,
        "step": 0.1,
        "format": "%.3f",
        "help": "Dataset range (processed_bgc.nc): 0.00 to 3.01 mmol/m³.",
    },
    "si": {
        "label": "Silicate (si)",
        "unit": "mmol/m³",
        "group": "biogeochemical",
        "default": 6.35,
        "min_hard": 0.87,
        "max_hard": 92.42,
        "step": 2.0,
        "format": "%.2f",
        "help": "Dataset range (processed_bgc.nc): 0.87 to 92.42 mmol/m³.",
    },
    "nppv": {
        "label": "Net Primary Production (nppv)",
        "unit": "mg C/m³/day",
        "group": "biogeochemical",
        "default": 1.47,
        "min_hard": 0.00,
        "max_hard": 146.66,
        "step": 0.5,
        "format": "%.3f",
        "help": "Dataset range (processed_bgc.nc): 0.00 to 146.66 mg C/m³/day.",
    },
}

BIOGEOCHEMICAL_ENV_FEATURES = ["chl", "o2", "no3", "po4", "si", "nppv"]
PHYSICAL_ENV_FEATURES = ["thetao", "so", "uo", "vo"]
DERIVED_CURRENT_FEATURES = ["current_magnitude", "current_direction"]
SPATIOTEMPORAL_FEATURES = ["latitude", "longitude", "depth", "day_of_year", "month", "season", "elevation"]

# Color palette (scientific navy / ocean cyan / light surfaces)
PALETTE = {
    "navy_bg": "#061529",
    "navy_sidebar": "#091D36",
    "ocean_blue": "#0E6BA8",
    "cyan_accent": "#22B8CF",
    "teal_ok": "#12B886",
    "amber_warn": "#F59F00",
    "red_error": "#E03131",
    "surface_light": "#F8FAFC",
    "card_border": "#E2E8F0",
    "text_primary": "#0F172A",
    "text_muted": "#475569",
}
