# NeelDrishti — System Architecture

## 1. High-Level Flow

```mermaid
flowchart LR
    U["User (Streamlit UI)"] --> P["pages/1..6_*.py"]
    P --> C["components/ (input_forms, metric_cards, charts)"]
    P --> S["components/app_state.py (@st.cache_resource)"]
    S --> SVC["core/prediction_service.py"]
    SVC --> ENG["core/prediction_engine.py"]
    SVC --> VAL["core/validation.py"]
    SVC --> FB["core/feature_builder.py"]
    ENG --> ML["core/model_loader.py (lazy mmap_mode='r')"]
    ML --> REG["config/model_registry.json"]
    ML --> MOD["models/*.joblib (14 SHA-256 verified copies)"]
    ORIG["SIH Model/*.joblib (read-only originals)"] -.->|"Hash-verified copy"| MOD
```

## 2. Directory Structure

```text
NeelDrishti/
├── app.py                        # Multi-page entrypoint (st.navigation)
├── requirements.txt              # Verified compatible dependencies
├── README.md                     # Setup, launch, and scientific overview
├── .gitignore
├── .env.example
├── .streamlit/config.toml        # Cohesive light/ocean-blue Streamlit theme
├── SIH Model/                    # Original untouched model repository (14 files)
├── models/                       # SHA-256 verified copies (14 .joblib files)
├── config/
│   ├── __init__.py
│   ├── settings.py               # Bounds, feature specs, unit/season helpers, palette
│   └── model_registry.json       # Machine-readable verified registry (14 models)
├── core/
│   ├── __init__.py
│   ├── model_loader.py           # Lazy mmap joblib loader & graceful error handling
│   ├── validation.py             # Geographic, temporal, finite, & extrapolation checks
│   ├── feature_builder.py        # Strict ordered DataFrame builder
│   ├── prediction_engine.py      # Single, batch, multi-model, & derived current vector
│   └── prediction_service.py     # Facade: family, spatial grid, & depth profile services
├── components/
│   ├── __init__.py
│   ├── app_state.py              # Cached PredictionService singleton
│   ├── header.py                 # CSS injector & hero header
│   ├── sidebar.py                # Deep-navy sidebar & live model status
│   ├── metric_cards.py           # KPI cards & prediction/derived current result boxes
│   ├── input_forms.py            # Shared schema-driven feature input widgets
│   └── charts.py                 # Offline Plotly geo maps, heatmaps, vectors, profiles
├── pages/
│   ├── 1_Home.py
│   ├── 2_Ocean_Predictions.py
│   ├── 3_Interactive_Maps.py
│   ├── 4_Ocean_Profiles.py
│   ├── 5_Model_Insights.py
│   └── 6_About.py
├── assets/styles/theme.css       # Custom scientific UI styling
├── reports/
│   ├── model_recovery_report.md  # Full Stage A/B recovery audit
│   ├── testing_report.md         # Actual pytest verification results
│   └── architecture.md           # This document
└── tests/
    ├── conftest.py
    ├── test_model_loading.py
    ├── test_validation.py
    ├── test_prediction.py
    └── test_app_structure.py
```

## 3. Key Design Decisions

1. **Lazy memory-mapped loading (`mmap_mode="r"`):** Each `.joblib` forest is 87–153 MB uncompressed (1.56 GB total). Memory mapping loads a model in `~0.37–0.94 s` without copying all 14 forests into Python RAM up front.
2. **Strict separation of concerns:** `core/` contains zero Streamlit imports, enabling fast independent `pytest` unit tests and reuse outside the UI.
3. **Provenance & honesty by construction:** Every prediction card, map, vector plot, and profile explicitly distinguishes `ML Model Prediction`, `Derived Quantity`, and missing artifacts (`zos`, held-out evaluation metrics).
4. **Offline-safe cartography:** Interactive geographic maps use Plotly `Scattergeo` with built-in coastlines — zero external Mapbox tokens or live tile servers needed.
