# NeelDrishti — Automated Testing Report

**Date:** 2026-12-21  
**Environment:** Windows 11, Python `3.13.17`, `scikit-learn==1.7.2`, `numpy==2.4.6`, `pandas==2.3.3`, `streamlit==1.68.0`, `plotly==7.2.0`, `pytest==9.2.0`  
**Command:** `D:\Project\NeelDrishti\.venv\Scripts\python.exe -m pytest D:\Project\NeelDrishti\tests -v --tb=short`

---

## 1. Summary

- **Total Tests Collected:** `41`
- **Passed:** `41`
- **Failed:** `0`
- **Duration:** `35.66 s`
- **Result:** **PASS**

---

## 2. Issues Discovered & Resolved During Testing

| Issue | Found In | Fix Applied |
| :--- | :--- | :--- |
| `st.page_link("pages/2_Ocean_Predictions.py")` failed when `pages/1_Home.py` was executed standalone under `AppTest` (because `st.navigation` registers pages in `app.py`). | First pytest run (`39/40 passed`) | Updated test to execute `app.py` (the real entrypoint calling `st.navigation`) so all page links are verified in context. |
| Deprecation warning for `use_container_width=True` in `streamlit 1.68.0`. | First pytest run | Replaced all 18 occurrences across `pages/1_Home.py` – `pages/5_Model_Insights.py` with `width="stretch"`. |

---

## 3. Executed Test Coverage Breakdown

### 3.1 Model Loading & Fault Tolerance (`tests/test_model_loading.py` — 8 tests)
- `test_registry_inventory_counts`: Confirms 10 primary + 4 baseline = 14 models in `config/model_registry.json`. **PASS**
- `test_all_registered_files_present_and_ready`: All 14 files exist in `models/` with non-zero size. **PASS**
- `test_all_14_models_load_and_verify_schema`: All 14 models load via `mmap_mode="r"` and match exact `n_features_in_` and `feature_names_in_`. **PASS**
- `test_unknown_model_id_raises_key_error`: Unknown model ID (e.g., missing `zos`) raises `KeyError`. **PASS**
- `test_missing_model_file_handled_gracefully`: Reports `"missing"` status and raises `ModelLoadError`. **PASS**
- `test_empty_model_file_handled_gracefully`: 0-byte file reports `"corrupted"` and raises `ModelLoadError`. **PASS**
- `test_corrupted_model_file_handled_gracefully`: Garbage bytes report `"corrupted"` and raise `ModelLoadError`. **PASS**
- `test_corrupted_registry_feature_order_mismatch`: Reversed feature order triggers `ModelLoadError`. **PASS**

### 3.2 Input Validation & Domain Rules (`tests/test_validation.py` — 20 tests)
- Valid biogeochemical inputs & automatic current magnitude/direction derivation (`hypot`, `atan2(vo, uo)`). **PASS**
- Out-of-bounds latitude (`4.99`, `15.01`, `-5.0`, `90.0`) rejected. **PASS** (4/4)
- Out-of-bounds longitude (`79.99`, `92.01`, `0.0`, `120.0`) rejected. **PASS** (4/4)
- Negative depth (`-5.0`) rejected. **PASS**
- Missing required feature (`thetao`) rejected. **PASS**
- Non-numeric / non-finite values (`"abc"`, `NaN`, `Inf`, `None`, `True`) rejected. **PASS** (5/5)
- Invalid date string (`"2024-13-45"`) rejected. **PASS**
- Temporal extrapolation (Feb 15, DOY 46 < 151) emits explicit warning. **PASS**
- Depth extrapolation for NPP (`500.0 m > 317.4 m`) emits explicit warning. **PASS**

### 3.3 Prediction Engine & Derived Quantities (`tests/test_prediction.py` — 6 tests)
- All 6 biogeochemical primary models return finite predictions matching exact feature order. **PASS**
- All 4 physical primary models return finite predictions + exact derived `sqrt(u² + v²)` & `atan2(v, u)`. **PASS**
- All 4 `*_rf_baseline.joblib` models run cleanly and return finite predictions. **PASS**
- `build_feature_dataframe` rejects missing features (never fabricates defaults). **PASS**
- `predict_spatial_grid` returns exact `4 × 4 = 16` real evaluated rows. **PASS**
- `predict_depth_profile` deduplicates & evaluates strictly at `[10.0, 50.0, 150.0] m` (no interpolated depths). **PASS**

### 3.4 Application Structure & Streamlit `AppTest` (`tests/test_app_structure.py` — 7 tests)
- Expected files present and both `SIH Model/` (14 files) and `models/` (14 files) preserved. **PASS**
- `app.py` (Home + navigation links) renders without exceptions. **PASS**
- `pages/2_Ocean_Predictions.py` renders without exceptions. **PASS**
- `pages/3_Interactive_Maps.py` renders without exceptions. **PASS**
- `pages/4_Ocean_Profiles.py` renders without exceptions. **PASS**
- `pages/5_Model_Insights.py` renders without exceptions. **PASS**
- `pages/6_About.py` renders without exceptions. **PASS**
- End-to-end click test on `btn_predict_single` runs live validation → feature construction → mmap RF inference → result card with zero exceptions. **PASS**

---

## 4. Known Test Scope Limits

- Automated tests verify `AppTest` rendering, button clicks, and Plotly figure generation in Python. They do not run a full headless Chromium browser screenshot audit.
- No held-out model accuracy tests (`R²`, `MAE`, `RMSE`) could be run because original training/validation datasets did not survive.
