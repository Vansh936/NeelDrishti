# 🌊 NeelDrishti — AI-Powered Bay of Bengal Ocean Explorer

> **Estimate 10 physical and biogeochemical ocean parameters for unreachable areas of the Bay of Bengal using just 4 inputs: Date, Water Depth, Latitude, and Longitude.**

![Python](https://img.shields.io/badge/Python-3.13-0A4D68?style=flat-square)
![Scikit-Learn](https://img.shields.io/badge/scikit--learn-1.7.2-088395?style=flat-square)
![Streamlit](https://img.shields.io/badge/Streamlit-1.68-05BFDB?style=flat-square)
![Tests](https://img.shields.io/badge/pytest-47%20passed-169873?style=flat-square)

| Inputs Needed | Parameters Predicted | Study Region | Real Buoy Accuracy (Argo) |
| :---: | :---: | :---: | :---: |
| **4** *(Date, Depth, Lat, Lon)* | **10** *(4 Physical + 6 BGC)* | **Bay of Bengal** *(5°–15°N, 80°–92°E)* | **Temp R² = 0.984** · **Salinity R² = 0.931** |

---

## Problem & Solution

- **Problem:** Direct ocean sampling with ships and buoys is expensive, leaving large patches of the **Bay of Bengal** unreachable or missing data.
- **Solution:** NeelDrishti estimates the missing area's **full physical + marine-life profile** from only **Date, Water Depth, Latitude, and Longitude**, optionally anchored by the **nearest reachable station** (Haversine distance + depth matching from an uploaded CSV).
- **Real-world challenge solved:** The surviving Random Forest models were *coupled* (physical models needed biogeochemical inputs and vice versa — no standalone 4-input model existed). I engineered a **coupled iterative refinement loop** that alternates between both model families until predictions converge cleanly.

---

## Key Features

- **4-Input Unreachable-Area Prediction** — Estimates Temperature, Salinity, Eastward/Northward Currents *(plus derived speed & compass bearing)*, Chlorophyll-a, Dissolved Oxygen, Nitrate, Phosphate, Silicate, and Net Primary Production.
- **Nearest-Station CSV Matching** — Upload known ocean data to anchor predictions to the closest station (displayed with distance in km on the map).
- **Interactive Ocean Maps** — Generates conditional Bay of Bengal spatial grids, unsmoothed heatmaps, and ocean current vector arrows using only Date & Depth.
- **Vertical Depth Profiles** — Plots surface-to-deep ocean layers (`0.5 – 902.3 m`) with inverted depth axes and CSV export.
- **Explainable AI & Validation** — Displays real measured accuracy, feature importances, learned tree value ranges, and primary-vs-baseline comparisons.

---

## How It Works

```mermaid
flowchart LR
    A["4 Inputs<br/>(Date, Depth, Lat, Lon)"] --> B["Optional Nearest Station<br/>(CSV / Manual Seed)"]
    B --> C["6 Biogeochemical RF Models<br/>(chl, o2, no3, po4, si, nppv)"]
    C --> D["4 Physical RF Models<br/>(thetao, so, uo, vo)"]
    D -->|"Repeat until converged"| C
    D --> E["All 10 Ocean Parameters<br/>+ Current Vector, Maps & Profiles"]
```

---

## Verified Accuracy

### 1. Independent Real-World Validation — Indian Argo Floats
Evaluated using **only 4 inputs** against **150 randomly sampled `QC=1` real buoy readings** (`2023-06-14` to `2023-12-31`, `0.5 – 902 m`), completely independent of the Copernicus training grid:

| Parameter | R² | MAE | RMSE |
| :--- | :---: | :---: | :---: |
| **Sea Water Temperature (`thetao`)** | **0.9843** | **0.58 °C** | 0.99 °C |
| **Sea Water Salinity (`so`)** | **0.9310** | **0.09 PSU** | 0.20 PSU |

### 2. All 10 Parameters on Copernicus Dataset Sample (`2023-05-31` – `2023-12-31`)
| Group | Parameters | 4-Input Coupled R² (`n=150`) | Direct 13-Input R² (`n=2,160`) |
| :--- | :--- | :---: | :---: |
| **Physical** | Temp, Salinity, East Current, North Current | `0.992`, `0.931`, `0.701`, `0.528` | `0.995`, `0.962`, `0.808`, `0.707` |
| **Biogeochemical** | Silicate, Nitrate, Phosphate, Oxygen, Chlorophyll, NPP | `0.994`, `0.993`, `0.990`, `0.988`, `0.906`, `0.799` | `0.998`, `0.996`, `0.995`, `0.993`, `0.907`, `0.786` |

> *Transparency note:* Original train/test split indices were not preserved with the saved `.joblib` files, so some Copernicus sample rows may overlap training data. The **Indian Argo Float** scores above are the strictly independent benchmark. A Sea Surface Height (`zos`) model was not present in the recovered artifacts.

---

## Tech Stack & Engineering Highlights

- **ML & Data:** `scikit-learn 1.7.2` (10 primary + 4 baseline `RandomForestRegressor` models), `NumPy`, `Pandas`, `SciPy`, `Joblib`, `h5py` (NetCDF inspection)
- **App & Visualization:** `Streamlit` (multi-page, custom ocean CSS theme), `Plotly` (offline-safe `Scattergeo` maps, heatmaps, vectors, profiles)
- **Engineering Quality:**
  - **Modular architecture:** Decoupled `config/`, `core/` (zero UI imports), `components/`, and `pages/` layers.
  - **Performance:** Lazy memory-mapped loading (`mmap_mode="r"`) avoids loading 1.56 GB of forests into RAM at startup.
  - **Reliability & Integrity:** SHA-256 artifact verification, strict Bay of Bengal bounds & extrapolation warnings, fault-tolerant model loading, and **`47` passing `pytest` tests** (including Streamlit `AppTest` UI checks).
- **Data Sources:** Copernicus Marine Service (`cmems_mod_glo_phy_my_0.083deg_P1D-m` & BGC `0.25°`), GEBCO Bathymetry (`-4352 to 0 m` ocean), and Indian Argo Floats.

---

## Project Documentation

- [Dataset & Accuracy Report](reports/dataset_and_accuracy_report.md)
- [Model Recovery & Audit Report](reports/model_recovery_report.md)
- [System Architecture](reports/architecture.md)
- [Automated Testing Report](reports/testing_report.md)

---

## Setup & Run Locally (Windows)

> **Prerequisites:** Python **3.13** and Git.

### 1. Clone the repository
```cmd
git clone https://github.com/Vansh936/NeelDrishti.git
cd NeelDrishti
```

### 2. Install dependencies
```cmd
python -m venv .venv
.venv\Scripts\activate
python -m pip install -r requirements.txt
```

### 3. Download & add the trained models
The 14 `.joblib` model files exceed GitHub's 100 MB per-file limit (1.56 GB total), so they are hosted on Google Drive:

1. Download all **14 `.joblib` files**: **[NeelDrishti Models (Google Drive)](https://drive.google.com/drive/folders/17f1vgJFggIj9ovmu6Pvh1VUcaF3RcJ-8?usp=sharing)**
2. Extract the archive if downloaded as a `.zip`.
3. Create a folder named **`models`** next to `app.py` and place all 14 `.joblib` files inside it:
   ```text
   NeelDrishti/
   ├── app.py
   └── models/                  <-- place all 14 .joblib files here
       ├── chlorophyll_model.joblib
       ├── dissolved_oxygen_model.joblib
       ├── net_primary_production_model.joblib
       ├── nitrate_model.joblib
       ├── phosphate_model.joblib
       ├── salinity_model.joblib
       ├── silicate_model.joblib
       ├── temperature_model.joblib
       ├── u_current_model.joblib
       ├── v_current_model.joblib
       ├── so_rf_baseline.joblib
       ├── thetao_rf_baseline.joblib
       ├── uo_rf_baseline.joblib
       └── vo_rf_baseline.joblib
   ```
   *(Raw datasets are **not** required to run the app.)*

### 4. Launch the app
```cmd
streamlit run app.py
```
Open **http://localhost:8501** in your browser.

### 5. Run automated tests (optional)
```cmd
.venv\Scripts\python.exe -m pytest tests -v
```
