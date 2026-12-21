# NeelDrishti — Dataset Audit & Real Accuracy Report

**Dataset Location:** `D:\Project\NeelDrishti\SIH Dataset` (preserved read-only)  
**General Info File:** `General Info.txt`  
**Evaluation Date:** 2026-12-21  

---

## 1. Verified Dataset Ranges (from `General Info.txt` + NetCDF + Bathymetry)

| Input / Parameter | Verified Range | Unit (NetCDF) | Source File |
| :--- | :--- | :--- | :--- |
| **Date** | `2023-05-31` to `2023-12-31` (215 days) | daily UTC | `General Info.txt`, `processed_physics.nc`, `processed_bgc.nc` |
| **Latitude** | `5.0` to `15.0` | `degrees_north` | Both grids (0.0833° phys, 0.25° BGC) |
| **Longitude** | `80.0` to `92.0` | `degrees_east` | Both grids (0.0833° phys, 0.25° BGC) |
| **Depth (Joint Overlap)** | `0.5` to `902.3` | `m` | Phys: 0.49–902.34 m (35 lvl); BGC: 0.51–947.45 m (46 lvl) |
| **Bathymetric Elevation** | `-4352.0` to `0.0` (ocean; 95.41%) | `m` | `Bathmetry.nc` (full incl. land up to +2475.0 m) |
| **Temperature (`thetao`)** | `5.79` to `31.46` | `degrees_C` | `processed_physics.nc` |
| **Salinity (`so`)** | `29.40` to `35.74` | `1e-3` (PSU) | `processed_physics.nc` |
| **Eastward Current (`uo`)** | `-1.24` to `1.83` | `m s-1` | `processed_physics.nc` |
| **Northward Current (`vo`)** | `-1.45` to `2.01` | `m s-1` | `processed_physics.nc` |
| **Chlorophyll-a (`chl`)** | `0.0026` to `2.95` | `mg m-3` | `processed_bgc.nc` |
| **Dissolved Oxygen (`o2`)** | `1.00` to `220.07` | `mmol m-3` | `processed_bgc.nc` |
| **Nitrate (`no3`)** | `0.00` to `39.87` | `mmol m-3` | `processed_bgc.nc` |
| **Phosphate (`po4`)** | `0.00` to `3.01` | `mmol m-3` | `processed_bgc.nc` |
| **Silicate (`si`)** | `0.87` to `92.42` | `mmol m-3` | `processed_bgc.nc` |
| **Net Primary Production (`nppv`)** | `0.00` to `146.66` | `mg m-3 day-1` | `processed_bgc.nc` |

> Also present: `Indian ARGO Floats.csv` — **15,034** real ocean buoy records (14 floats, `2023-06-14` to `2023-12-31`, **8,101** `QC=1` rows inside `0.5–902 m` and `5–15°N, 80–92°E`).

---

## 2. Independent Real-World Validation (Indian ARGO Floats — 4 Inputs Only)

Completely independent of the Copernicus reanalysis training grid (`n = 150` sampled `QC=1` buoy rows):

| Variable | R² | MAE | RMSE |
| :--- | ---: | ---: | ---: |
| **Temperature (`thetao`)** | **0.9843** | **0.5779 °C** | **0.9894 °C** |
| **Salinity (`so`)** | **0.9310** | **0.0902 PSU** | **0.1970 PSU** |

---

## 3. Accuracy on Matched Copernicus Dataset Sample

> [!NOTE]
> Original train/test split indices were not saved with the `.joblib` files, so some sampled rows below may overlap training data. Treat the **Indian ARGO Float** metrics above as the strictly independent benchmark.

### 3.1 Individual 13-Input Models (`n = 2,160` matched rows)

| Model | Role | R² | MAE | RMSE | Unit |
| :--- | :--- | ---: | ---: | ---: | :--- |
| `silicate` | Primary | **0.9979** | 0.6408 | 1.0491 | mmol/m³ |
| `nitrate` | Primary | **0.9961** | 0.4644 | 0.8484 | mmol/m³ |
| `phosphate` | Primary | **0.9950** | 0.0423 | 0.0848 | mmol/m³ |
| `temperature` | Primary | **0.9946** | 0.3555 | 0.6208 | °C |
| `dissolved_oxygen` | Primary | **0.9928** | 3.1336 | 7.7341 | mmol/m³ |
| `salinity` | Primary | **0.9619** | 0.1024 | 0.1807 | PSU |
| `chlorophyll` | Primary | **0.9066** | 0.0188 | 0.0417 | mg/m³ |
| `u_current` | Primary | **0.8077** | 0.0620 | 0.0889 | m/s |
| `net_primary_production` | Primary | **0.7859** | 0.8664 | 2.2409 | mg C/m³/day |
| `v_current` | Primary | **0.7068** | 0.0843 | 0.1189 | m/s |
| `thetao_rf_baseline` | Baseline | 0.9888 | 0.4806 | 0.8938 | °C |
| `so_rf_baseline` | Baseline | 0.8773 | 0.1584 | 0.3242 | PSU |
| `vo_rf_baseline` | Baseline | 0.3828 | 0.1072 | 0.1726 | m/s |
| `uo_rf_baseline` | Baseline | 0.3534 | 0.1021 | 0.1630 | m/s |

### 3.2 Coupled 4-Input Predictor (`Date`, `Depth`, `Lat`, `Lon` only — `n = 150` rows)

Converged cleanly on **123 / 150 (82.0%)** samples within 5 iterations:

| Variable | R² | MAE | RMSE | Unit |
| :--- | ---: | ---: | ---: | :--- |
| `silicate` | **0.9938** | 0.9314 | 1.6425 | mmol/m³ |
| `nitrate` | **0.9930** | 0.5756 | 1.0512 | mmol/m³ |
| `temperature` | **0.9919** | 0.4469 | 0.7325 | °C |
| `phosphate` | **0.9896** | 0.0628 | 0.1188 | mmol/m³ |
| `dissolved_oxygen` | **0.9882** | 4.3012 | 9.7842 | mmol/m³ |
| `salinity` | **0.9306** | 0.1412 | 0.2380 | PSU |
| `chlorophyll` | **0.9056** | 0.0224 | 0.0442 | mg/m³ |
| `net_primary_production` | **0.7989** | 0.9151 | 2.2047 | mg C/m³/day |
| `u_current` | **0.7008** | 0.0853 | 0.1256 | m/s |
| `v_current` | **0.5283** | 0.1052 | 0.1481 | m/s |
