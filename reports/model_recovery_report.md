# NeelDrishti — Model Recovery & Compatibility Report

**Project:** NeelDrishti — AI-Powered Oceanographic Data Prediction System  
**Region:** Bay of Bengal (5°N–15°N, 80°E–92°E)  
**Original Source Directory:** `D:\Project\NeelDrishti\SIH Model` (preserved untouched)  
**Verified Copy Directory:** `D:\Project\NeelDrishti\models` (14/14 SHA-256 verified)  
**Recovery Date:** 2026-12-21  

---

## 1. Executive Summary

- **14 `.joblib` model artifacts** were recovered from `SIH Model` (1,601.01 MB total):
  - **10 of 10 expected primary models** (1,207.99 MB).
  - **4 additional Random Forest baseline models** for the physical parameters (`thetao`, `so`, `uo`, `vo` — 393.01 MB).
- **1 intended parameter is missing:** Sea Surface Height (`zos`) has no model artifact.
- **No supporting metadata, source code, training datasets, or evaluation metrics** (`.pkl`, `.json`, `.csv`, `.parquet`, `.nc`, `.npy`, `.npz`, `.txt`, `.yaml`, `.yml`) survived.
- **14/14 models** load cleanly with `scikit-learn==1.7.2` + `numpy==2.4.6`, support memory-mapped loading (`mmap_mode="r"`), and pass single-row, batch, and NumPy-vs-DataFrame prediction consistency checks.

---

## 2. Discovered Models & Integrity Verification

All 14 copies in `D:\Project\NeelDrishti\models\` matched the originals in `SIH Model\` byte-for-byte via SHA-256 (`MATCH=14, MISMATCH=0`).

### 2.1 Primary Models (10)

| Model File | Variable | Category | Size (MB) | Training Samples | Total Tree Nodes | Leaf Range [min, max] | Unit (Inferred) | SHA-256 |
| :--- | :--- | :--- | ---: | ---: | ---: | :--- | :--- | :--- |
| `temperature_model.joblib` | `thetao` | Physical | 129.23 | 132,688 | 1,881,662 | [6.17, 31.92] | °C | `C970E2270ECBE781825FB93B15BEF6BD491D1A9EB56B47CE375DB1083B2E0273` |
| `salinity_model.joblib` | `so` | Physical | 125.48 | 132,688 | 1,827,034 | [28.17, 35.62] | PSU | `DD6B6F0D16411E6E6CF02AAAAE529D71F905522DC2B9311C0CB9D287247FDD28` |
| `u_current_model.joblib` | `uo` | Physical | 128.60 | 132,688 | 1,872,468 | [-1.17, 1.93] | m/s | `33C8E722556684E22EC049E9A4C8FC7E7AB38B5AD1CBBFA48D3BEBD028760071` |
| `v_current_model.joblib` | `vo` | Physical | 92.84 | 132,688 | 1,351,632 | [-1.56, 1.99] | m/s | `45E39D68BDD07E84A66DC2FE4D1088DDEDA06B41B14733CF49055D9ED6A2453E` |
| `chlorophyll_model.joblib` | `chl` | Biogeochemical | 112.10 | 144,648 | 1,632,098 | [0.0026, 1.24] | mg/m³ | `27E9C25A0151BC29A30ED85D65C38AA1EA9130BD37AAA51844FCF51F24EA1157` |
| `dissolved_oxygen_model.joblib` | `o2` | Biogeochemical | 90.77 | 144,648 | 1,321,426 | [1.05, 218.51] | mmol/m³ | `E4793D957AA49CE41AA18D359212F2147FE0EC89E23B7EA1B722C1496EC2FB46` |
| `nitrate_model.joblib` | `no3` | Biogeochemical | 138.73 | 144,648 | 2,019,882 | [0.0000, 39.72] | mmol/m³ | `E763E3A731C278CCFB2015ABD5C477061007ADC7E84EB27B6468A32753251684` |
| `phosphate_model.joblib` | `po4` | Biogeochemical | 148.48 | 144,648 | 2,161,916 | [0.0001, 3.01] | mmol/m³ | `4C8D568EB884161B8AA6439CC88B361A7213266E30B456B71632F19BA1BE5CF1` |
| `silicate_model.joblib` | `si` | Biogeochemical | 153.05 | 144,648 | 2,228,512 | [1.25, 84.99] | mmol/m³ | `5323344EC9E16E2D10478ED68A27845366135AD20017AE170EC71346379AB852` |
| `net_primary_production_model.joblib` | `nppv` | Biogeochemical | 88.72 | 144,648 | 1,291,662 | [0.00, 73.34] | mg C/m³/day | `2ED5AC1827029DC6D8BF9D6DCB8F6017C0E9198FC58C6D6DA1384EC54412D406` |

### 2.2 Baseline Models (4 — Additional Surviving Artifacts)

| Model File | Paired Primary | Size (MB) | Training Samples | Total Tree Nodes | Max \|Diff\| vs Primary (5-pt Batch) | SHA-256 |
| :--- | :--- | ---: | ---: | ---: | ---: | :--- |
| `thetao_rf_baseline.joblib` | `temperature_model.joblib` | 106.87 | 94,880 | 1,555,892 | 1.7737 °C | `28D36711C68FFEB4956125AF4CCFC2C3880EB84FCDEA87A6964C1DACC59FC13B` |
| `so_rf_baseline.joblib` | `salinity_model.joblib` | 102.60 | 94,880 | 1,493,822 | 0.2632 PSU | `F025C1E4F996A13D5A9C3DF277731C9F1B4D6E0925D88848CA71A0F42FF4C515` |
| `uo_rf_baseline.joblib` | `u_current_model.joblib` | 96.20 | 94,880 | 1,400,534 | 0.1119 m/s | `F7D0A13DDFEC6164B5565951349548C9011A16DFA0915738144F30728AE5B9EC` |
| `vo_rf_baseline.joblib` | `v_current_model.joblib` | 87.34 | 94,880 | 1,271,518 | 0.2298 m/s | `6A6D347453D1128A7C776845430DF1C97AAA0C80E2ADB72B52DF0BB155B3BEF9` |

The 4 baseline models share identical feature schemas and hyperparameters with the primary physical models, but were fitted on a smaller dataset (94,880 vs. 132,688 samples) and produce distinct predictions.

### 2.3 Missing Intended Parameters

- **Sea Surface Height (`zos`)** — listed in intended project scope, absent from `SIH Model`.

---

## 3. Algorithm, Preprocessing & Hyperparameters

Every recovered model is a standalone **`sklearn.ensemble.RandomForestRegressor`** (not wrapped in a `Pipeline`, no embedded scalers, encoders, or imputers).

Shared hyperparameters across all 14 models:

| Parameter | Value |
| :--- | :--- |
| `n_estimators` | `100` |
| `criterion` | `squared_error` |
| `max_depth` | `15` |
| `min_samples_split` | `2` |
| `min_samples_leaf` | `2` |
| `max_features` | `1.0` |
| `bootstrap` | `True` |
| `oob_score` | `False` |
| `random_state` | `42` |
| `n_outputs_` | `1` (scalar regression) |

---

## 4. Exact Feature Schemas (Verified via `feature_names_in_`)

All models require **13 ordered numeric features**. Crucially, **spatiotemporal + bathymetric inputs alone are NOT sufficient** — the two families form a coupled cross-variable architecture:

### 4.1 Biogeochemical Family (6 Models)
`chlorophyll`, `dissolved_oxygen`, `nitrate`, `phosphate`, `silicate`, `net_primary_production`

1. `latitude`
2. `longitude`
3. `depth`
4. `day_of_year`
5. `month`
6. `season`
7. `elevation`
8. `thetao`
9. `so`
10. `uo`
11. `vo`
12. `current_magnitude`
13. `current_direction`

### 4.2 Physical Family (4 Primary + 4 Baseline = 8 Models)
`temperature`, `salinity`, `u_current`, `v_current` (and `*_rf_baseline`)

1. `latitude`
2. `longitude`
3. `depth`
4. `day_of_year`
5. `month`
6. `season`
7. `elevation`
8. `chl`
9. `o2`
10. `no3`
11. `po4`
12. `si`
13. `nppv`

---

## 5. Recovered Training Domain & Encoding Findings

Extracted directly from decision-tree split thresholds across all 14 loaded forests:

| Feature | Min Split | P01 Split | P99 Split | Max Split | Notes |
| :--- | ---: | ---: | ---: | ---: | :--- |
| `latitude` | 5.125 | 5.2083 | 14.7917 | 14.875 | °N (Bay of Bengal 5–15°N) |
| `longitude` | 80.125 | 80.2917 | 91.7083 | 91.875 | °E (Bay of Bengal 80–92°E) |
| `depth` | 1.0308 | 1.0308 | 815.0236 | 832.8362 | Positive meters downward (NPP max split: 317.38 m) |
| `day_of_year` | 151.5 | 153.0 | 362.5 | 364.5 | **May 31 – Dec 31 only** (Jan–May is out-of-domain!) |
| `month` | 5.5 | 5.5 | 11.5 | 11.5 | Unique splits: `5.5, 6.0, 6.5, ..., 11.5` (Months 5–12) |
| `season` | 1.5 | 2.0 | 3.5 | 3.5 | Unique splits: `1.5, 2.0, 2.5, 3.0, 3.5` (integer codes 1–4) |
| `elevation` | -4303.5 | -4181.0 | -23.5 | 16.0 | GEBCO elevation in m (negative below sea level) |
| `thetao` | 3.3063 | 7.0312 | 30.2897 | 31.3685 | °C |
| `so` | 14.3948 | 31.5215 | 35.1113 | 35.6883 | PSU |
| `uo` | -1.0031 | -0.4917 | 0.8800 | 1.7060 | m/s |
| `vo` | -1.2070 | -0.6149 | 0.8691 | 1.8952 | m/s |
| `current_magnitude` | 0.0004 | 0.0166 | 1.3194 | 1.8354 | m/s (`sqrt(uo² + vo²)`) |
| `current_direction` | -3.1374 | -3.0016 | 2.9901 | 3.1398 | **Radians in `[-π, +π]`** (`np.arctan2(vo, uo)`) |
| `chl` | 0.0013 | 0.0026 | 0.6159 | 0.9150 | mg/m³ |
| `o2` | 0.5014 | 1.0140 | 206.3874 | 217.5306 | mmol/m³ |
| `no3` | 0.0000 | 0.0000 | 39.5080 | 39.8639 | mmol/m³ |
| `po4` | 0.0000 | 0.0001 | 2.9618 | 3.0017 | mmol/m³ |
| `si` | 0.4714 | 1.6120 | 87.4454 | 91.7288 | mmol/m³ |
| `nppv` | 0.0000 | 0.0000 | 34.8905 | 72.5397 | mg C/m³/day |

### Transparency Notes on Inferred Conventions
1. **`season` encoding:** Original preprocessing code was lost. Split co-occurrence analysis confirms integers `{1, 2, 3, 4}` with December (`month=12`) constant and June–August (`month=6–8`) constant, consistent with standard meteorological encoding: `1=DJF (Dec–Feb)`, `2=MAM (Mar–May)`, `3=JJA (Jun–Aug)`, `4=SON (Sep–Nov)` — computed as `(month % 12) // 3 + 1`. Note `season` contributes <0.3% feature importance across all inspected models. The UI will expose the computed `season` clearly and allow an explicit override if needed.
2. **`current_direction` convention:** Recovered thresholds span `[-3.1374, 3.1398]` (`1.62%` exceed `|3.0|`), confirming radians in `[-π, +π]`. We use `np.arctan2(vo, uo)` (standard mathematical angle counterclockwise from East), clearly documented in the UI.
3. **Temporal domain warning:** Because tree splits span only `day_of_year` `151.5–364.5` (May 31 – Dec 31), predictions requested for January–May trigger an explicit extrapolation warning in the validation engine and UI.
4. **Missing evaluation metrics:** `oob_score` was `False` and no held-out metrics (`R²`, `MAE`, `RMSE`) or training/test datasets exist inside the `.joblib` files. None are fabricated anywhere in the application.

---

## 6. Dependency Compatibility & Testing Results

| Component | Verified Version |
| :--- | :--- |
| Python | `3.13.17` |
| Serialized `scikit-learn` (from pickle header) | `1.7.2` |
| Installed `scikit-learn` | `1.7.2` (exact match) |
| `numpy` | `2.4.6` (`numpy._core.multiarray`, NumPy 2.x compatible) |
| `joblib` | `1.6.0` |
| `pandas` | `2.3.3` |
| `scipy` | `1.16.3` |
| `streamlit` | `1.68.0` |
| `plotly` | `7.2.0` |
| `pytest` | `9.2.0` |

| Test Check | Result |
| :--- | :--- |
| All 14 models load cleanly (standard & `mmap_mode="r"`) | **14 / 14 PASS** |
| Single-row DataFrame prediction shape `(1,)` & finite | **14 / 14 PASS** |
| 5-row batch DataFrame prediction shape `(5,)` & finite | **14 / 14 PASS** |
| NumPy array prediction matches DataFrame prediction (`rtol=1e-9`) | **14 / 14 PASS** |
| Typical single-row latency | `45.8–104.4 ms` |
| Typical `mmap_mode="r"` load time | `0.37–0.94 s` |
| Output shape | `(n_samples,)` (scalar regression) |

---

## 7. Top Recovered Feature Importances (Gini / Impurity Decrease)

- **`chlorophyll_model`**: `depth` (0.661), `thetao` (0.183), `day_of_year` (0.033), `longitude` (0.032), `so` (0.027)
- **`dissolved_oxygen_model`**: `thetao` (0.955), `depth` (0.026), `latitude` (0.005), `day_of_year` (0.004), `longitude` (0.004)
- **`net_primary_production_model`**: `depth` (0.483), `so` (0.134), `thetao` (0.083), `day_of_year` (0.068), `elevation` (0.065)
- **`nitrate_model`**: `thetao` (0.856), `depth` (0.108), `latitude` (0.025), `longitude` (0.005), `day_of_year` (0.002)
- **`phosphate_model`**: `thetao` (0.929), `depth` (0.057), `latitude` (0.004), `day_of_year` (0.003), `longitude` (0.002)
- **`silicate_model`**: `depth` (0.914), `thetao` (0.079), `latitude` (0.003), `day_of_year` (0.001), `longitude` (0.001)
- **`temperature_model`**: `depth` (0.677), `si` (0.238), `chl` (0.033), `po4` (0.029), `o2` (0.012)
- **`salinity_model`**: `o2` (0.666), `longitude` (0.091), `po4` (0.071), `day_of_year` (0.057), `depth` (0.035)
- **`u_current_model`**: `day_of_year` (0.219), `latitude` (0.206), `longitude` (0.181), `elevation` (0.097), `si` (0.067)
- **`v_current_model`**: `day_of_year` (0.227), `longitude` (0.218), `latitude` (0.142), `elevation` (0.093), `si` (0.090)

> [!NOTE]
> These importances are scikit-learn's in-sample impurity-based `feature_importances_` recovered directly from the fitted forests. They are NOT permutation importances on an independent test set.
